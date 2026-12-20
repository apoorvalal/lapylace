"""Gaussian identity models with crossed effects and keyed, nested priors."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
from cmdstanpy import CmdStanMCMC  # noqa: F401 - inherited dataclass annotations
from formulaic import ModelSpec, model_matrix
from formulaic.errors import DataMismatchWarning

from .families import Family, gaussian  # noqa: F401 - inherited dataclass annotations
from .fit import BayesGLMFit
from .glm import _model
from .stan import write_model_cache


@dataclass(frozen=True)
class Ref:
    """Reference a named prior. via is a foreign key on the child's table."""

    name: str
    via: str | None = None


@dataclass(frozen=True)
class Normal:
    mean: float | Ref = 0.0
    sd: float | Ref = 1.0


@dataclass(frozen=True)
class StudentT:
    """Student-t with fixed df > 1. Scale is the t scale, not its SD."""

    df: float
    loc: float | Ref = 0.0
    scale: float | Ref = 1.0


@dataclass(frozen=True)
class HalfNormal:
    """Positive scale node with a possibly hierarchical scale."""

    scale: float | Ref = 1.0


@dataclass(frozen=True)
class Node:
    """A global prior parameter or one parameter per key in by."""

    dist: Normal | StudentT | HalfNormal
    by: str | None = None


@dataclass(frozen=True)
class Effect:
    """One additive coefficient per key, multiplying a single Formulaic column."""

    by: str
    term: str
    dist: Normal | StudentT


def _parameters(dist):
    if isinstance(dist, Normal):
        return dist.mean, dist.sd
    if isinstance(dist, StudentT):
        return dist.loc, dist.scale
    if isinstance(dist, HalfNormal):
        return 0.0, dist.scale
    raise TypeError("Expected Normal, StudentT or HalfNormal")


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _ordered(nodes):
    """Validate supports and key paths before resolving any data or compiling."""
    dependencies = {}
    used = set()
    for name, node in nodes.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name)
            or name.endswith("__")
        ):
            raise ValueError(f"Invalid node name {name!r}")
        if not isinstance(node, (Node, Effect)):
            raise TypeError(f"{name} must be a Node or Effect")
        if isinstance(node, Effect) and (node.by is None or isinstance(node.dist, HalfNormal)):
            raise ValueError(f"{name} requires a key and a Normal or StudentT effect")
        if node.by is not None and (not isinstance(node.by, str) or not node.by):
            raise ValueError(f"Invalid key for {name}")
        if isinstance(node.dist, StudentT):
            _number(node.dist.df, "df")
            if node.dist.df <= 1:
                raise ValueError("StudentT requires df > 1")
        parents = []
        for pos, value in enumerate(_parameters(node.dist)):
            if not isinstance(value, Ref):
                _number(value, name)
                if pos == 1 and value <= 0:
                    raise ValueError(f"{name} needs a positive scale")
                continue
            parent = nodes.get(value.name)
            if parent is None or isinstance(parent, Effect):
                raise ValueError(f"{name} must reference a prior Node, got {value.name!r}")
            if pos == 1 and not isinstance(parent.dist, HalfNormal):
                raise ValueError(f"{name} scale must reference a HalfNormal node")
            if value.via is None:
                if parent.by is not None and node.by != parent.by:
                    raise ValueError(f"{name} needs via to reference {value.name}")
            elif not node.by or not parent.by or not isinstance(value.via, str) or not value.via:
                raise ValueError(f"via requires two keyed nodes and a column name for {name}")
            parents.append(value.name)
        dependencies[name] = parents
        used.update(parents)
    try:
        order = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ValueError(f"Cycle in prior graph: {exc.args[1]}") from exc
    if not any(isinstance(node, Effect) for node in nodes.values()):
        raise ValueError("Specify at least one Effect")
    for name in order:
        if isinstance(nodes[name], Node) and name not in used:
            raise ValueError(f"Unused prior node {name}")
    return {name: nodes[name] for name in order}


def _keys(frame, column):
    if column not in frame or not frame.columns.is_unique:
        raise ValueError(f"Missing key or duplicate columns for {column!r}")
    keys = pd.Index(frame[column])
    if keys.hasnans:
        raise ValueError(f"Missing values in key {column!r}")
    return keys


@dataclass
class _Layout:
    levels: dict[str, pd.Index]
    rows: dict[str, np.ndarray]
    links: dict[tuple[str, int], np.ndarray]


def _layout(nodes, data, tables, known=None, allow_new_groups=False):
    """Trace observations up the graph, coalescing shared keys before each lookup.

    During prediction known nodes already have posterior draws. Traverse
    their ancestors only for the new keys that actually need simulation.
    """
    indexed = {}
    group_columns = {n.by for n in nodes.values() if n.by is not None}
    for by, table in tables.items():
        if by not in group_columns:
            raise ValueError(f"Unknown group table {by!r}")
        keys = _keys(table, by)
        if not keys.is_unique:
            raise ValueError(f"Duplicate keys in table {by!r}")
        indexed[by] = table.set_index(by)

    pending = {name: [] for name in nodes}
    obs = {}
    for name, node in nodes.items():
        if isinstance(node, Effect):
            obs[name] = _keys(data, node.by)
            pending[name].append(obs[name])

    levels, links = {}, {}
    for name in reversed(nodes):
        node = nodes[name]
        if not pending[name]:
            levels[name] = pd.Index([])
            continue
        requests = pending[name]
        keys = requests[0].append(requests[1:]).unique()
        levels[name] = keys
        if known is not None:
            keys = keys[~keys.isin(known[name])]
            if len(keys) and not allow_new_groups:
                raise ValueError(f"Unseen keys for {name}. Set allow_new_groups=True")
        if not len(keys):
            continue
        table = indexed.get(node.by)
        if table is not None and not keys.isin(table.index).all():
            raise ValueError(f"Missing keys for {name} in table {node.by!r}")
        for pos, ref in enumerate(_parameters(node.dist)):
            if not isinstance(ref, Ref):
                continue
            if nodes[ref.name].by is None:
                parent_keys = pd.Index(np.zeros(len(keys), dtype=int))
            elif ref.via is None:
                parent_keys = keys
            else:
                if table is None:
                    raise ValueError(f"Need table {node.by!r} for {name} via {ref.via!r}")
                parent_keys = _keys(table.loc[keys], ref.via)
            pending[ref.name].append(parent_keys)
            links[name, pos] = parent_keys

    indices = {}
    for (name, pos), keys in links.items():
        ref = _parameters(nodes[name].dist)[pos]
        indices[name, pos] = levels[ref.name].get_indexer(keys)
    return _Layout(levels, {k: levels[k].get_indexer(v) for k, v in obs.items()}, indices)


def _matrix(frame, name):
    x = np.asarray(frame, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError(f"{name} requires a finite design matrix")
    return x


def _column(frame, name):
    x = _matrix(frame, name)
    if x.shape[1] != 1:
        raise ValueError(f"{name} must produce exactly one column, e.g. '0 + x'")
    return x[:, 0]


def _predict_design(spec, data):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataMismatchWarning)
        try:
            return spec.get_model_matrix(data)
        except DataMismatchWarning as exc:
            raise ValueError(f"Unseen categorical predictor: {exc}") from exc


def _program(nodes, layout, intercept, generated_quantities):
    """Generate noncentered scalar blocks. Only validated names enter Stan."""
    declarations = []
    parameters = []
    transforms = []
    priors = []
    terms = ["alpha", "X * beta"]
    inputs = {}
    for name, node in nodes.items():
        size = f"size_{name}"
        inputs[size] = len(layout.levels[name])
        declarations.append(f"int<lower=1> {size};")
        args = []
        for pos, value in enumerate(_parameters(node.dist)):
            if isinstance(value, Ref):
                key = f"idx_{name}_{pos}"
                inputs[key] = layout.links[name, pos] + 1
                declarations.append(f"array[{size}] int<lower=1, upper=size_{value.name}> {key};")
                args.append(f"coef_{value.name}[{key}]")
            else:
                args.append(str(float(value)))
        loc, scale = args
        bound = "<lower=0>" if isinstance(node.dist, HalfNormal) else ""
        parameters.append(f"vector{bound}[{size}] raw_{name};")
        prior = "std_normal()"
        if isinstance(node.dist, StudentT):
            prior = f"student_t({float(node.dist.df)}, 0, 1)"
        priors.append(f"raw_{name} ~ {prior};")
        multiply = ".*" if isinstance(_parameters(node.dist)[1], Ref) else "*"
        transforms.append(f"vector[{size}] coef_{name} = {loc} + {scale} {multiply} raw_{name};")
        if isinstance(node, Effect):
            inputs[f"id_{name}"] = layout.rows[name] + 1
            declarations.append(f"array[N] int<lower=1, upper={size}> id_{name};")
            declarations.append(f"vector[N] design_{name};")
            terms.append(f"design_{name} .* coef_{name}[id_{name}]")

    if intercept:
        parameters.append("real alpha;")
        priors.append("alpha ~ normal(0, 5);")
    else:
        transforms.append("real alpha = 0;")
    predictor = " + ".join(terms)
    separator = "\n  "
    code = f"""
data {{
  int<lower=1> N;
  int<lower=0> K;
  matrix[N, K] X;
  vector[N] y;
  {separator.join(declarations)}
}}
parameters {{
  vector[K] beta;
  real<lower=0> sigma;
  {separator.join(parameters)}
}}
transformed parameters {{
  {separator.join(transforms)}
}}
model {{
  beta ~ normal(0, 2.5);
  sigma ~ normal(0, 2.5);
  {separator.join(priors)}
  y ~ normal({predictor}, sigma);
}}
"""
    if generated_quantities:
        code += f"""
generated quantities {{
  vector[N] log_lik;
  array[N] real y_rep;
  {{
    vector[N] eta = {predictor};
    for (n in 1:N) {{
      log_lik[n] = normal_lpdf(y[n] | eta[n], sigma);
      y_rep[n] = normal_rng(eta[n], sigma);
    }}
  }}
}}
"""
    return code, inputs


@dataclass(kw_only=True)
class HierarchyFit(BayesGLMFit):
    """Gaussian fit. levels[name] labels the columns of node_draws(name)."""

    nodes: dict[str, Node | Effect]
    levels: dict[str, pd.Index]
    designs: dict[str, ModelSpec]
    _links: dict[tuple[str, int], np.ndarray]

    def node_draws(self, name: str) -> np.ndarray:
        """Return transformed coefficients in training key order, draws by keys."""
        if name not in self.nodes:
            raise KeyError(name)
        return self.result.stan_variable(f"coef_{name}")

    def _check_parents(self, tables):
        # Prediction can extend a fitted table, but can't reassign existing keys.
        for (name, pos), indices in self._links.items():
            node = self.nodes[name]
            ref = _parameters(node.dist)[pos]
            table = tables.get(node.by)
            if table is None or ref.via is None or ref.via not in table:
                continue
            rows = self.levels[name].get_indexer(table[node.by])
            seen = rows >= 0
            actual = _keys(table.loc[seen], ref.via)
            expected = self.levels[ref.name][indices[rows[seen]]]
            if not (actual == expected).all():
                raise ValueError(f"Cannot change fitted {ref.via} for {name}")

    def _coefficients(self, layout, rng):
        values = {}
        for name, node in self.nodes.items():
            keys = layout.levels[name]
            if not len(keys):
                continue
            index = self.levels[name].get_indexer(keys)
            fresh = index < 0
            if not fresh.any():
                values[name] = self.node_draws(name)[:, index]
                continue
            shape = (len(self.alpha_draws()), int(fresh.sum()))
            if isinstance(node.dist, StudentT):
                raw = rng.standard_t(node.dist.df, size=shape)
            else:
                raw = rng.normal(size=shape)
                if isinstance(node.dist, HalfNormal):
                    raw = np.abs(raw)
            loc, scale = [
                values[arg.name][:, layout.links[name, pos]] if isinstance(arg, Ref) else arg
                for pos, arg in enumerate(_parameters(node.dist))
            ]
            out = np.empty((shape[0], len(keys)))
            out[:, fresh] = loc + scale * raw
            if not fresh.all():
                out[:, ~fresh] = self.node_draws(name)[:, index[~fresh]]
            values[name] = out
        return values

    def linear_predictor(self, data, *, tables=None, allow_new_groups=False, rng=None):
        """Reuse fitted keys and optionally sample each new node/key once per draw."""
        if not len(data):
            raise ValueError("Empty prediction data")
        tables = tables or {}
        layout = _layout(self.nodes, data, tables, self.levels, allow_new_groups)
        self._check_parents(tables)
        values = self._coefficients(layout, rng or np.random.default_rng())
        fixed = _matrix(_predict_design(self.model_spec, data), "fixed effects")
        x = fixed[:, int("1" in self.model_spec.term_indices) :]
        eta = self.alpha_draws()[:, None] + self.beta_draws() @ x.T
        for name, spec in self.designs.items():
            column = _column(_predict_design(spec, data), name)
            eta += values[name][:, layout.rows[name]] * column
        return eta

    def posterior_epred(self, data, *, tables=None, allow_new_groups=False, rng=None):
        """Conditional Gaussian means with one column per observation."""
        return self.linear_predictor(
            data, tables=tables, allow_new_groups=allow_new_groups, rng=rng
        )

    def posterior_predict(self, data, *, tables=None, allow_new_groups=False, rng=None):
        """Replicate Gaussian outcomes with independent observation noise."""
        rng = rng or np.random.default_rng()
        eta = self.linear_predictor(data, tables=tables, allow_new_groups=allow_new_groups, rng=rng)
        return rng.normal(eta, self.result.stan_variable("sigma")[:, None])


def stan_hierarchy(
    formula: str,
    data: pd.DataFrame,
    *,
    nodes: Mapping[str, Node | Effect],
    tables: Mapping[str, pd.DataFrame] | None = None,
    generated_quantities: bool = True,
    cache_dir: str | Path | None = None,
    **sample_kwargs,
) -> HierarchyFit:
    """Sample a Gaussian model with fixed and keyed scalar Formulaic terms.

    Tables are keyed by grouping column name. Each row identifies one
    level and its parent keys. A Ref without via is global or same-key.
    Pass CmdStanPy sampling options as keyword arguments.
    """
    if not len(data):
        raise ValueError("Empty training data")
    if "family" in sample_kwargs:
        raise ValueError("stan_hierarchy supports Gaussian identity only. Omit family.")
    ordered = _ordered(nodes)
    layout = _layout(ordered, data, tables or {})
    fixed = model_matrix(formula, data, na_action="raise", output="pandas")
    y = _column(fixed.lhs, "response")
    spec = fixed.rhs.model_spec
    intercept = "1" in spec.term_indices
    x = _matrix(fixed.rhs, "fixed effects")[:, int(intercept) :]
    code, inputs = _program(ordered, layout, intercept, generated_quantities)
    inputs.update(N=len(y), K=x.shape[1], y=y, X=x)
    designs = {}
    for name, node in ordered.items():
        if isinstance(node, Effect):
            design = model_matrix(node.term, data, na_action="raise", output="pandas")
            inputs[f"design_{name}"] = _column(design, name)
            designs[name] = design.model_spec
    model = _model(write_model_cache(code, cache_dir), compile=True)
    result = model.sample(data=inputs, **sample_kwargs)
    return HierarchyFit(
        formula=formula,
        family=gaussian(),
        result=result,
        model_spec=spec,
        response_name=fixed.lhs.columns[0],
        columns=list(fixed.rhs.columns[int(intercept) :]),
        generated_quantities=generated_quantities,
        nodes=ordered,
        levels=layout.levels,
        designs=designs,
        _links=layout.links,
    )
