"""Render the Markdown estimator guides alongside pdoc's live signatures."""

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path

import pdoc


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/docs"))
    args = parser.parse_args()
    docs = Path(__file__).resolve().parent
    modules = ["lapylace"]
    import_module("lapylace").__doc__ += """

## Estimator guides

- [Bayesian GLMs, priors and prediction](lapylace/glm.html)
- [Normal means and Stein shrinkage](lapylace/ebayes/normal.html)
- [Marginal and prior modeling](lapylace/ebayes/mixture.html)
- [Fay-Herriot and split-sample regression](lapylace/ebayes/regression.html)
"""
    import_module("lapylace.ebayes").__doc__ += """

## Mathematical details

- [Normal means and Stein shrinkage](ebayes/normal.html)
- [Marginal and prior modeling](ebayes/mixture.html)
- [Fay-Herriot and split-sample regression](ebayes/regression.html)
"""
    for module in ("glm", "ebayes.normal", "ebayes.mixture", "ebayes.regression"):
        name = "lapylace." + module
        guide = docs / (module.split(".")[-1] + ".md")
        import_module(name).__doc__ = guide.read_text(encoding="utf-8")
        modules.append(name)
    pdoc.render.configure(math=True, docformat="markdown", show_source=False)
    pdoc.pdoc(*modules, output_directory=args.output)


if __name__ == "__main__":
    main()
