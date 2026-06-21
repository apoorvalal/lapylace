from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Prior:
    """Scalar prior template applied independently to regression terms."""

    distribution: str
    location: float = 0.0
    scale: float = 1.0
    df: float | None = None

    def stan_lpdf(self, variable: str) -> str:
        if self.distribution == "normal":
            return f"{variable} ~ normal({self.location}, {self.scale});"
        if self.distribution == "student_t":
            return f"{variable} ~ student_t({self.df}, {self.location}, {self.scale});"
        if self.distribution == "cauchy":
            return f"{variable} ~ cauchy({self.location}, {self.scale});"
        if self.distribution == "exponential":
            return f"{variable} ~ exponential({1 / self.scale});"
        raise ValueError(f"Unsupported prior distribution: {self.distribution}")


def normal(location: float = 0.0, scale: float = 1.0) -> Prior:
    return Prior("normal", location=location, scale=scale)


def student_t(df: float = 3.0, location: float = 0.0, scale: float = 2.5) -> Prior:
    return Prior("student_t", location=location, scale=scale, df=df)


def cauchy(location: float = 0.0, scale: float = 2.5) -> Prior:
    return Prior("cauchy", location=location, scale=scale)


def exponential(scale: float = 1.0) -> Prior:
    return Prior("exponential", location=0.0, scale=scale)
