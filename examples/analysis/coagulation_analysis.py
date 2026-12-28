"""Analysis helpers for coagulation example plots."""

from __future__ import annotations

import numpy as np

from .stochparticles_io import ReplicateData, stack_common_time


def _normalize_rows(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=float)
    first = rows[:, :1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(rows, first, out=np.full_like(rows, np.nan), where=first != 0.0)


def normalized_number(reps: list[ReplicateData]) -> tuple[np.ndarray, np.ndarray]:
    time, rows = stack_common_time(reps, "number_concentration")
    return time, _normalize_rows(rows)


def normalized_diameter(
    reps: list[ReplicateData], key: str = "mean_diameter"
) -> tuple[np.ndarray, np.ndarray]:
    time, rows = stack_common_time(reps, key)
    return time, _normalize_rows(rows)


def integrated_kernel_fractions(reps: list[ReplicateData]) -> dict[str, np.ndarray]:
    """Integrate each signed rate on its replicate's save grid, then normalize."""
    fields = {
        "Brownian": "rate_brownian",
        "Still-air gravity": "rate_gravity_still",
        "Turbulence increment": "rate_turbulence_increment",
    }
    fractions = {label: [] for label in fields}
    for rep in reps:
        time = rep.arrays["time"]
        total = np.trapezoid(rep.arrays["rate_total"], time)
        for label, field in fields.items():
            value = np.trapezoid(rep.arrays[field], time) / total if total > 0 else np.nan
            fractions[label].append(value)
    return {label: np.asarray(values) for label, values in fractions.items()}


def effective_number_loss_rate(reps: list[ReplicateData]) -> np.ndarray:
    """Return replicate-level first-order number-loss rates [s^-1]."""

    rates = []
    for rep in reps:
        time = np.asarray(rep.arrays["time"], dtype=float)
        number = np.asarray(rep.arrays["number_concentration"], dtype=float)
        if time.size < 2 or number.size < 2:
            rates.append(np.nan)
            continue
        n0 = float(number[0])
        n1 = float(number[-1])
        duration = float(time[-1] - time[0])
        if n0 <= 0.0 or n1 <= 0.0 or duration <= 0.0:
            rates.append(np.nan)
            continue
        rates.append(-np.log(n1 / n0) / duration)
    return np.asarray(rates, dtype=float)

def dataset_series(reps: list[ReplicateData], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Stack one scalar time-series dataset across replicates: rows = replicates."""
    time = reps[0].arrays["time"]
    rows = np.vstack([np.asarray(rep.arrays[key], dtype=float) for rep in reps])
    return time, rows
