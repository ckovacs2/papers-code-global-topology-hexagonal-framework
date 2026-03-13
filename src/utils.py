"""
Utility functions for geometric conversion, persistence diagram processing,
and commensurate lattice analysis for hexagonal bilayer structures.
"""

import inspect
from typing import Callable

import numpy as np
import pandas as pd

# -------------------------------------------------------------------------
# Type aliases
# -------------------------------------------------------------------------
persistence_row = tuple[int, tuple[float, float]]
numeric = int | float


# -------------------------------------------------------------------------
# Geometry and persistence conversions
# -------------------------------------------------------------------------
def convert_to_hexagonal(structure: np.ndarray) -> dict[str, np.ndarray]:
    """Convert Cartesian coordinates to hexagonal lattice coordinates."""
    x, y = structure[:, 0], structure[:, 1]
    return {
        "x": x - y * 0.5,
        "y": y * np.sqrt(3) / 2,
    }


def gd_to_np(dgm, dim: int = 1, remove_inf: bool = False) -> np.ndarray:
    """Convert a Gudhi-style diagram to a NumPy array for the given dimension."""
    data = np.reshape([pair for d, pair in dgm if d == dim], (-1, 2))
    if remove_inf:
        data = data[~np.isinf(data).any(axis=1)]
    return data


def ripser_to_gd(
    data: list[tuple[float,...]], 
    dim: int | None = None
) -> np.ndarray | list[tuple[int, tuple[float, float]]]:
    """
    Convert Ripser output to Gudhi-like (dim, (birth, death)) format.

    Args:
        data: List of persistence diagrams from Ripser.
        dim: Specific dimension to extract, or None for all.

    Returns:
        If dim is specified, returns an (N, 2) NumPy array.
        Otherwise, returns a list of (dim, (birth, death)) tuples.
    """
    new_data = [(d, pair) for d, diagram in enumerate(data) for pair in diagram]
    if isinstance(dim, int):
        new_data = [row[1] for row in new_data if row[0] == dim]
        return np.reshape(new_data, (-1, 2))
    return new_data


def convert_to_float(val, r: int = 2) -> float:
    """Safely convert a value (float, str, or NumPy scalar) to a rounded float."""
    if isinstance(val, float):
        return round(val, r)
    if isinstance(val, str):
        return round(float(val), r)
    return round(val.item(), r)


# -------------------------------------------------------------------------
# Hausdorff distance computations
# -------------------------------------------------------------------------
def directed_hausdorff(
    set1: np.ndarray, set2: np.ndarray, func: Callable | None = None
) -> float:
    """
    Compute the directed Hausdorff distance from set1 to set2.

    Args:
        set1: Array of shape (N, D)
        set2: Array of shape (M, D)
        func: Optional custom distance function between two points.

    Returns:
        Directed Hausdorff distance from set1 to set2.
    """
    if func is not None:
        assert len(inspect.signature(func).parameters) == 2, (
            "Custom distance function must take two arguments"
        )

    max_dist = 0.0
    for a in set1:
        min_dist = np.inf
        for b in set2:
            dist = func(a, b) if func else np.linalg.norm(a - b)
            min_dist = min(min_dist, dist)
        max_dist = max(max_dist, min_dist)
    return max_dist  # type: ignore


def compute_hausdorff(
    u: np.ndarray, v: np.ndarray, func: Callable | None = None
) -> float:
    """Compute the symmetric Hausdorff distance between two point sets."""
    return max(
        directed_hausdorff(u, v, func=func),
        directed_hausdorff(v, u, func=func),
    )


# -------------------------------------------------------------------------
# Commensurability for honeycomb lattices
# -------------------------------------------------------------------------
def honeycomb_commensurate(
    input_angles: np.ndarray, Lmax: int = 40, derr: float = 1e-6
) -> list[float]:
    """
    Compute commensurate twist angles for a hexagonal (honeycomb) lattice.

    Args:
        input_angles: Array of candidate angles in degrees.
        Lmax: Integer search limit for (m, n) lattice pairs.
        derr: Numerical tolerance on r ≈ 1 condition.

    Returns:
        Sorted list of commensurate twist angles (degrees).
    """
    rows = []
    for m in range(-Lmax, Lmax):
        for n in range(-Lmax, Lmax):
            denom = m**2 - m * n + n**2
            if np.allclose(denom, 0):
                continue
            ratio = (1 + m + m**2 + n - m * n + n**2) / denom
            if m * n == 0 or ratio <= 0:
                continue
            r = np.sqrt(ratio)
            theta = np.arctan(
                np.sqrt(3) * (m - n) / (m + 2 * m**2 + n - 2 * m * n + 2 * n**2)
            )
            if (1 - derr) < r < (1 + derr) and theta > 0:
                rows.append([m, n, r, theta * 180 / np.pi])

    tri_rows = pd.DataFrame(rows, columns=["m", "n", "r", "Angle"])
    tri_rows = tri_rows[
        (tri_rows["Angle"] >= float(np.min(input_angles[input_angles > 0])))
        & (tri_rows["Angle"] <= float(np.max(input_angles)))
    ]
    return sorted(tri_rows["Angle"].values.tolist())
