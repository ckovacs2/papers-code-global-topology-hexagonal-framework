from typing import Literal
import numpy as np
from scipy.spatial import cKDTree


class DeltaSeparation:
    """
    Deterministic persistence-prioritized greedy delta-separation.

    Ordering rule:
    1. Decreasing persistence (d - b)
    2. Increasing birth
    3. Increasing death

    The ``graph`` option is kept for backward compatibility, but it is really
    a KD-tree accelerated implementation of the same greedy rule.
    """

    def __init__(self, method: Literal["naive", "graph", "kdtree"] = "kdtree"):
        if method not in {"naive", "graph", "kdtree"}:
            raise ValueError("method must be one of {'naive', 'graph', 'kdtree'}")
        self.method = "kdtree" if method == "graph" else method

    @staticmethod
    def _validate_array(D: np.ndarray) -> np.ndarray:
        D = np.asarray(D, dtype=float)

        if D.ndim != 2 or D.shape[1] != 2:
            raise ValueError("D must be a NumPy array of shape (n, 2).")

        if not np.all(np.isfinite(D)):
            raise ValueError("D must contain only finite values.")

        # Optional safety check for persistence diagrams
        if np.any(D[:, 1] < D[:, 0]):
            raise ValueError("Each point must satisfy death >= birth.")

        return D

    @staticmethod
    def _order_points(D: np.ndarray) -> np.ndarray:
        """
        Deterministic lexicographic ordering:
        primary   -> decreasing persistence
        secondary -> increasing birth
        tertiary  -> increasing death
        """
        persistence = D[:, 1] - D[:, 0]

        # np.lexsort uses the LAST key as the primary sort key.
        order = np.lexsort(
            (
                D[:, 1],  # tertiary: death
                D[:, 0],  # secondary: birth
                -persistence,  # primary: decreasing persistence
            )
        )
        return D[order]

    @staticmethod
    def _empty_output() -> np.ndarray:
        return np.empty((0, 2), dtype=float)

    def _ds_naive(self, D: np.ndarray, delta: float) -> np.ndarray:
        selected: list[np.ndarray] = []

        for p in D:
            if all(np.linalg.norm(p - q) > delta for q in selected):
                selected.append(p)

        if not selected:
            return self._empty_output()

        return np.vstack(selected).astype(float, copy=False)

    def _ds_kdtree(self, D: np.ndarray, delta: float) -> np.ndarray:
        if len(D) == 0:
            return self._empty_output()

        tree = cKDTree(D)
        keep = np.ones(len(D), dtype=bool)

        for i, p in enumerate(D):
            if not keep[i]:
                continue

            neighbors = tree.query_ball_point(p, r=delta, p=2)

            # Suppress every point in the closed delta-ball except the current one.
            for j in neighbors:
                if j != i:
                    keep[j] = False

        return D[keep]

    def collect(self, D: np.ndarray, delta: float = 1e-5) -> np.ndarray:
        if delta < 0:
            raise ValueError("delta must be nonnegative.")

        D = self._validate_array(D)
        D = self._order_points(D)

        if self.method == "naive":
            return self._ds_naive(D, delta)
        if self.method == "kdtree":
            return self._ds_kdtree(D, delta)

        raise RuntimeError("Unreachable state.")
