import numpy as np
from typing import Literal
from scipy.spatial import cKDTree  # type: ignore


class DeltaSeparation:
    def __init__(self, method: Literal["naive", "graph"] = "graph"):
        self.method = method

    def _process_array(self, D: np.ndarray):
        assert D.shape[1] == 2, ""
        D = D[np.argsort(-(D[:, 1] - D[:, 0]))]
        return np.array(D, dtype=float)

    def _ds_naive(self, D, delta) -> np.ndarray:
        S = []
        for p in D:
            if all(np.linalg.norm(p - q) > delta for q in S):
                S.append(p)
        return np.array(S)

    def _ds_graph(self, D, delta):
        tree = cKDTree(D)
        keep = np.ones(len(D), dtype=bool)

        for i, p in enumerate(D):
            if not keep[i]:
                continue
            neighbors = tree.query_ball_point(p, r=delta)

            # suppress all neighbors except the current point
            for j in neighbors:
                if j != i:
                    keep[j] = False

        return D[keep]

    def collect(self, D: np.ndarray, delta: float = 1e-3):
        D_processed = self._process_array(D)
        if self.method == "naive":
            return self._ds_naive(D_processed, delta)
        elif self.method == "graph":
            return self._ds_graph(D_processed, delta)
        else:
            raise ValueError("Method can only be 'naive' or 'graph'.")
