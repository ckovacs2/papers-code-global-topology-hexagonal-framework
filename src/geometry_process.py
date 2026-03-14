import numpy as np
from scipy.spatial.distance import directed_hausdorff

from moire_functions import HoneycombPipeline
from shape_construction import _construct_reference


def compute_hausdorff(setA: np.ndarray, setB: np.ndarray) -> float:
    """
    Compute the Hausdorff distance between two sets of points.
    """
    d_AB = directed_hausdorff(setA, setB)[0]
    d_BA = directed_hausdorff(setB, setA)[0]
    return max(d_AB, d_BA)


def _run_once(
    moires: dict[float, np.ndarray],
    pipeline: HoneycombPipeline,
    scale_to_same_size: bool = False,
) -> dict[float, float]:
    non_zero_moires = {k: v for k, v in moires.items() if k != 0}
    if not scale_to_same_size:
        zero_moire = moires[0]
        scores = {
            angle: compute_hausdorff(zero_moire, lattice)
            for angle, lattice in non_zero_moires.items()
        }
        return scores

    else:
        scores = {}
        for angle, lattice in non_zero_moires.items():
            zero_moire = _construct_reference(
                L=pipeline.L_dict[angle], bond_length=pipeline.bond_length
            )
            scores[angle] = compute_hausdorff(zero_moire, lattice)
        return scores


def compute_hausdorff_across_angles(
    pipelines: dict[int, HoneycombPipeline], scale_to_same_size: bool = False
) -> dict[int, dict[float, float]]:
    total_scores = {
        trial: _run_once(
            moires=pipeline.moires,
            scale_to_same_size=scale_to_same_size,
            pipeline=pipeline,
        )
        for trial, pipeline in pipelines.items()
    }
    return total_scores
