from dataclasses import dataclass
import numpy as np
from typing import Literal
from pathlib import Path
from abc import ABC


class AbstractPersistenceModel(ABC):
    moires: dict[float, np.ndarray]
    L_dict: dict[float, float]
    bond_length: float

    def create_moire(self) -> dict[float, np.ndarray]: ...

    def compute_persistence(self) -> dict[float, np.ndarray]: ...

    def compute_persistence_distance(self, *args) -> dict[float, float]: ...


@dataclass
class ConfigModel:
    bond_length: float
    angles: list[float]
    sep_method: Literal["naive", "graph"]
    data_dir: Path
    verbose: bool
    overwrite_save: bool
    noise_level: float
    apply_noise_to: float
    trial: int


@dataclass
class DistancesModel:
    fixed: dict[float, float]
    unfixed: dict[float, float]
    fixed_diagrams: dict[float, np.ndarray]
    unfixed_diagrams: dict[float, np.ndarray]
    tol: float
    trial: int = 0


@dataclass
class SSFModel:
    S: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    Lx: float
    Ly: float
    grid_size: int


@dataclass
class SSFRunResult:
    angles: list[str]
    distances: np.ndarray


@dataclass
class PeakClassficationResult:
    theta: np.ndarray
    f: np.ndarray
    df: np.ndarray
    s: np.ndarray
    ddf: np.ndarray
    tau: float
    keep_idx: np.ndarray
    remove_idx: np.ndarray
