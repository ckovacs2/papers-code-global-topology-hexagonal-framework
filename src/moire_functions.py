# Standard library
import os
import pickle
from pathlib import Path
from typing import Literal

# Third-party libraries
import numpy as np
from tqdm import tqdm
from shapely.geometry import Point, Polygon
from gudhi.wasserstein import wasserstein_distance
from gph import ripser_parallel

# Local modules
from utils import ripser_to_gd
from delta_separation import DeltaSeparation
from models import (
    ConfigModel, 
    AbstractPersistenceModel, 
    DistancesModel
)

class HoneycombPipeline(AbstractPersistenceModel):
    def __init__(
        self,
        angles: list[int] | list[float],
        fix_box_size: bool = True,
        bond_length: int | float = 1,
        n_threads: int | None = None,
        verbose: bool = False,
        sep_method: Literal["naive", "graph"] = "naive",
        overwrite_save: bool = False,
        noise_level: float = 0.0,
        apply_noise_to: float = 0.0,
        trial: int = 0,
    ):
        self.angles = angles
        self.data_dir = Path('data')
        self.fix_box_size = fix_box_size
        self.bond_length = bond_length
        self.n_threads = self._verify_n_threads(n_threads)
        self.L: int = 0
        self.verbose = verbose
        self.sep_method = sep_method
        self.overwrite_save = overwrite_save
        self.noise_level = noise_level
        self.apply_noise_to = self._verify_apply_noise_to(apply_noise_to)
        self.seed = 12011997
        self.trial = trial  # default trial number

        # Random number generator
        self.rng = np.random.default_rng(self.seed + self.trial)
        self._construct_addifiers()

    def _verify_n_threads(self, n_threads: int | None) -> int:
        """Verify the number of threads to use.

        :param n_threads: The number of threads to use.
        :type n_threads: int | None
        :return: The verified number of threads.
        :rtype: int
        """
        return n_threads or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))  # type: ignore

    def _verify_apply_noise_to(self, apply_noise_to: float) -> float:
        """Verify the apply_noise_to parameter.

        :param apply_noise_to: The fraction of noise to apply.
        :type apply_noise_to: float
        :raises ValueError: If apply_noise_to is not between 0.0 and 1.0.
        :return: The verified apply_noise_to value.
        :rtype: float
        """
        if not (0.0 <= apply_noise_to <= 1.0):
            raise ValueError("apply_noise_to must be between 0.0 and 1.0")
        apply_noise_to = round(apply_noise_to, 2)
        return apply_noise_to

    def _construct_addifiers(self):
        """Construct the addifiers for the file name.

        :return: The constructed addifiers.
        :rtype: None
        """
        add_noise = self.noise_level > 0 and self.apply_noise_to > 0
        noise = f"_noise={self.noise_level:.1e}" if add_noise else ""
        applynoise = (
            f"_applyto={self.apply_noise_to:.2f}" if add_noise else ""
        )
        seed_str = (
            f"_seed={self.seed}" if add_noise else ""  
        )

        trial_str = (
            f"_trial={self.trial}" if self.trial > 0 and add_noise else ""
        )
            
        self._addifiers_no_fix = "".join([noise, applynoise, seed_str, trial_str]) 
        fix = "_fixed" if self.fix_box_size else "_unfixed"
        self._addifiers = "".join([fix, self._addifiers_no_fix])
        return None

    def _regular_hexagon(self, L: int | float) -> Polygon:
        """Construct a regular hexagon.

        :param L: The distance from the center to a vertex.
        :type L: int | float
        :return: The constructed hexagon.
        :rtype: Polygon
        """
        vertices = []
        for i in range(6):
            angle = 2 * np.pi * i / 6 + np.pi / 2
            x = L * np.cos(angle)
            y = L * np.sin(angle)
            vertices.append((x, y))
        vertices = np.array(vertices)
        return Polygon(vertices)

    def _create_base_structure(self, angle: int | float) -> np.ndarray:
        """Create the base structure for the moiré pattern.

        :param angle: The angle to use for the base structure.
        :type angle: int | float
        :return: The created base structure.
        :rtype: np.ndarray
        """
        if self.verbose:
            print("Building base square structure...")

        self.L = np.ceil(self.bond_length / (2 * np.sin(np.radians(angle) / 2))).astype(
            int
        )

        # lattice vectors
        a = (self.bond_length / 2) * np.array([[np.sqrt(3), -np.sqrt(3)], [3, 3]])

        # √3 x √3
        # θ = np.pi / 6
        # R = np.array([[np.cos(θ), -np.sin(θ)], [np.sin(θ), np.cos(θ)]])
        # α = np.matmul(R, np.sqrt(3) * a)

        # basis vectors
        b = np.array([[np.sqrt(3) / 2, 0], [1 / 2, 1]])

        point_cloud = []
        points = np.arange(-self.L, self.L)
        for n1 in points:
            for n2 in points:
                point_cloud.append(n1 * a[:, 0] + n2 * a[:, 1] + b[:, 0])
                point_cloud.append(n1 * a[:, 0] + n2 * a[:, 1] + b[:, 1])

        point_cloud = np.array(point_cloud)

        if self.verbose:
            print(f"Lattice Constant: L={self.L}")
            print(f"Size of base structure: {point_cloud.shape}\n")
            if self.noise_level > 0:
                print(f"Added Uniform noise with range={self.noise_level}\n")
        return point_cloud

    def create_moire(self) -> dict[float, np.ndarray]:
        """Create the moiré pattern.

        :return: The created moiré pattern.
        :rtype: dict[float, np.ndarray]
        """

        # Find the appropriate L values for each angle
        def find_L(angles):
            L_dict = {}
            def L(x):
                return int(
                    np.ceil(self.bond_length / (2 * np.sin(np.radians(x) / 2)))
                )
            
            for angle in angles:
                if angle == 0:
                    L_dict[angle] = L(smallest_nonzero)
                else:
                    L_dict[angle] = L(angle)
            return L_dict

        # Create a rotation matrix for a given angle
        def rotation_matrix(angle):
            return np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )

        dir_path = self.data_dir / "hexagonal_moire"
        dir_path.mkdir(parents=True, exist_ok=True)

        # construct the file name
        file_name = f"moire{self._addifiers}.pkl"

        # ensure angles are np.arrays of (n,)
        angle_degrees = np.asarray(self.angles).ravel()

        # get smallest nonzero angle from array of angles
        smallest_nonzero = min(angle_degrees[angle_degrees > 0])

        # extract all side lengths per angle
        self.L_dict = find_L(angle_degrees)

        total_path = dir_path / file_name
        if total_path.exists() and not self.overwrite_save:
            if self.verbose:
                print(f"{file_name} exists. Loading now...")
            with open(total_path, "rb") as f:
                return pickle.load(f)

        if self.verbose:
            if not self.overwrite_save:
                print(f"{file_name} doesn't exist. Creating and saving now...")
            else:
                print(f"Overwriting {file_name} now...")

        # use smallest nonzero angle as size of base structure
        structure = self._create_base_structure(smallest_nonzero)

        honeycombs = {}
        with tqdm(total=len(self.L_dict)) as pbar:
            for angle, L in self.L_dict.items():
                angle = float(angle)
                top_layer = structure.copy()
                rotated_top_layer = top_layer @ rotation_matrix(np.radians(angle))
                total = np.concatenate([structure, rotated_top_layer], axis=0)

                # if we fix the box size, we generate a hexagonal bilayer system with the same sidelength
                curr_L = 0
                if self.fix_box_size:
                    curr_L = self.L
                # if not we allow the side length to change as a function of angle
                else:
                    if angle > 0:
                        curr_L = L
                    else:
                        curr_L = self.bond_length

                pbar.set_description(f"Moire at {angle:.3f}° with L={curr_L}")
                hexagon = self._regular_hexagon(curr_L)
                hexagon_buf = hexagon.buffer(0.01 * self.bond_length, join_style='mitre')

                if not self.fix_box_size and np.isclose(angle, 0.0):
                    inside_points = np.unique(np.array(hexagon.exterior.coords).reshape(-1, 2), axis=0)
                else:
                    inside_points = np.array([pt for pt in total if hexagon_buf.covers(Point(pt[:2]))])
                   
                # Add noise to the structure if twisted
                if self.noise_level > 0 and angle > 0:
                    num_points = inside_points.shape[0]
                    num_noisy_points = int(self.apply_noise_to * num_points)

                    if self.verbose:
                        print(f"Noise applied to {num_noisy_points}/{num_points} atoms.")

                    indices = self.rng.choice(
                        num_points, num_noisy_points, replace=False
                    )
                    noise = self.rng.uniform(
                        low=-self.noise_level,
                        high=self.noise_level,
                        size=(num_noisy_points, 2),
                    )
                    inside_points[indices] += noise

                honeycombs[angle] = inside_points
                pbar.update(1)

        # Save the honeycomb structures
        with open(total_path, "wb") as f:
            pickle.dump(honeycombs, f)

        return honeycombs

    def compute_persistence(self) -> dict[float, np.ndarray]:
        """Compute the persistence diagrams for the moiré patterns.

        :return: The persistence diagrams for each angle.
        :rtype: dict[float, np.ndarray]
        """

        if self.verbose:
            print("Generating varying Moire for the hexagonal lattice...")
        self.moires = self.create_moire()

        # Create the directory for persistence data
        dir_path = self.data_dir / "persistence_data_hexagon_cut"
        dir_path.mkdir(parents=True, exist_ok=True)

        # Define the file name and path for saving/loading the persistence diagrams
        file_name = f"persistences{self._addifiers}.pkl"
        total_path = dir_path / file_name

        # Define the maximum threshold for persistence computation
        max_thresh = 4 * self.bond_length
        if total_path.exists() and not self.overwrite_save:
            if self.verbose:
                print(f"{file_name} exists. Loading now...")
            with open(total_path, "rb") as file:
                persistences = pickle.load(file)
        else:
            if self.verbose:
                print(f"{file_name} doesn't exist. Creating and saving now...")
                print(f"Computing with the threshold: {max_thresh:.4f}")

            persistences = dict()
            for angle, moire in tqdm(
                self.moires.items(),
                total=len(self.moires),
                desc="Creating persistences",
            ):
                rips = ripser_parallel(
                    X=moire, thresh=max_thresh, n_threads=self.n_threads
                )
                rips_diagram = rips["dgms"]
                rips_pers = ripser_to_gd(rips_diagram, dim=1)
                persistences[angle] = rips_pers

            with open(total_path, "wb") as file:
                pickle.dump(persistences, file)

        return persistences

    def compute_persistent_distance(
        self, norm: int = 2, power: int = 2, tolerance: float = 0.0
    ) -> dict[float, float]:
        self.persistences = self.compute_persistence()

        sep = "_separated_" if tolerance > 0 else "_"
        fix = "fixed" if self.fix_box_size else "unfixed"
        dir_path = self.data_dir / f"distance_data{sep}hexagonal_cut/{fix}"
        os.makedirs(dir_path, exist_ok=True)

        # define filename and path to save/load the distances
        method = "_graph" if self.sep_method == "graph" else ""
        if tolerance > 0:
            file_name = (
                f"distances_tol={tolerance:.0e}{self._addifiers_no_fix}{method}.pkl"
            )
        else:
            file_name = f"distances_nonseparated{self._addifiers_no_fix}.pkl"
        total_path = dir_path / file_name

        # load the data if it exists
        if total_path.exists() and not self.overwrite_save:
            if self.verbose:
                print(f"{file_name} exists. Loading now...")
            with open(total_path, "rb") as file:
                self.distances = pickle.load(file)

        else:
            if self.verbose:
                print(f"{file_name} doesn't exist. Creating and saving now...")
            self.distances: dict[float, float] = dict()

            reference_diagram = self.persistences[0]
            if tolerance > 0:
                reference_diagram = DeltaSeparation(
                    method=self.sep_method  # type: ignore
                ).collect(D=reference_diagram, delta=tolerance)

            for angle, diagram in tqdm(
                self.persistences.items(),
                total=len(self.persistences),
                desc="Creating distances",
            ):
                if not angle > 0:
                    continue

                if tolerance > 0:
                    diagram = DeltaSeparation(
                        method=self.sep_method  # type: ignore
                    ).collect(diagram, delta=tolerance)

                self.distances[angle] = wasserstein_distance(  # type: ignore
                    reference_diagram, diagram, order=power, internal_p=norm
                )

            with open(total_path, "wb") as file:
                pickle.dump(self.distances, file)

        return self.distances


def collect_honeycomb_across_parameters(
    angles: list[float],
    tolerances: list[float],
    method: Literal["naive", "graph"] = "graph",
    noise: float = 0,
    apply_noise_to: float = 0.0,
    verbose: bool = False,
    overwrite: bool = False,
    num_trials: int = 1
):
    datas:dict[int, list[DistancesModel]] = dict()
    fixeds: dict[int, HoneycombPipeline] = dict()
    unfixeds: dict[int, HoneycombPipeline] = dict()
    configs: dict[int, ConfigModel] = dict()

    if num_trials > 1 and (noise <= 0 or apply_noise_to <= 0):
        raise ValueError("num_trials > 1 only makes sense when noise is applied.")

    for trial in range(num_trials):
        config = {
            "bond_length": 1,
            "angles": angles,
            "sep_method": method,
            "data_dir": Path("data"),
            "verbose": verbose,
            "overwrite_save": overwrite,
            "noise_level": noise,
            "apply_noise_to": apply_noise_to,
            "trial": trial,
        }
        configs[trial] = ConfigModel(**config)

        pipeline_config = {
            "angles": angles,
            "sep_method": method,
            "verbose": verbose,
            "overwrite_save": overwrite,
            "noise_level": noise,
            "apply_noise_to": apply_noise_to,
            "trial": trial,
        }

        fixed = HoneycombPipeline(fix_box_size=True, **pipeline_config)
        fixeds[trial] = fixed
        unfixed = HoneycombPipeline(fix_box_size=False, **pipeline_config)
        unfixeds[trial] = unfixed

        data = []
        for tol in tolerances:
            model = DistancesModel(
                fixed=fixed.compute_persistent_distance(tolerance=tol),
                unfixed=unfixed.compute_persistent_distance(tolerance=tol),
                fixed_diagrams=fixed.persistences,
                unfixed_diagrams=unfixed.persistences,
                tol=tol,
                trial=trial if num_trials > 1 else 0
            )
            data.append(model)
        datas[trial] = data

    return datas, configs, fixeds, unfixeds
