# Standard library
import math
import os
import pickle
import time
from pathlib import Path
from typing import Literal

# Third-party libraries
import numpy as np
import pandas as pd
from tqdm import tqdm
from shapely.geometry import Point, Polygon
from gudhi.wasserstein import wasserstein_distance
from gph import ripser_parallel
import pymatgen.core as pc
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

# Local modules
from utils import ripser_to_gd
from delta_separation import DeltaSeparation
from models import ConfigModel, AbstractPersistenceModel, DistancesModel


class HoneycombPipeline(AbstractPersistenceModel):
    def __init__(
        self,
        angles: list[int] | list[float],
        data_dir: Path,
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
        self.data_dir = data_dir if isinstance(data_dir, Path) else Path(data_dir)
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
        applynoise = f"_applyto={self.apply_noise_to:.2f}" if add_noise else ""
        seed_str = f"_seed={self.seed}" if add_noise else ""

        trial_str = f"_trial={self.trial}" if self.trial > 0 and add_noise else ""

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
                return int(np.ceil(self.bond_length / (2 * np.sin(np.radians(x) / 2))))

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
                hexagon_buf = hexagon.buffer(
                    0.01 * self.bond_length, join_style="mitre"
                )

                if not self.fix_box_size and np.isclose(angle, 0.0):
                    inside_points = np.unique(
                        np.array(hexagon.exterior.coords).reshape(-1, 2), axis=0
                    )
                else:
                    inside_points = np.array(
                        [pt for pt in total if hexagon_buf.covers(Point(pt[:2]))]
                    )

                # Add noise to the structure if twisted
                if self.noise_level > 0 and angle > 0:
                    num_points = inside_points.shape[0]
                    num_noisy_points = int(self.apply_noise_to * num_points)

                    if self.verbose:
                        print(
                            f"Noise applied to {num_noisy_points}/{num_points} atoms."
                        )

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
    data_dir: Path = Path.cwd().parents[2] / "datas",
    verbose: bool = False,
    overwrite: bool = False,
    num_trials: int = 1,
):
    datas: dict[int, list[DistancesModel]] = dict()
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
            "data_dir": data_dir,
            "verbose": verbose,
            "overwrite_save": overwrite,
            "noise_level": noise,
            "apply_noise_to": apply_noise_to,
            "trial": trial,
        }
        configs[trial] = ConfigModel(**config)

        fixed = HoneycombPipeline(fix_box_size=True, **config)
        fixeds[trial] = fixed
        unfixed = HoneycombPipeline(fix_box_size=False, **config)
        unfixeds[trial] = unfixed

        data = []
        for tol in tolerances:
            model = DistancesModel(
                fixed=fixed.compute_persistent_distance(tolerance=tol),
                unfixed=unfixed.compute_persistent_distance(tolerance=tol),
                fixed_diagrams=fixed.persistences,
                unfixed_diagrams=unfixed.persistences,
                tol=tol,
                trial=trial if num_trials > 1 else 0,
            )
            data.append(model)
        datas[trial] = data

    return datas, configs, fixeds, unfixeds


class RectangularCommensurateAngles:
    def __init__(
        self, Lmax=68, derr=1e-6, rect_params=(3, 1), extra_angles: list[float] = []
    ):
        self.Lmax = Lmax
        self.derr = derr
        self.rect_params = self.__validate_rect_params(rect_params)

        commensurate_angles = self.__rectangular_commensurate()
        if len(extra_angles) > 0:
            self.rect_com = self.__add_extra_angles(extra_angles, commensurate_angles)
        else:
            self.rect_com = commensurate_angles

    def __validate_rect_params(self, params: int | list[int] | tuple[int]) -> list[int]:
        if isinstance(params, int):
            params = [params, params]

        elif isinstance(params, list) or isinstance(params, tuple):
            if len(params) > 2:
                raise ValueError("Must use at most 2 values for params.")
            elif len(params) == 0:
                raise ValueError("Must use at least 1 value for params.")
            elif len(params) == 1:
                params = [params[0], params[0]]

        return params

    def __rectangular_commensurate(self) -> pd.DataFrame:
        if self.rect_params[0] == self.rect_params[1]:
            target_nu = 1
        else:
            target_nu = math.sqrt(self.rect_params[0] / self.rect_params[1])

        rows = []
        for m in range(-self.Lmax, self.Lmax):
            for n in range(-self.Lmax, self.Lmax):
                numerator = 2 * n + 1
                denom = 2 * m - 1
                if np.allclose(denom, 0):
                    continue

                ratio = numerator / denom
                if m * n != 0 and ratio > 0:
                    nu = np.sqrt(ratio)
                    theta = -1 * np.arctan(
                        np.sqrt((2 * m - 1) * (2 * n + 1)) / (2 * m * n + m - n - 1)
                    )
                    if abs(nu - target_nu) <= self.derr:
                        found_angle = round(abs(theta * 180 / math.pi), 6)

                        a_1 = [1, 0]
                        a_2 = [0, nu]
                        L_1 = [m * a_1[0] + n * a_2[0], m * a_1[1] + n * a_2[1]]
                        L_2 = [
                            (1 - m) * a_1[0] + (n + 1) * a_2[0],
                            (1 - m) * a_1[1] + (n + 1) * a_2[1],
                        ]

                        rows.append([m, n, nu, found_angle, L_1, L_2])

        rect_rows = pd.DataFrame(rows, columns=["m", "n", "nu", "Angle", "L_1", "L_2"])
        rect_rows = rect_rows.sort_values(by="Angle")
        rect_rows = rect_rows.drop_duplicates(subset=["Angle"]).reset_index(drop=True)
        return rect_rows

    def __add_extra_angles(
        self, extra_angles, commensurate_angles: pd.DataFrame
    ) -> pd.DataFrame:
        extra_angles = np.array(sorted(extra_angles))

        def find_angle_between(vec1, vec2):
            numerator = np.dot(vec1, vec2)
            denominator = np.linalg.norm(vec1) * np.linalg.norm(vec2)
            cos_theta = numerator / denominator
            theta = np.arccos(cos_theta) * 180 / np.pi
            return theta

        angles = commensurate_angles["Angle"]
        indexes = []
        found_angles = []

        # find all the indexes where the extra angles are in between
        for pa in extra_angles:
            prev_angle: float = commensurate_angles.loc[0, "Angle"]  # type: ignore
            for i, angle in enumerate(angles):
                if prev_angle <= pa < angle:
                    indexes.append(i - 1)
                    found_angles.append(pa)
                    break
                else:
                    prev_angle = angle

        # grab the rows that correspond to the new indexes
        rows = []
        for i, ind in enumerate(indexes):
            row = commensurate_angles.iloc[ind].copy()  # make a proper copy
            row["Angle"] = found_angles[i]  # safely assign
            rows.append(row)
        additional_frame = pd.DataFrame(rows)

        # add the zero angle row to the beginning
        additional_frame = additional_frame.sort_values(by="Angle").reset_index(
            drop=True
        )
        zero_row = additional_frame.iloc[0, :].copy()
        zero_row.loc["Angle"] = 0
        additional_frame = pd.concat(
            [pd.DataFrame([zero_row]), additional_frame]
        ).reset_index(drop=True)

        # only consider the angles between the extra angles min and max
        subset_rect = commensurate_angles[
            (commensurate_angles["Angle"] >= min(extra_angles[extra_angles > 0]))
            & (commensurate_angles["Angle"] <= max(extra_angles))
        ]
        combined_frames = (
            pd.concat([additional_frame, subset_rect])
            .sort_values(by="Angle")
            .reset_index(drop=True)
        )

        # add the angle in between the two vectors
        angle_between = [
            find_angle_between(row["L_1"], row["L_2"])
            for i, row in combined_frames.iterrows()
        ]
        combined_frames["Angle_between"] = angle_between
        return combined_frames


class RectangularPipeline:
    def __init__(
        self,
        bond_length: int | list[int] = 1,
        extra_angles: list[float] = [],
        Lmax: int = 68,
        derr: float = 1e-6,
        fix_box_size: bool = False,
        n_threads: int | None = None,
        verbose: bool = False,
        sep_method: Literal["naive", "graph"] = "naive",
    ):
        self.bond_length = self.__verify_bond_length(bond_length)
        self.extra_angles = extra_angles
        self.Lmax = Lmax
        self.derr = derr
        self.fix_box_size = fix_box_size
        self.n_threads = self.__verify_n_threads(n_threads)
        self.verbose = verbose
        self.sep_method = sep_method

        # create base cif_file
        self.__initialize_cif_file()

    def __verify_n_threads(self, n_threads):
        return n_threads or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))  # type: ignore

    def __verify_bond_length(self, bond_length):
        if isinstance(bond_length, int):
            return bond_length
        elif isinstance(bond_length, list):
            if len(bond_length) > 2:
                raise ValueError(
                    "Bondlength must either be 1 value (square) or two (rectangle)"
                )
            else:
                return bond_length
        else:
            raise ValueError(
                "Bondlength must either be 1 value (square) or two (rectangle)"
            )

    def __initialize_cif_file(self):
        if isinstance(self.bond_length, int):
            self.a, self.b = self.bond_length, self.bond_length
        else:
            self.a, self.b = self.bond_length

        lattice = Lattice.from_parameters(
            self.a * 2, self.b * 2, 10, 90, 90, 90, pbc=(False, False, False)
        )
        coords = [[0, 0, 0], [self.a, 0, 0], [0, self.b, 0], [self.a, self.b, 0]]
        structure = Structure(lattice, ["P"] * 4, coords, coords_are_cartesian=True)
        CifWriter(structure).write_file("temp.cif")

        return None

    def __create_twisted_structure(
        self, ms: int, ns: int, angle: float | None = None
    ) -> Structure:
        start = time.time()
        struct1 = pc.Structure.from_file("temp.cif")
        struct2 = struct1.copy()
        ve = struct1.lattice.matrix

        if angle is None:
            theta = -np.arctan(
                np.sqrt((2 * ms - 1) * (2 * ns + 1)) / (2 * ms * ns + ms - ns - 1)
            )
        else:
            theta = -np.abs(angle)

        v = np.sqrt((2 * ms - 1) / (2 * ns + 1))
        re = v * ve[0, 0] / ve[1, 1]

        # make moire lattice vector, unit cell vector angle as 120 degree

        self.L1a = ms * ve[0] + ns * ve[1]  # n,-m
        self.L1b = (1 - ms) * ve[0] + (ns + 1) * ve[1]  # m,m+n

        mvec = np.vstack((self.L1a, self.L1b, ve[2]))

        struct1.make_supercell([4 * abs(ms) + np.abs(ns), 4 * abs(ms) + np.abs(ns), 1])
        struct2.make_supercell([4 * abs(ms) + np.abs(ns), 4 * abs(ms) + np.abs(ns), 1])

        # svec = struct1.lattice.matrix
        na = len(struct1.atomic_numbers)
        s1 = struct1.copy()
        s2 = struct2.copy()
        al = np.arange(0, na)

        clist = struct1.cart_coords
        alist = np.array(struct1.atomic_numbers)
        center = clist[alist == 15].mean(axis=0)

        # find invariant W atom in layer2
        clist2 = struct2.cart_coords
        alist2 = np.array(struct2.atomic_numbers)
        center2 = clist2[alist2 == 15].mean(axis=0)

        if self.verbose:
            print("twist angle:", theta * 180 / np.pi)
            print("reshape b to:", re)
            print("nu:", v)
            print(f"L1a: {self.L1a}")
            print(f"L1b: {self.L1b}")
            print("center1: ", center)
            print("center2: ", center2)

        s1.rotate_sites(al.tolist(), 0 * np.pi / 180, [0, 0, 1], center, False)
        # rotate by positive degrees
        s2.rotate_sites(al.tolist(), theta, [0, 0, 1], center2, False)

        # write moire lattice vector
        with open("vec.vasp", "w") as f:
            f.writelines("moire\n")
            f.writelines("1.0\n")
            f.writelines(str(mvec[0])[1:-1] + "\n")
            f.writelines(str(mvec[1])[1:-1] + "\n")
            f.writelines(str(mvec[2])[1:-1] + "\n")
            f.writelines("H\n")
            f.writelines("1\n")
            f.writelines("C\n")
            f.writelines("0 0 0 \n")

        moire = pc.Structure.from_file("vec.vasp")
        moire.remove_species("H")

        err = 0.0001

        clist = s1.cart_coords
        alist = np.array(s1.atomic_numbers)
        cart_shifted = clist - center
        inv_mvec = np.linalg.inv(mvec)
        frac_coords = np.dot(cart_shifted, inv_mvec)
        ia = 0
        for i in range(len(clist)):
            f = frac_coords[i]
            if (-err < f[0] < 1.0 - err) and (-err < f[1] < 1.0 - err):
                moire.append(alist[i], cart_shifted[i], coords_are_cartesian=True)
                ia += 1

        clist2 = s2.cart_coords
        alist2 = np.array(s2.atomic_numbers)
        cart_shifted2 = clist2 - center2
        frac_coords2 = np.dot(cart_shifted2, inv_mvec)

        ja = 0
        for i in range(len(clist2)):
            f = frac_coords2[i]
            if (-err < f[0] < 1.0 - err) and (-err < f[1] < 1.0 - err):
                moire.append(
                    alist2[i],
                    cart_shifted2[i] + [0, 0, 5.6178],
                    coords_are_cartesian=True,
                )
                ja += 1

        if self.verbose:
            print("number of atoms in layer1:", ia)
            print("number of atoms in layer2:", ja)
            print(f"Time taken: {time.time() - start} seconds")

        os.remove("vec.vasp")
        os.remove("temp.cif")

        return moire

    def get_commensurate_angles(self) -> None:
        rect_com = RectangularCommensurateAngles(
            Lmax=self.Lmax,
            derr=self.derr,
            rect_params=self.bond_length,
            extra_angles=self.extra_angles,
        ).rect_com

        self.rect_com = rect_com

        return

    def _check_m_n(self, m: int | None, n: int | None):
        if (m is None and n is None) or (m is not None and n is not None):
            return m, n

        raise ValueError("m and n either must be integers or both None")

    def _get_dir_name(self, m: int | None = None, n: int | None = None):
        m, n = self._check_m_n(m=m, n=n)

        a, b = self.a, self.b
        if isinstance(a, float):
            a = round(a, 4)
        if isinstance(b, float):
            b = round(b, 4)

        if m is None and n is None:
            return f"rectangular_{a}_{b}"
        else:
            return f"rectangular_{a}_{b}_(m,n)=({m},{n})"

    def find_structures_by_commensurates(
        self, m: int | None = None, n: int | None = None
    ):
        self.get_commensurate_angles()

        # collect file parameters
        dir_name = self._get_dir_name(m=m, n=n)
        dir_path = f"/lustre/isaac24/scratch/ckovacs2/datas/{dir_name}"
        os.makedirs(dir_path, exist_ok=True)

        fixed = "fixed" if self.fix_box_size else "unfixed"
        file_name = f"moire_{fixed}.pkl"
        total_path = os.path.join(dir_path, file_name)

        # read in file if it exists
        if os.path.exists(total_path):
            print(f"{file_name} exists. Loading now...")
            with open(total_path, "rb") as file:
                moires = pickle.load(file)

        else:
            print(f"{file_name} doesn't exist. Creating and saving now...")
            max_m, max_n = self.rect_com.loc[
                self.rect_com["Angle"].idxmin(), ["m", "n"]
            ]  # type: ignore

            # check if m and n isnt given
            if m is not None and n is not None:
                max_m, max_n = m, n

            moires = dict()
            for i, row in tqdm(
                self.rect_com.iterrows(),
                total=len(self.rect_com),
                desc="Creating Moire",
            ):
                m_curr, n_curr, nu, angle, L1, L2, angle_between = row

                if self.fix_box_size:
                    print(f"Using (m,n,theta)=({max_m},{max_n},{angle})")
                    moire = self.__create_twisted_structure(
                        ms=max_m, ns=max_n, angle=angle
                    ).cart_coords[:, :-1]
                else:
                    print(f"Using (m,n,theta)=({m_curr},{n_curr},{angle})")
                    if angle != 0:
                        moire = self.__create_twisted_structure(
                            ms=m_curr, ns=n_curr
                        ).cart_coords[:, :-1]
                    else:
                        moire = np.array(
                            [[0, 0], [self.a, 0], [0, self.b], [self.a, self.b]]
                        )
                print(f"Size of Moire: {moire.shape}")
                moires[float(f"{angle:.6f}")] = moire

            with open(total_path, "wb") as file:
                pickle.dump(moires, file)

        return moires

    def find_by_pair(self, m: int, n: int, angle: float | None = None):
        return self.__create_twisted_structure(ms=m, ns=n, angle=angle)

    def compute_persistence(self, m: int | None = None, n: int | None = None):
        self.moires = self.find_structures_by_commensurates(m=m, n=n)

        dir_name = self._get_dir_name(m=m, n=n)
        dir_path = f"/lustre/isaac24/scratch/ckovacs2/datas/{dir_name}"
        os.makedirs(dir_path, exist_ok=True)

        fixed = "fixed" if self.fix_box_size else "unfixed"
        file_name = f"persistences_{fixed}.pkl"
        total_path = os.path.join(dir_path, file_name)

        max_thresh = 4 * math.sqrt(
            self.a**2 + self.b**2
        )  # larger upperbound just in case

        if os.path.exists(total_path):
            print(f"{file_name} exists. Loading now...")
            with open(total_path, "rb") as file:
                persistences = pickle.load(file)
        else:
            print(f"{file_name} doesn't exist. Creating and saving now...")
            persistences = dict()
            print(f"Computing with the threshold: {max_thresh:.4f}")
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
        self,
        delta_separate: bool = False,
        norm: int = 2,
        power: int = 2,
        m: int | None = None,
        n: int | None = None,
        tolerance: float = 1e-3,
    ):
        self.persistences = self.compute_persistence(m=m, n=n)

        dir_name = self._get_dir_name(m=m, n=n)
        dir_path = f"/lustre/isaac24/scratch/ckovacs2/datas/{dir_name}"
        os.makedirs(dir_path, exist_ok=True)

        # define filename and path to save/load the distances
        if delta_separate:
            file_name = f"distances_tol={tolerance:.0e}.pkl"
        else:
            file_name = "distances_nonseparated.pkl"
        total_path = os.path.join(dir_path, file_name)

        distances = dict()

        if os.path.exists(total_path):
            print(f"{file_name} exists. Loading now...")
            with open(total_path, "rb") as file:
                distances = pickle.load(file)
        else:
            print(f"{file_name} doesn't exist. Creating and saving now...")

            reference_diagram = self.persistences[0]
            if delta_separate:
                ds = DeltaSeparation(method=self.sep_method)  # type: ignore
                reference_diagram = ds.collect(D=reference_diagram, delta=tolerance)

            for angle, diagram in tqdm(
                self.persistences.items(),
                total=len(self.persistences),
                desc="Creating distances",
            ):
                if np.abs(angle - 0) <= 1e-10:
                    continue

                if delta_separate:
                    ds = DeltaSeparation(method=self.sep_method)  # type: ignore
                    diagram = ds.collect(diagram, delta=tolerance)

                distances[angle] = wasserstein_distance(
                    reference_diagram, diagram, order=power, internal_p=norm
                )

            with open(total_path, "wb") as file:
                pickle.dump(distances, file)

        return distances
