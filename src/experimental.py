import os
import re
import json
from pathlib import Path
from typing import Literal
import numpy as np
from tqdm import tqdm
from gudhi.wasserstein import wasserstein_distance
from gph import ripser_parallel

from utils import ripser_to_gd
from delta_separation import DeltaSeparation


class DFTDataCollection:
    def __init__(self, data_dir: str) -> None:
        self.reference_energy = {
            2.875895: -14757.13,
            3.149657: -12304.78,
            3.481006: -9874.77,
            3.890238: -7907.14,
            4.408455: -6283.57,
            5.085848: -4721.90,
        }
        self.max_energy_fluctuation = 10

        self.data_dir = Path(data_dir)
        self._directories = self._define_data_directories()

    def _define_data_directories(self) -> list[tuple[int, Path]]:
        """Return sorted list of (int_id, path) tuples for subdirectories."""
        data_path = "/lustre/isaac24/proj/UTK0235/dataset/TMD/IVDW_4/more_twisted/IVDW4_all_twisted"
        directories = sorted(
            [
                (
                    int(dirs),
                    Path(
                        os.path.join(data_path, dirs, f"{dirs}_deepmd_data", "set.000")
                    ),
                )
                for dirs in os.listdir(data_path)
                if dirs.isdigit()
            ],
            key=lambda x: int(x[1].parents[1].name),
        )
        return directories

    def _compute_time_and_space_taken(self, path: Path) -> tuple[float, int, int]:
        """Extract CPU time, cores, and memory from OUTCAR."""
        outcar_path = path / "OUTCAR"
        cpu_sums, cores, memory = 0.0, None, None

        with open(outcar_path, "r") as f:
            for line in f:
                if "Total CPU time used (sec)" in line:
                    match = re.search(r"([0-9]+\.[0-9]+)", line)
                    if match:
                        cpu_sums += float(match.group(1))

                elif "distrk" in line:
                    match = re.search(r"(\d+)\s+cores", line)
                    if match:
                        cores = int(match.group(1))

                elif "Maximum memory used (kb)" in line:
                    match = re.search(r"(\d+)", line)
                    if match:
                        memory = int(match.group(1))
                elif "Maximum memory used (mb)" in line:
                    match = re.search(r"(\d+)", line)
                    if match:
                        memory = int(match.group(1)) * 1024

        return cpu_sums, cores, memory

    def _collect_cif_data(self) -> tuple[dict[float, np.ndarray], dict[int, float]]:
        """Parse CIF files into structured arrays and totals."""
        cif_path = self.data_dir / "cif_data"
        cif_files = sorted(
            [f for f in cif_path.glob("*.cif")],
            key=lambda x: float(x.stem),
        )

        cif_data, cif_totals = {}, {}
        for cif in cif_files:
            with open(cif, "r") as file:
                lines = file.readlines()

            # Extract formula line
            key = ""
            for line in lines:
                if line.startswith("_chemical_formula_sum"):
                    first, second = line.split()[-2:]
                    total = int(first[3:]) + int(second[2:-1])
                    key = float(cif.stem) or 0
                    cif_totals[total] = key
                    break

            coords = [
                list(map(float, line.split()[4:-1]))
                for line in lines[26:]
                if line.strip()
            ]
            cif_data[key] = np.array(coords).reshape(-1, 3)[:, :2]

        return cif_data, cif_totals

    def _collect_time_and_space_data(self) -> tuple[dict[int, float], dict[int, float]]:
        """Collect timing and memory usage from OUTCAR files."""
        time_taken, space_used = {}, {}
        for dir_num, dir_path in tqdm(self._directories):
            cpu_sums, cores, memory = self._compute_time_and_space_taken(
                dir_path.parent.parent
            )
            time_taken[dir_num] = cpu_sums
            if cores and memory:
                space_used[dir_num] = cores * memory
        return time_taken, space_used

    def _collect_energy_coord_data(
        self, space_and_time: bool = False
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, float],
        dict[int, float],
    ]:
        """Load energy and coordinate data, filtering out unstable entries."""
        energy_data, coord_data, keep_dirs = {}, {}, []

        for di, path in self._directories:
            if not path.exists():
                continue
            energy = np.load(path / "energy.npy")
            coord = np.load(path / "coord.npy")
            theta = self.cif_totals[coord.shape[1] // 3]
            energy_mean = np.mean(energy)
            energy_fluctuation = np.max(energy) - np.min(energy)
            if (
                energy_fluctuation > self.max_energy_fluctuation
                or abs(energy_mean - self.reference_energy[theta])
                > self.max_energy_fluctuation
            ):
                continue
            keep_dirs.append(di)
            energy_data[di] = energy
            coord_data[di] = coord

        # Restructure into consistent dicts
        coords, energies, coords3d, times, space_used = {}, {}, {}, {}, {}
        unique_sizes = sorted(
            {v.reshape(len(v), -1, 3).shape[1] for v in coord_data.values()}
        )
        for idx in unique_sizes:
            sub_coords, sub_energies, sub_dirs = [], [], []
            for di, coord in coord_data.items():
                reshaped = coord.reshape(len(coord), -1, 3)
                if reshaped.shape[1] != idx:
                    continue
                sub_coords.append(reshaped)
                sub_energies.append(energy_data[di].reshape(-1, 1))
                sub_dirs.append(di)

            all_coords = np.vstack(sub_coords)
            all_energies = np.vstack(sub_energies)

            coords[idx] = all_coords[:, :, :2]
            coords3d[idx] = all_coords
            energies[idx] = all_energies

            if idx == 1626:  # remove obvious outlier
                bad_idx = np.argmax(all_energies)
                coords[idx] = np.delete(coords[idx], bad_idx, axis=0)
                energies[idx] = np.delete(energies[idx], bad_idx, axis=0)

            if space_and_time:
                times[idx] = [self.time_taken_data.get(sd, 0) for sd in sub_dirs]
                space_used[idx] = [
                    self.space_used_data.get(sd, 0) / (1024**2) for sd in sub_dirs
                ]

        return coords, energies, coords3d, times, space_used

    def _add_extra_data(self, extra_data_dir: str) -> None:
        """Load additional data from a supplementary directory."""
        extra_data_path = self.data_dir / extra_data_dir

        def is_number(s: str) -> bool:
            try:
                float(s)
                return True
            except ValueError:
                return False

        extra_paths = [
            extra_data_path / folder / "deepmd_data" / "set.000"
            for folder in os.listdir(extra_data_path)
            if is_number(folder)
        ]

        for path in extra_paths:
            ex_coord = np.load(path / "coord.npy")
            ex_coord = ex_coord.reshape(-1, ex_coord.shape[1] // 3, 3)[:, :, :2]
            ex_eng = np.load(path / "energy.npy").reshape(-1, 1)

            angle = float(path.parts[-3])
            idx = ex_coord.shape[1]

            self.coords[idx] = ex_coord
            self.energies[idx] = ex_eng
            self.cif_totals[idx] = angle

        # Sort consistently
        self.coords = dict(sorted(self.coords.items()))
        self.energies = dict(sorted(self.energies.items()))
        self.inv_cif_totals = {v: k for k, v in self.cif_totals.items()}

    def collect_data(
        self, extra_data_dir: str = "extra_twisted_data", space_and_time: bool = False
    ) -> None:
        """Main entry point for gathering all data."""
        self.cif_data, self.cif_totals = self._collect_cif_data()
        self.time_taken_data, self.space_used_data = (
            self._collect_time_and_space_data() if space_and_time else ({}, {})
        )
        self.coords, self.energies, self.coords3d, self.times, self.space_used = (
            self._collect_energy_coord_data(space_and_time)
        )
        self._add_extra_data(extra_data_dir=extra_data_dir)


class EnergyStructToHexDist(DFTDataCollection):
    def __init__(
        self,
        data_dir: Path,
        delta: float | list[float] = None,
        min_max: Literal["minimum", "maximum"] = "minimum",
        extra_data_dir: str = "extra_twisted_data",
        space_and_time: bool = False,
        sep_method: Literal["naive", "graph"] = "naive",
    ):
        # initialize parent class
        super().__init__(data_dir)
        self.data_dir = Path(data_dir) if isinstance(data_dir, str) else data_dir
        self.delta_separation = DeltaSeparation(method=sep_method)

        # collect all required data (fills self.coords, self.energies, self.cif_totals, etc.)
        self.collect_data(extra_data_dir=extra_data_dir, space_and_time=space_and_time)

        # class-specific settings
        self.delta = delta if isinstance(delta, list) else [delta]
        self.min_max = min_max

    def _get_reference_structure(self):
        reference_struct = []
        for i in range(6):
            angle = 2 * np.pi * i / 6 + np.pi / 2
            x = np.cos(angle)
            y = np.sin(angle)
            reference_struct.append((x, y))
        reference_struct = np.array(reference_struct).reshape(-1, 2)
        return reference_struct

    def _calculate_persistence(self, struct: np.ndarray, delta: float | None = None):
        pers = ripser_to_gd(
            ripser_parallel(struct, maxdim=1, n_threads=-1)["dgms"], dim=1
        ).reshape(-1, 2)

        if delta is not None:
            pers = self.delta_separation.collect(pers, delta=delta)
        return pers

    def _calculate_persistence_distance(
        self, delta: float = None
    ) -> dict[int, dict[str, str | float]]:
        data_dir_path = self.data_dir / f"{self.min_max}_distances"
        data_dir_path.mkdir(exist_ok=True)

        key = "0" if delta is None else f"{delta:.1e}"
        file_name = f"{self.min_max}_dist-delta={key}.json"

        total_path = data_dir_path / file_name
        if total_path.exists():
            with open(total_path, "r") as f:
                return json.load(f)

        reference_struct = self._get_reference_structure()
        reference_pers = self._calculate_persistence(
            struct=reference_struct, delta=delta
        )

        distances = dict()
        for idx, coord in self.coords.items():
            angle = self.cif_totals[idx]
            energy = self.energies[idx]
            if self.min_max == "minimum":
                energy_idx = np.argmin(energy)
            else:
                energy_idx = np.argmax(energy)
            energy_coord = coord[energy_idx, :]
            coord_pers = self._calculate_persistence(struct=energy_coord, delta=delta)

            dist = wasserstein_distance(
                reference_pers, coord_pers, internal_p=2, order=2
            )
            distances[idx] = {"angle": str(angle), "dist": dist}

        with open(total_path, "w") as f:
            json.dump(distances, f, indent=2)
        return distances

    def _calculate_varying_deltas(self) -> dict[str, dict[int, dict[str, str | float]]]:
        distances = dict()
        for delta in tqdm(self.delta, desc=f"Calculating {self.min_max} distances..."):
            data = self._calculate_persistence_distance(delta=delta)
            distances[str(delta)] = data
        return distances

    def calculate_distances(self):
        return self._calculate_varying_deltas()
