from matplotlib import colormaps
from matplotlib.ticker import MaxNLocator
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any
from scipy.stats import gaussian_kde
from scipy.spatial.distance import squareform, pdist
import seaborn as sns
from matplotlib import colormaps
import matplotlib.patches as mpatches
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
import matplotlib.font_manager as fm

import os
from typing import Callable

from moire_functions import HoneycombPipeline
from delta_separation import DeltaSeparation
from models import ConfigModel, DistancesModel

# Path to your downloaded fonts folder
font_dir = "./fonts"

# 1. Register every .ttf file in that folder with Matplotlib
for font_file in os.listdir(font_dir):
    if font_file.endswith(".ttf"):
        fm.fontManager.addfont(os.path.join(font_dir, font_file))

plt.style.use("./styles/sans.mplstyle")

fs_x, fs_y = 3.4039, 2.10373


def format_delta(v):
    if v == "SSF":
        return r"$\Delta S(\theta)$"
    elif v == "Hausdorff":
        return r"$H(\theta)$"
    elif v == "0":
        return r"$F_{\delta=0}(\theta)$"
    elif isinstance(v, (int, float, np.integer, np.floating)) and float(v) == 0.0:
        return r"$F_{\delta=0}(\theta)$"
    
    if isinstance(v, (int, np.integer)):
        exp = int(v)
    elif isinstance(v, (float, np.floating)):
        exp = int(f"{float(v):.0e}".split("e")[-1])
    else:
        s = str(v)
        if "e" in s.lower():
            exp = int(s.lower().split("e")[-1])
        else:
            exp = int(float(s))
            
    exp_string = rf"10^{{{exp}}}"
    return rf"$F_{{\delta={exp_string}}}(\theta)$"


def make_dir(fig_dir: Path, name: str) -> Path:
    plot_dir = fig_dir / name
    plot_dir.mkdir(parents=True, exist_ok=True)
    return plot_dir


def _norm_tol(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        if v == "SSF" or v == "Hausdorff":
            return v
        if v == "0":
            return "0"
        try:
            return f"{float(v):.0e}"
        except ValueError:
            return v
    try:
        return "0" if float(v) == 0.0 else f"{float(v):.0e}"
    except (TypeError, ValueError):
        return str(v)


def addifier(
    config: ConfigModel,
    data_tolerances: list[Any] | None = None,
    tolerances: list[Any] | None = None,
) -> str:
    add_noise = config.noise_level > 0 and config.apply_noise_to > 0
    method = "_graph" if config.sep_method == "graph" else ""
    noise = f"_noise={config.noise_level:.1e}" if add_noise else ""
    applynoise = f"_applyto={config.apply_noise_to:.2f}" if add_noise else ""
    trial_str = f"_trial={config.trial}" if config.trial > 0 and add_noise else ""
    subset = ""
    if data_tolerances is not None and tolerances is not None:
        special_keys = {"FFT", "SSF", "Hausdorff"}
        data_vals = [
            _norm_tol(v)
            for v in data_tolerances
            if v is not None and v not in special_keys
        ]
        tol_vals = [
            _norm_tol(v) for v in tolerances if v is not None and v not in special_keys
        ]
        if data_vals and tol_vals:
            if not set(data_vals) <= set(tol_vals):
                raise ValueError(
                    "data_tolerances contains values not present in tolerances."
                )
            if len(set(data_vals)) > len(set(tol_vals)):
                raise ValueError(
                    "data_tolerances contains more unique values than tolerances."
                )
            if len(set(data_vals)) < len(set(tol_vals)):

                def _fmt_tol(v: Any) -> str:
                    return v if isinstance(v, str) else f"{v:g}"

                subset_vals = ",".join(_fmt_tol(v) for v in data_vals)
                subset = f"_subset=({subset_vals})"
            else:
                subset = "_full"

    return f"{method}{noise}{applynoise}{trial_str}{subset}"


def hex_basis(L, alpha=0.0):
    a1 = L * np.array([np.cos(alpha), np.sin(alpha)])
    a2 = L * np.array([np.cos(alpha + np.pi / 3), np.sin(alpha + np.pi / 3)])
    return a1, a2


class PersistencePlotter:
    def __init__(
        self, persistence: np.ndarray, max_intervals=1000000, delta: float = 1e-2
    ):
        self.max_intervals = max_intervals
        self.persistence_array = persistence
        self.persistence, self.min_birth, self.max_death = self._sanitize_persistence(
            persistence
        )

    def _sanitize_persistence(self, persistence: np.ndarray):
        try:
            persistence, _ = self._format_handler(persistence)
            persistence = self._limit_to_max_intervals(
                persistence, key=lambda life_time: life_time[1][1] - life_time[1][0]
            )
            min_birth, max_death = self._min_birth_max_death(persistence, 0)
        except IndexError:
            min_birth, max_death = 0.0, 1.0

        return persistence, min_birth, max_death

    def _min_birth_max_death(self, persistence, band=0.0):
        # Look for minimum birth date and maximum death date for plot optimisation
        max_death = 0
        min_birth = persistence[0][1][0]
        for interval in reversed(persistence):
            if float(interval[1][1]) != float("inf"):
                if float(interval[1][1]) > max_death:
                    max_death = float(interval[1][1])
            if float(interval[1][0]) > max_death:
                max_death = float(interval[1][0])
            if float(interval[1][0]) < min_birth:
                min_birth = float(interval[1][0])
        if band > 0.0:
            max_death += band
        # can happen if only points at inf death
        if min_birth == max_death:
            max_death = max_death + 1.0
        return (min_birth, max_death)

    def _limit_to_max_intervals(
        self, persistence: np.ndarray, key: Callable | None = None
    ) -> np.ndarray:
        if self.max_intervals <= 0 or len(persistence) <= self.max_intervals:
            return persistence

        import warnings

        warnings.warn(
            "There are %s intervals given as input, whereas max_intervals is set to %s."
            % (len(persistence), self.max_intervals)
        )
        # Sort by life time, then takes only the max_intervals elements
        return np.array(
            sorted(persistence.tolist(), key=key, reverse=True)[: self.max_intervals]
        )

    def _format_handler(self, a: np.ndarray) -> tuple[np.ndarray, int]:
        a_obj = np.asarray(a, dtype=object)

        def _is_scalar_number(x: Any) -> bool:
            return isinstance(x, (np.floating, float, np.integer, int))

        def _is_birth_death_pair(x: Any) -> bool:
            try:
                return (
                    len(x) == 2 and _is_scalar_number(x[0]) and _is_scalar_number(x[1])
                )
            except (TypeError, IndexError):
                return False

        # Case 1: shape (N, 2) birth/death intervals with implicit dimension 0.
        if len(a_obj) > 0 and _is_birth_death_pair(a_obj[0]):
            formatted = np.empty((len(a_obj), 2), dtype=object)
            formatted[:, 0] = 0
            formatted[:, 1] = [tuple(interval) for interval in a_obj]
            return formatted, 1

        # Case 2: already in Gudhi-like (dim, (birth, death)) rows.
        if len(a_obj) > 0:
            first = a_obj[0]
            try:
                if (
                    len(first) == 2
                    and _is_scalar_number(first[0])
                    and _is_birth_death_pair(first[1])
                ):
                    return np.asarray([tuple(row) for row in a_obj], dtype=object), 0
            except (TypeError, IndexError):
                pass

        # Case 3: list per dimension, where each element is an array/list of (birth, death).
        pers = []
        for fake_dim, elt in enumerate(a_obj):
            try:
                if len(elt) == 0:
                    continue
                if not _is_birth_death_pair(elt[0]):
                    raise TypeError("Should be a list of (birth, death) intervals.")
                pers.extend((fake_dim, tuple(interval)) for interval in elt)
            except (TypeError, IndexError):
                return a_obj, 0
        return np.asarray(pers, dtype=object), 2

    def _kde(
        self,
        axes: Axes,
        bounds,
        dimension: int | None = None,
        cmap_for_density: str = "hot_r",
    ):
        x_min, x_max, y_min, y_max = bounds
        persistence_dim = np.array(
            [
                (dim_interval[1][0], dim_interval[1][1])
                for dim_interval in self.persistence
                if (dim_interval[0] == dimension) or (dimension is None)
            ]
        )
        if persistence_dim.size == 0:
            return axes
        persistence_dim = persistence_dim[np.isfinite(persistence_dim[:, 1])]
        persistence_dim = np.array(
            self._limit_to_max_intervals(
                persistence_dim, key=lambda life_time: life_time[1] - life_time[0]
            )
        )
        if persistence_dim.shape[0] < 2:
            return axes
        birth = persistence_dim[:, 0]
        death = persistence_dim[:, 1]

        try:
            k = gaussian_kde([birth, death], bw_method=None)
        except (ValueError, np.linalg.LinAlgError):
            # Skip density overlay when sample count/covariance is not suitable for KDE.
            return axes
        xi, yi = np.mgrid[
            x_min : x_max : 300 * 1j,
            y_min : y_max : 300 * 1j,
        ]
        zi = k(np.vstack([xi.ravel(), yi.ravel()]))
        axes.pcolormesh(
            xi,
            yi,
            zi.reshape(xi.shape),
            cmap=cmap_for_density,
            shading="auto",
            zorder=0,
        )
        return axes

    def delta_separation_mechanism(
        self,
        axes: Axes,
        tol: float,
        inf_delta=0.1,
        color: str = "tab:orange",
        title: bool = True,
        marker_edge_color="#F0F0F0FF",
        marker_edge_width: float = 0.1,
        marker_size: float = 10,
        zoom_region: list[float] | None = None,
        inset_loc: str = "upper right",
        mark_inset_loc: list[int] = [2, 4],
        xlim: list[float | None] | None = None,
        ylim: list[float | None] | None = None,
    ) -> Axes:
        ds = DeltaSeparation()
        S = ds.collect(self.persistence_array, tol)

        delta = (self.max_death - self.min_birth) * inf_delta
        infinity = self.max_death + delta
        axis_end = self.max_death + delta / 2
        axis_start = self.min_birth - delta

        lims = [[axis_start, axis_end], [axis_start, axis_end]]

        dist = squareform(pdist(self.persistence_array))
        edges = np.argwhere((dist <= tol) & (dist > 0))
        segments = np.stack(
            [self.persistence_array[edges[:, 0]], self.persistence_array[edges[:, 1]]],
            axis=1,
        )

        # Plot adjacency network
        lc = LineCollection(
            segments,
            colors="lightgray",
            linewidths=0.5,
            alpha=0.4,
            zorder=1,  # type: ignore
        )
        axes.add_collection(lc)

        axes.scatter(
            self.persistence_array[:, 0],
            self.persistence_array[:, 1],
            s=marker_size,
            color="gray",
            alpha=0.6,
            label="Rejected",
            zorder=2,
        )
        axes.scatter(
            S[:, 0],
            S[:, 1],
            s=marker_size,
            color=color,
            edgecolor=marker_edge_color,
            lw=marker_edge_width,
            label="Accepted",
            zorder=3,
        )
        axes.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor="black",
            fancybox=True,
        )

        if xlim is None:
            xlim = [axis_start, axis_end]
        if ylim is None:
            ylim = [axis_start, infinity + delta / 2]

        axes.set_xlim(*xlim)
        axes.set_ylim(*ylim)
        axes.plot(lims[0], lims[1], "-", color="black", lw=1)
        axes.add_patch(
            mpatches.Polygon(
                [
                    [axis_start, axis_start],
                    [axis_end, axis_start],
                    [axis_end, axis_end],
                ],
                fill=True,
                color="lightgrey",
            )
        )

        if zoom_region is None:
            x_std, y_std = (
                self.persistence_array[:, 0].std(),
                self.persistence_array[:, 1].std(),
            )
            stds = min(x_std, y_std)
            zoom_region = [1 - stds, 1 + stds, 1 - stds, 1 + stds]

        inset_ax = inset_axes(axes, width="40%", height="40%", loc=inset_loc)
        lc_zoom = LineCollection(
            segments,
            colors="lightgray",
            linewidths=0.5,
            alpha=0.4,
            zorder=1,  # type: ignore
        )
        inset_ax.add_collection(lc_zoom)
        inset_ax.scatter(
            self.persistence_array[:, 0],
            self.persistence_array[:, 1],
            s=marker_size,
            color="gray",
            alpha=0.6,
            zorder=2,
        )
        inset_ax.scatter(
            S[:, 0],
            S[:, 1],
            s=marker_size,
            color=color,
            edgecolor=marker_edge_color,
            lw=marker_edge_width,
            label="Kept",
            zorder=3,
        )
        triangle = mpatches.Polygon(
            [[axis_start, axis_start], [axis_end, axis_start], [axis_end, axis_end]],
            fill=True,
            color="lightgrey",
        )
        inset_ax.add_patch(triangle)
        inset_ax.plot(lims[0], lims[1], "-", color="black", lw=1, alpha=0.7, zorder=1)
        inset_ax.set_xlim(zoom_region[0], zoom_region[1])
        inset_ax.set_ylim(zoom_region[2], zoom_region[3])
        inset_ax.set_xticks([])
        inset_ax.set_yticks([])
        inset_ax.set_aspect("equal")

        mark_inset(
            axes,
            inset_ax,
            loc1=mark_inset_loc[0],
            loc2=mark_inset_loc[1],
            fc="none",
            ec="gray",
            lw=1,
        )

        formatted_tol = format_delta(tol)
        axes.set_title(
            (
                r"$\delta$"
                + f"-Separation Mechanism ({formatted_tol})\nMultiplicity: {len(S)}"
                if title
                else ""
            )
        )
        return axes

    def plot_persistence(
        self,
        axes: Axes,
        alpha=0.6,
        inf_delta=0.1,
        colormap: Colormap | list[str] | list[tuple[float, float, float]] | None = None,
        marker_size: float = 1,
        add_density: bool = False,
        add_points: bool = True,
        cmap_for_density: str = "hot_r",
        marker_edge_width: float | None = 0.1,
        marker_edge_color: str | None = None,
        title: bool = False,
        xlim: list[float | None] | None = None,
        ylim: list[float | None] | None = None,
    ) -> Axes:
        assert add_density or add_points, (
            "At least one of add_density or add_points must be True."
        )

        delta = (self.max_death - self.min_birth) * inf_delta
        infinity = self.max_death + delta
        axis_end = self.max_death + delta / 2
        axis_start = self.min_birth - delta

        if colormap is None:
            colormap = plt.cm.get_cmap("Set1")

        # add density
        axes.plot([axis_start, axis_end], [axis_start, axis_end], color="k")

        x = [birth for (_, (birth, _)) in self.persistence]
        y = [
            death if death != float("inf") else infinity
            for (_, (_, death)) in self.persistence
        ]

        if add_points:
            if isinstance(colormap, list):
                c = [colormap[dim] for (dim, _) in self.persistence]
            else:
                c = [colormap(dim) for (dim, _) in self.persistence]

            axes.scatter(
                x,
                y,
                alpha=alpha,
                facecolor=c,
                s=marker_size,
                edgecolor=(marker_edge_color if marker_edge_color is not None else c),
                lw=(
                    min(marker_size / 10, 0.01)
                    if marker_edge_width is None
                    else marker_edge_width
                ),
                zorder=2,
            )

        if float("inf") in (death for (dim, (birth, death)) in self.persistence):
            # infinity line and text
            axes.plot(
                [axis_start, axis_end],
                [infinity, infinity],
                color="k",
                alpha=alpha,
                zorder=1,
            )
            yt = axes.get_yticks()
            yt = yt[
                np.where(yt < axis_end)
            ]  # to avoid plotting ticklabel higher than infinity
            yt = np.append(yt, infinity)
            ytl = ["%.3f" % e for e in yt]  # to avoid float precision error
            ytl[-1] = r"$+\infty$"
            axes.set_yticks(yt)
            axes.set_yticklabels(ytl)

        axes.set_xlabel("Birth")
        axes.set_ylabel("Death")
        axes.set_title(
            "" if not title else f"Persistence Diagram: Multiplicity {len(x)}"
        )

        # Ends plot on infinity value and starts a little bit before min_birth
        if add_density:
            bounds = [axis_start, axis_end, axis_start, infinity + delta / 2]
            axes = self._kde(
                axes=axes,
                bounds=bounds,
                cmap_for_density=cmap_for_density,
            )
        if xlim is None:
            xlim = [axis_start, axis_end]
        if ylim is None:
            ylim = [axis_start, infinity + delta / 2]

        axes.set_xlim(*xlim)
        axes.set_ylim(*ylim)

        axes.add_patch(
            mpatches.Polygon(
                [
                    [axis_start, axis_start],
                    [axis_end, axis_start],
                    [axis_end, axis_end],
                ],
                fill=True,
                color="lightgrey",
            )
        )

        return axes


def plot_permutation_distances(
    data: list[DistancesModel],
    config: ConfigModel,
    Gamma: list[float],
    fig_dir: Path,
    fixed: HoneycombPipeline,
    unfixed: HoneycombPipeline,
    tolerances: list[float],
    display_plot: bool = False,
    offset_for_vec: tuple[float, float] = (5, 0),
    save: bool = True,
) -> None:
    def should_save_subfigures() -> bool:
        if config.noise_level != 0:
            return False

        delta_levels = {_norm_tol(dat.tol) for dat in data if dat.tol is not None}
        return delta_levels == {"0", "1e-05"}

    def supercell_vector(L, phi=np.pi / 6):
        return L * np.array([np.cos(phi), np.sin(phi)])

    def draw_L_vector(ax, origin, Lvec, label, color):
        ax.arrow(
            origin[0],
            origin[1],
            Lvec[0],
            Lvec[1],
            head_width=0.05 * np.linalg.norm(Lvec),
            length_includes_head=True,
            color=color,
            lw=1,
        )

        ax.text(
            origin[0] + Lvec[0] + offset_for_vec[0],
            origin[1] + Lvec[1] + offset_for_vec[1],
            label,
            ha="center",
            va="center",
        )

    def build_subplot_figure(
        draw_fn: Callable[[Axes], list[Axes]],
        file_path: Path,
        transparent_main_axis: bool = False,
    ) -> None:
        subfig, subax = plt.subplots(figsize=(fs_x, fs_y), constrained_layout=True)
        opaque_axes = draw_fn(subax)

        print(f"Saving subplot to {file_path}")
        if not transparent_main_axis:
            subfig.savefig(file_path)
        else:
            subfig.patch.set_alpha(0.0)
            for axis in subfig.axes:
                axis.patch.set_alpha(0.0)
            for axis in opaque_axes:
                axis.patch.set_facecolor("white")
                axis.patch.set_alpha(1.0)
                axis.patch.set_visible(True)
            subfig.savefig(file_path, transparent=False)

        plt.close(subfig)

    Gamma_array: np.ndarray = np.asarray(Gamma)
    normal_x, normal_y = list(data[0].fixed.keys()), list(data[0].fixed.values())
    normal_x_unfixed = list(data[0].unfixed.keys())
    normal_y_unfixed = list(data[0].unfixed.values())

    cmap = colormaps["jet"]
    colors = cmap(np.linspace(0.1, 0.9, max(1, len(tolerances[1:]))))

    fixed_series: list[tuple[list[float], list[float], str, Any]] = []
    fixed_maxes, fixed_mins = [], []
    sep_x_fixed = None
    for dat in data[1:]:
        if dat.tol not in tolerances:
            continue

        ind = tolerances.index(dat.tol) - 1
        if ind < 0 or ind >= len(colors):
            continue

        sep_x, sep_y = list(dat.fixed.keys()), list(dat.fixed.values())
        if sep_x_fixed is None:
            sep_x_fixed = sep_x
        fixed_series.append((sep_x, sep_y, f"{dat.tol:.0e}", colors[ind]))
        fixed_maxes.append(max(sep_y))
        fixed_mins.append(min(sep_y))

    unfixed_series: list[tuple[list[float], list[float], str, Any]] = []
    unfixed_maxes, unfixed_mins = [], []
    sep_x_unfixed = None
    for dat in data[1:]:
        sep_x, sep_y = list(dat.unfixed.keys()), list(dat.unfixed.values())
        if sep_x_unfixed is None:
            sep_x_unfixed = sep_x
        color = (
            colors[tolerances.index(dat.tol) - 1]
            if dat.tol in tolerances and tolerances.index(dat.tol) - 1 < len(colors)
            else colors[0]
        )
        unfixed_series.append((sep_x, sep_y, f"{dat.tol:.0e}", color))
        unfixed_maxes.append(max(sep_y))
        unfixed_mins.append(min(sep_y))

    if not fixed_maxes:
        fixed_maxes = [max(normal_y)]
        fixed_mins = [min(normal_y)]
    if not unfixed_maxes:
        unfixed_maxes = [max(normal_y_unfixed)]
        unfixed_mins = [min(normal_y_unfixed)]

    fixed_xlim = sep_x_fixed if sep_x_fixed is not None else normal_x
    unfixed_xlim = sep_x_unfixed if sep_x_unfixed is not None else normal_x_unfixed
    boxsize_xmin = min(min(normal_x), min(normal_x_unfixed))
    boxsize_xmax = max(max(normal_x), max(normal_x_unfixed))
    boxsize_ymin = min(min(normal_y), min(normal_y_unfixed))
    boxsize_ymax = max(max(normal_y), max(normal_y_unfixed))
    maxes = max(max(unfixed_maxes), max(fixed_maxes)) + 0.1
    mins = min(min(unfixed_mins), min(fixed_mins)) - 0.1

    xlim = (1.5, 2.15)
    ylim = (3.7, 4.7)
    inset_pos = [
        0.4,
        0.5,
        0.4 * xlim[1] / xlim[0] * 0.5,
        0.5 * ylim[1] / ylim[0] * 0.5,
    ]

    fixed_moire: np.ndarray = fixed.moires[5]
    unfixed_moire: np.ndarray = unfixed.moires[5]
    L_fixed = 1 / (2 * np.sin(np.deg2rad(0.85) / 2))

    xmin, xmax = unfixed_moire[:, 0].min(), unfixed_moire[:, 0].max()
    ymin, ymax = unfixed_moire[:, 1].min(), unfixed_moire[:, 1].max()
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    box_size = 0.15 * (xmax - xmin)
    x0, x1 = cx - box_size, cx + box_size
    y0, y1 = cy - box_size, cy + box_size
    mask = (
        (unfixed_moire[:, 0] >= x0)
        & (unfixed_moire[:, 0] <= x1)
        & (unfixed_moire[:, 1] >= y0)
        & (unfixed_moire[:, 1] <= y1)
    )

    def draw_fixed_boxsize_panel(axis: Axes) -> list[Axes]:
        axis.plot(normal_x, normal_y, color="black", zorder=2)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.set_ylabel("Fixed Boxsize")
        axis.set_xlim(boxsize_xmin, boxsize_xmax)
        axis.set_ylim(boxsize_ymin, boxsize_ymax)
        axis.grid()

        fixed_moire_ax = axis.inset_axes(
            (0.3, 0.01, 0.8, 0.8),
            xlim=(fixed_moire[:, 0].min() - 2, fixed_moire[:, 0].max() + 2),
            ylim=(fixed_moire[:, 1].min() - 2, fixed_moire[:, 1].max() + 2),
            xticklabels=[],
            yticklabels=[],
        )
        fixed_moire_ax.scatter(
            fixed_moire[:, 0],
            fixed_moire[:, 1],
            s=0.4,
            facecolor="black",
            edgecolor="black",
            lw=0,
        )
        fixed_moire_ax.set_aspect("equal")
        fixed_moire_ax.axis("off")

        fixed_L_vec = supercell_vector(L_fixed)
        draw_L_vector(
            fixed_moire_ax,
            (0, fixed_moire[:, 1].min()),
            fixed_L_vec,
            r"$\mathbf{L}_1$",
            color="goldenrod",
        )

        starting_pos = np.array([0, fixed_moire[:, 1].min()]) + fixed_L_vec
        rotated_vec = np.array(
            [
                [np.cos(np.pi / 3), -np.sin(np.pi / 3)],
                [np.sin(np.pi / 3), np.cos(np.pi / 3)],
            ]
        ).reshape(2, 2) @ fixed_L_vec.reshape(-1, 1)
        draw_L_vector(
            fixed_moire_ax,
            starting_pos,
            rotated_vec.ravel(),
            r"$\mathbf{L}_2$",
            color="purple",
        )
        return []

    def draw_fixed_delta_panel(axis: Axes) -> list[Axes]:
        for sep_x, sep_y, label, color in fixed_series:
            axis.plot(sep_x, sep_y, label=label, zorder=2, color=color)
        axis.set_aspect("auto")
        axis.set_xlim(min(fixed_xlim), max(fixed_xlim))
        axis.set_ylim(mins, maxes)
        axis.vlines(
            x=Gamma_array,
            ymin=mins,
            ymax=maxes,
            color="grey",
            linestyle="--",
            zorder=1,
            alpha=0.7,
        )
        return []

    def draw_variable_boxsize_panel(axis: Axes) -> list[Axes]:
        axis.plot(normal_x_unfixed, normal_y_unfixed, color="black", zorder=2)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.set_ylabel("Variable Boxsize")
        axis.set_xlim(boxsize_xmin, boxsize_xmax)
        axis.set_ylim(boxsize_ymin, boxsize_ymax)
        axis.set_xlabel("Twist Angle (in degrees)")
        axis.grid()

        unfixed_moire_ax = axis.inset_axes(
            (0.3, 0.2, 0.8, 0.8),
            xlim=(fixed_moire[:, 0].min(), fixed_moire[:, 0].max()),
            ylim=(fixed_moire[:, 1].min(), fixed_moire[:, 1].max()),
            xticklabels=[],
            yticklabels=[],
        )
        unfixed_moire_ax.set_facecolor("white")
        unfixed_moire_ax.set_alpha(1.0)
        unfixed_moire_ax.patch.set_visible(True)
        unfixed_moire_ax.set_zorder(10)
        unfixed_moire_ax.scatter(
            unfixed_moire[:, 0],
            unfixed_moire[:, 1],
            s=0.7,
            facecolor="black",
            edgecolor="black",
            lw=0,
        )
        unfixed_moire_ax.set_aspect("equal")
        unfixed_moire_ax.axis("off")

        axins = inset_axes(
            unfixed_moire_ax, width="30%", height="30%", loc="lower right"
        )
        axins.scatter(
            unfixed_moire[mask, 0], unfixed_moire[mask, 1], s=1, color="black"
        )
        axins.set_xlim(x0, x1)
        axins.set_ylim(y0, y1)
        axins.set_aspect("equal")
        axins.set_facecolor("white")
        axins.patch.set_alpha(1.0)
        axins.patch.set_visible(True)
        axins.set_zorder(11)
        axins.set_xticks([])
        axins.set_yticks([])

        mark_inset(
            unfixed_moire_ax,
            axins,
            loc1=1,
            loc2=3,
            fc="none",
            ec="gray",
            lw=1.0,
        )
        return []

    def draw_variable_delta_panel(axis: Axes) -> list[Axes]:
        for sep_x, sep_y, label, color in unfixed_series:
            axis.plot(sep_x, sep_y, label=label, zorder=2, color=color)

        axis.set_aspect("auto")
        axis.set_xlim(min(unfixed_xlim), max(unfixed_xlim))
        axis.set_ylim(mins, maxes)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=10))
        axis.set_xlabel("Twist Angle (in degrees)")
        axis.vlines(
            x=Gamma_array,
            ymin=mins,
            ymax=maxes,
            color="grey",
            linestyle="--",
            zorder=1,
            alpha=0.7,
        )

        handles, labels = axis.get_legend_handles_labels()
        axis.legend(
            loc="upper right",
            handles=handles,
            labels=[f"{format_delta(label)}" for label in labels],
            frameon=True,
            facecolor="white",
            edgecolor="black",
            fancybox=True,
        )

        if config.noise_level == 0:
            dat = data[-1]
            sep_x = np.array(list(dat.unfixed.keys()))
            sep_y = np.array(list(dat.unfixed.values()))
            color = (
                colors[tolerances.index(dat.tol) - 1]
                if dat.tol in tolerances and tolerances.index(dat.tol) - 1 < len(colors)
                else colors[0]
            )

            unfixed_zoom_ax = axis.inset_axes(
                inset_pos, xlim=xlim, ylim=ylim, yticklabels=[]
            )
            unfixed_zoom_ax.patch.set_facecolor("white")
            unfixed_zoom_ax.patch.set_alpha(1.0)
            unfixed_zoom_ax.patch.set_visible(True)
            unfixed_zoom_ax.plot(
                sep_x,
                sep_y,
                label=f"{dat.tol:.0e}",
                zorder=2,
                color=color,
                lw=2,
            )
            unfixed_zoom_ax.set_xlim(xlim[0], xlim[1])
            unfixed_zoom_ax.set_ylim(ylim[0], ylim[1])
            unfixed_zoom_ax.vlines(
                x=Gamma_array[(Gamma_array >= xlim[0]) & (Gamma_array <= xlim[1])],
                ymin=ylim[0],
                ymax=ylim[1],
                color="grey",
                linestyle="--",
                zorder=1,
                alpha=0.7,
            )
            mark_inset(
                axis,
                unfixed_zoom_ax,
                loc1=2,
                loc2=4,
                fc="none",
                ec="gray",
            )
            return [unfixed_zoom_ax]
        return []

    fig, ax = plt.subplots(
        2,
        2,
        figsize=(2 * fs_x, 2 * fs_y),
        sharey="col",
        sharex="col",
        constrained_layout=True,
    )
    draw_fixed_boxsize_panel(ax[0, 0])
    draw_fixed_delta_panel(ax[0, 1])
    draw_variable_boxsize_panel(ax[1, 0])
    draw_variable_delta_panel(ax[1, 1])

    file_path = (
        make_dir(fig_dir, "permutation_distances")
        / f"permutation_distances{addifier(config, data_tolerances=[d.tol for d in data if d.tol is not None], tolerances=tolerances)}.pdf"
    )

    # determine if the conditions of saving out subfigures for the paper is met
    save_subfigures = should_save_subfigures()
    subfigure_dir = None
    if save_subfigures:
        subfigure_dir = make_dir(fig_dir, "permutation_distances_subfigure")

    print(f"Saving to file: {file_path}")
    if save:
        print(f"Saving the plot to {file_path}")
        fig.savefig(file_path)

        if save_subfigures and subfigure_dir is not None:
            subplot_drawers = {
                "fixed_boxsize": (draw_fixed_boxsize_panel, False),
                "fixed_boxsize_deltas": (draw_fixed_delta_panel, False),
                "variable_boxsize": (draw_variable_boxsize_panel, False),
                "variable_boxsize_deltas": (draw_variable_delta_panel, True),
            }
            for name, (draw_fn, transparent_main_axis) in subplot_drawers.items():
                build_subplot_figure(
                    draw_fn,
                    subfigure_dir / f"{name}.pdf",
                    transparent_main_axis=transparent_main_axis,
                )

    if display_plot:
        plt.show()
    else:
        plt.close()


def plot_delta_separation_comparison(
    data: list[DistancesModel],
    delta: float,
    angle: float,
    config: ConfigModel,
    fig_dir: Path,
    display_plot: bool = False,
    save: bool = True,
    xlim: list[float | None] | None = None,
    ylim: list[float | None] | None = None,
    title: bool = False,
):
    data_index = None
    for i, dat in enumerate(data):
        if dat.tol == delta:
            data_index = i
            break
    if data_index is None:
        print(f"delta {delta} not found in data.")
        return None

    D = data[data_index].fixed_diagrams[angle]
    plotter = PersistencePlotter(D)

    def draw_density_panel(axis: Axes) -> Axes:
        return plotter.plot_persistence(
            axes=axis,
            add_density=True,
            cmap_for_density="hot_r",
            marker_size=5,
            xlim=xlim,
            ylim=ylim,
            title=title,
        )

    def draw_mechanism_panel(axis: Axes) -> Axes:
        return plotter.delta_separation_mechanism(
            axis, tol=delta, marker_size=5, xlim=xlim, ylim=ylim
        )

    fig, ax = plt.subplots(1, 2, figsize=(2 * fs_x, fs_y), constrained_layout=True)
    ax[0] = draw_density_panel(ax[0])
    ax[1] = draw_mechanism_panel(ax[1])

    filename = f"delta-separation-process{addifier(config=config)}.pdf"
    file_path = make_dir(fig_dir, "delta_separation_comparisons") / filename
    if save:
        print(f"Saving the plot to {file_path}")
        fig.savefig(file_path)
    if display_plot:
        plt.show()
    else:
        plt.close()


def plot_peak_classification(
    classified_peaks,
    fig_dir,
    config,
    tolerances,
    display_plot: bool = False,
    save: bool = True,
):
    ordered_keys = [k for k in ("SSF", "Hausdorff") if k in classified_peaks] + [
        k for k in classified_peaks.keys() if k != "SSF" and k != "Hausdorff"
    ]
    plot_items = [(k, classified_peaks[k]) for k in ordered_keys]

    n_plots = len(plot_items)
    ncols = 4

    nrows = 1 if n_plots <= ncols else int(np.ceil(n_plots / ncols).item())
    figsize = (2 * fs_x, 2 * fs_y if nrows != 1 else fs_y)

    fig, ax = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    ax = np.atleast_1d(ax).flatten()
    x_min, x_max = None, None
    for _, dat in plot_items:
        theta_vals = dat["theta"]
        if len(theta_vals) == 0:
            continue
        x_min = theta_vals.min() if x_min is None else min(x_min, theta_vals.min())
        x_max = theta_vals.max() if x_max is None else max(x_max, theta_vals.max())

    for j, (tol, dat) in enumerate(plot_items):
        if j == nrows * ncols:
            break
        classified = dat["classified"]
        theta_vals = dat["theta"]
        peaks = dat["peaks"]

        # Extract angles properly
        tp_angles = [tp[0] for tp in classified["TP"]] if classified["TP"] else []
        fp_angles = classified["FP"]
        fn_angles = classified["FN"]

        # Scatter plots
        if tp_angles:
            tp_vals = np.interp(tp_angles, theta_vals, peaks.s)
            ax[j].scatter(
                tp_angles,
                tp_vals,
                color="green",
                marker="o",
                label="TP",
                zorder=3,
            )
        if fp_angles:
            fp_vals = np.interp(fp_angles, theta_vals, peaks.s)
            ax[j].scatter(
                fp_angles,
                fp_vals,
                color="red",
                marker="s",
                label="FP",
                zorder=4,
            )
        if fn_angles:
            fn_vals = np.interp(fn_angles, theta_vals, peaks.s)
            ax[j].scatter(
                fn_angles,
                fn_vals,
                color="blue",
                marker="x",
                label="FN",
                zorder=3,
            )

        # Threshold line
        ax[j].axhline(
            y=peaks.tau, color="gray", linestyle="--", label=r"$\tau_d(\kappa)$"
        )
        ax[j].set_title(f"{format_delta(tol)}")
        if j >= (nrows - 1) * ncols:
            ax[j].set_xlabel("")

        if j % ncols == 0:
            ax[j].set_ylabel(r"Score $(s_d)$")

        ax[j].set_yscale("log")
        if j == 0:
            ax[j].legend(
                ncols=2,
                frameon=True,
                loc="upper right",
                facecolor="white",
                edgecolor="black",
                fancybox=True,
            )
        ax[j].grid(True)
        ax[j].set_ylim(1e-2, 1e4)

    if x_min is not None and x_max is not None:
        for axis in ax:
            axis.set_xlim(x_min, x_max)

    # Hide unused subplots
    for idx in range(n_plots, len(ax)):
        ax[idx].axis("off")

    fig.supxlabel("Twist Angle (in degrees)")

    # Save figure
    file_path = (
        make_dir(fig_dir, "peak_classification")
        / f"peak_classification{addifier(config, data_tolerances=[k for k in classified_peaks.keys() if k != 'FFT'], tolerances=tolerances)}.pdf"
    )
    if save:
        print(f"Saving the plot to {file_path}")
        fig.savefig(file_path)
    if display_plot:
        plt.show()
    else:
        plt.close()


def plot_metrics_bar(
    prf1_frame: pd.DataFrame,
    fig_dir: Path,
    config: ConfigModel,
    tolerances: list[float],
    display_plot: bool = False,
    save: bool = True,
):
    _, ax = plt.subplots(1, 1)

    data_vals = [
        _norm_tol(v)
        for v in prf1_frame["Tolerance"].unique()
        if v is not None and v != "FFT"
    ]
    tol_vals = [_norm_tol(v) for v in tolerances if v is not None and v != "FFT"]
    include_fft = len(set(data_vals)) < len(set(tol_vals))

    subset = prf1_frame if include_fft else prf1_frame[prf1_frame["Tolerance"] != "FFT"]
    g = sns.barplot(
        data=subset,
        x="Tolerance",
        y="Metric Score",
        hue="Metric Name",
        edgecolor="black",
        dodge=True,
        palette=list(colormaps["Set1"](range(5)))[:3],
        zorder=2,
        ax=ax,
    )

    # Add hatching per metric
    g.set_ylim(0, 1)
    # ax.grid(zorder = 1)
    title = g.get_title()
    g.set_title(title.replace("Metric Name = ", ""))
    g.set_ylabel(g.get_ylabel())
    g.set_xlabel(r"$\delta$")
    g.set_xticks(
        subset.Tolerance.unique(),
        list(map(lambda x: f"{format_delta(x)}", subset.Tolerance.unique())),
    )
    g.yaxis.set_major_locator(MaxNLocator(nbins=10, prune=None))
    g.grid(zorder=1)

    filename = f"accuracy-metrics{addifier(config, data_tolerances=list(prf1_frame['Tolerance'].unique()), tolerances=tolerances)}.pdf"
    file_path = make_dir(fig_dir, "accuracy_metrics") / filename
    if save:
        print(f"Saving the plot to {file_path}")
        plt.savefig(file_path)
    if display_plot:
        plt.show()
    else:
        plt.close()


def plot_patk_ratk(
    metric_data: dict[str, dict[str, Any]],
    fig_dir: Path,
    config: ConfigModel,
    tolerances: list[Any],
    display_plot: bool = False,
    save: bool = True,
):
    def _run_once(metric_data: dict[str, dict[str, Any]], key: str) -> pd.DataFrame:
        atk_frame = pd.DataFrame(
            [
                (tol, k, atk)
                for tol, v in metric_data.items()
                for k, atk in v[key].items()
            ],
            columns=["Tolerance", "K", key],
        )
        if not include_ssf_and_haus:
            atk_frame = atk_frame[
                (atk_frame["Tolerance"] != "SSF")
                & (atk_frame["Tolerance"] != "Hausdorff")
            ].reset_index(drop=True)

        pivoted_atk = atk_frame.pivot_table(index="K", columns="Tolerance", values=key)
        order = []
        if include_ssf_and_haus and "SSF" in pivoted_atk.columns:
            order.append("SSF")
        if include_ssf_and_haus and "Hausdorff" in pivoted_atk.columns:
            order.append("Hausdorff")
        order.extend(
            idx for idx in pivoted_atk.columns if idx != "SSF" and idx != "Hausdorff"
        )

        pivoted_atk = pivoted_atk.loc[:, order]
        pivoted_atk.columns = [f"{format_delta(v)}" for v in pivoted_atk.columns]
        return pivoted_atk

    data_vals = [
        _norm_tol(v)
        for v in metric_data.keys()
        if v is not None and v != "SSF" and v != "Hausdorff"
    ]
    tol_vals = [
        _norm_tol(v)
        for v in tolerances
        if v is not None and v != "SSF" and v != "Hausdorff"
    ]
    requested_special = {v for v in ("SSF", "Hausdorff") if v in tolerances}
    available_special = {v for v in ("SSF", "Hausdorff") if v in metric_data}
    include_ssf_and_haus = (len(set(data_vals)) < len(set(tol_vals))) or bool(
        requested_special & available_special
    )

    # create heatmap of precision at k
    patk_frame = _run_once(metric_data, "P@K")

    # RECALL AT K
    ratk_frame = _run_once(metric_data, "R@K")

    colormap = "RdYlGn"
    _, ax = plt.subplots(
        2, 1, figsize=(2 * fs_x, 2 * fs_y), sharex=True, constrained_layout=True
    )
    subset_values = np.linspace(0, len(patk_frame) - 1, 8).astype(int)
    ratk_subset = ratk_frame.iloc[subset_values, :].T
    patk_subset = patk_frame.iloc[subset_values, :].T

    # R@K
    g = sns.heatmap(
        ratk_subset,
        vmin=0,
        vmax=1,
        cmap=colormap,
        cbar=False,
        linewidths=0.5,
        linecolor="white",
        annot=True,
        fmt=".2f",
        ax=ax[0],
    )
    # Only keep every 4th K
    g.set_xlabel(r"")
    g.set_ylabel(r"")
    g.set_xticks(
        np.arange(ratk_subset.shape[1]) + 0.5,
        [str(v) for v in ratk_subset.columns],
    )
    g.set_yticks(
        np.arange(ratk_subset.shape[0]) + 0.5,
        [str(v) for v in ratk_subset.index],
        rotation=0,
    )
    g.set_title(r"Recall@$K$")

    ##### P@K
    g = sns.heatmap(
        patk_subset,
        vmin=0,
        vmax=1,
        cmap=colormap,
        cbar=False,
        linewidths=0.5,
        linecolor="white",
        annot=True,
        fmt=".2f",
        ax=ax[1],
    )
    g.set_ylabel("")
    g.set_xticks(
        np.arange(patk_subset.shape[1]) + 0.5,
        [str(v) for v in patk_subset.columns],
    )
    g.set_yticks(
        np.arange(patk_subset.shape[0]) + 0.5,
        [str(v) for v in patk_subset.index],
        rotation=0,
    )
    g.set_title(r"Precision@$K$")
    g.set_xlabel(r"$K$")

    filename = f"heatmaps-at-k{addifier(config, data_tolerances=list(metric_data.keys()), tolerances=tolerances)}.pdf"
    file_path = make_dir(fig_dir, "heatmaps_at_k") / filename
    if save:
        print(f"Saving the plot to {file_path}")
        plt.savefig(file_path)
    if display_plot:
        plt.show()
    else:
        plt.close()


def plot_noise_summary(
    noise_summary: pd.DataFrame,
    fig_dir: Path,
    config: ConfigModel,
    tolerances: list[Any],
    display_plot: bool = False,
    save: bool = True,
):
    # Reshape long form
    noise_sum_temp = noise_summary[noise_summary["Tolerance"] != "FFT"]
    x = np.arange(len(noise_sum_temp["Tolerance"]))
    width = 0.4  # bar width

    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()

    colors = list(colormaps["Set1"](range(5)))[3:]

    # First metric: Noise-MAD
    bars1 = ax1.bar(
        x - width / 2,
        noise_sum_temp["Noise-MAD"],
        width,
        label="Noise-MAD",
        color=colors[0],
        edgecolor="black",
        zorder=2,
    )

    # Second metric: SNR
    bars2 = ax2.bar(
        x + width / 2,
        noise_sum_temp["SNR"],
        width,
        label="SNR",
        color=colors[1],
        edgecolor="black",
        zorder=2,
    )

    # Axes formatting
    ax1.set_xlabel(r"$\delta$")
    ax1.set_ylabel("Noise-MAD", color=colors[0])
    ax2.set_ylabel("SNR", color=colors[1], rotation=270, labelpad=10)
    ax1.tick_params(axis="y", colors=colors[0])
    ax2.tick_params(axis="y", colors=colors[1])

    # Custom x-ticks
    ax1.set_ylim(0, noise_sum_temp["Noise-MAD"].max().round())
    ax2.set_ylim(0, noise_sum_temp["SNR"].max().round())
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))

    xticks = x
    ax1.set_xticks(xticks, [f"{format_delta(v)}" for v in noise_sum_temp["Tolerance"]])

    # Legends: combine handles
    handles, labels = [], []
    for bars, ax in [(bars1, ax1), (bars2, ax2)]:
        handle, label = ax.get_legend_handles_labels()
        handles += handle
        labels += label
    ax1.legend(
        handles, 
        labels, 
        title="Noise Metric", 
        loc="upper left")
    ax1.grid()

    filename = f"noise-metrics{addifier(config, data_tolerances=list(noise_summary['Tolerance'].unique()), tolerances=tolerances)}.pdf"
    file_path = make_dir(fig_dir, "noise_metrics") / filename
    if save:
        print(f"Saving the plot to {file_path}")
        plt.savefig(file_path)
    if display_plot:
        plt.show()
    else:
        plt.close()
