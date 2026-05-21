import gc

import numpy as np
from typing import Literal, Any
from scipy.ndimage import gaussian_filter1d
import pandas as pd
from torchmetrics.retrieval import RetrievalPrecision, RetrievalRecall
import torch

from pathlib import Path

from plotters import (
    plot_permutation_distances,
    plot_delta_separation_comparison,
    plot_peak_classification,
    plot_patk_ratk,
)
from moire_functions import HoneycombPipeline, collect_honeycomb_across_parameters
from ssf_process import calculate_ssf_across_angles
from geometry_process import compute_hausdorff_across_angles
from models import ConfigModel, DistancesModel, SSFRunResult, PeakClassficationResult


def mad(x):
    return np.median(np.abs(x - np.median(x)))


def detect_peaks(theta, f, kappa: float = 1.4826) -> PeakClassficationResult:
    # tau = kappa * MAD(s)

    # sort & cast
    order = np.argsort(theta)
    theta = np.asarray(theta, dtype=float)[order]
    f = np.asarray(f, dtype=float)[order]
    n = len(f)
    if n < 2:
        return PeakClassficationResult(
            theta=theta,
            f=f,
            df=np.zeros(n, dtype=float),
            s=np.zeros(n, dtype=float),
            ddf=np.full(n, np.nan, dtype=float),
            tau=0.0,
            keep_idx=np.array([], dtype=int),
            remove_idx=np.arange(n, dtype=int),
        )

    # first derivative and score
    df = np.empty(n, dtype=float)
    df[0] = (f[1] - f[0]) / (theta[1] - theta[0])
    df[1:] = (f[1:] - f[:-1]) / (theta[1:] - theta[:-1])
    s = -df  # score

    # curvature (second derivative) for gating
    ddf = np.full(n, np.nan, dtype=float)
    for i in range(1, n - 1):
        hi = theta[i + 1] - theta[i]
        hi1 = theta[i] - theta[i - 1]
        ddf[i] = (((f[i + 1] - f[i]) / hi) - ((f[i] - f[i - 1]) / hi1)) / (
            (hi + hi1) / 2.0
        )

    tau = kappa * mad(s)
    thresh_gate = s >= tau
    curve_gate = ddf > 0

    # build mask/indices
    mask = np.zeros(n, dtype=bool)
    mask[thresh_gate & curve_gate] = True
    keep_idx = np.flatnonzero(mask)
    remove_idx = np.flatnonzero(~mask)

    # 9) return (same keys as your previous function)
    return PeakClassficationResult(
        theta=theta,
        f=f,
        df=df,
        s=s,
        ddf=ddf,
        tau=tau,
        keep_idx=keep_idx,
        remove_idx=remove_idx,
    )


def classification_procedure(
    theta, peak_idx, commensurate_angles: list[float], epsilon: float = 1.0
):
    theta = np.asarray(theta, dtype=float)
    det = theta[peak_idx]
    Gamma = np.asarray(commensurate_angles, dtype=float)

    pairs = []
    for i, d in enumerate(det):
        diffs = np.abs(Gamma - d)
        j = int(np.argmin(diffs))
        pairs.append((diffs[j], i, j))
    pairs.sort()  # smallest distance first

    matched_gamma = set()
    matched_det = set()
    TP, FP, FN = [], [], []
    for dist, i, j in pairs:
        if dist <= epsilon and (j not in matched_gamma) and (i not in matched_det):
            TP.append((det[i], Gamma[j]))
            matched_det.add(i)
            matched_gamma.add(j)

    FP = [det[i] for i in range(len(det)) if i not in matched_det]
    FN = [Gamma[j] for j in range(len(Gamma)) if j not in matched_gamma]

    tp_count, fp_count, fn_count = len(TP), len(FP), len(FN)
    precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0.0
    recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0.0
    F1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "TP_Counts": tp_count,
        "FP_Counts": fp_count,
        "FN_Counts": fn_count,
        "precision": precision,
        "recall": recall,
        "f1": F1,
        "TP": TP,
        "FP": FP,
        "FN": FN,
    }


def classify_peaks(
    data: list[DistancesModel],
    ssf_result: SSFRunResult,
    haus_dict: dict[float, float],
    kappa: float,
    threshold: float,
    commensurate_angles: list[float],
    fixed_box_size: bool,
) -> dict[str, dict[str, Any]]:
    classified_peaks = dict()
    size_fix = "fixed" if fixed_box_size else "unfixed"
    for dat in data:
        tol = f"{float(dat.tol):.0e}" if dat.tol > 0 else "0"
        current_dat = getattr(dat, size_fix)
        theta_vals = np.array(list(current_dat.keys()))
        f_theta = np.array(list(current_dat.values()))
        # f_theta_tilde = (f_theta - np.median(f_theta)) / (kappa * mad(f_theta))

        peaks = detect_peaks(theta_vals, f_theta, kappa=kappa)
        classified = classification_procedure(
            commensurate_angles=commensurate_angles,
            theta=peaks.theta,
            peak_idx=peaks.keep_idx,
            epsilon=threshold,
        )
        classified_peaks[tol] = {
            "theta": peaks.theta,
            "f_theta": peaks.f,
            "peaks": peaks,
            "classified": classified,
        }

    # CALCULATE FOR THE SSF
    theta_vals = np.array(ssf_result.angles, dtype=float)
    f_theta = ssf_result.distances
    peaks = detect_peaks(theta_vals, f_theta, kappa=kappa)
    classified = classification_procedure(
        theta=peaks.theta,
        peak_idx=peaks.keep_idx,
        commensurate_angles=commensurate_angles,
        epsilon=threshold,
    )
    classified_peaks["SSF"] = {
        "theta": peaks.theta,
        "f_theta": peaks.f,
        "peaks": peaks,
        "classified": classified,
    }

    # CALCULATE FOR THE HAUSDORF
    theta_vals = np.array(list(haus_dict.keys()))
    f_theta = np.array(list(haus_dict.values()))
    peaks = detect_peaks(theta_vals, f_theta, kappa=kappa)
    classified = classification_procedure(
        theta=peaks.theta,
        peak_idx=peaks.keep_idx,
        commensurate_angles=commensurate_angles,
        epsilon=threshold,
    )
    classified_peaks["Hausdorff"] = {
        "theta": peaks.theta,
        "f_theta": peaks.f,
        "peaks": peaks,
        "classified": classified,
    }

    return classified_peaks


def get_scores(peak_idx, df):
    return -df[peak_idx]


def _collect_preds_targets_indexes(
    theta: np.ndarray,
    peak_idx: np.ndarray,
    df: np.ndarray,
    classified: dict[str, Any],
    epsilon: float,
):
    detected_angles = theta[peak_idx]
    preds = -df[peak_idx]

    tp_detected = [d for d, _ in classified["TP"]]
    targets = torch.zeros(len(detected_angles), dtype=torch.int)
    remaining = tp_detected.copy()

    for i, angle in enumerate(detected_angles):
        for j, d in enumerate(remaining):
            if abs(d - angle) <= epsilon:
                targets[i] = 1
                remaining.pop(j)
                break

    preds_t = torch.tensor(preds, dtype=torch.float32)
    targets_t = targets.detach().clone().to(dtype=torch.bool)
    indexes_t = torch.zeros_like(targets_t, dtype=torch.long)
    return preds_t, targets_t, indexes_t


def precision_at_k(
    k: int,
    *,
    theta: np.ndarray,
    peak_idx: np.ndarray,
    epsilon: float,
    df: np.ndarray,
    classified: dict[str, Any],
):
    preds, targets, indexes = _collect_preds_targets_indexes(
        theta, peak_idx, df, classified, epsilon
    )
    return RetrievalPrecision(top_k=k)(
        preds=preds, target=targets, indexes=indexes
    ).item()


def recall_at_k(
    k: int,
    *,
    theta: np.ndarray,
    peak_idx: np.ndarray,
    epsilon: float,
    df: np.ndarray,
    classified: dict[str, Any],
):
    preds, targets, indexes = _collect_preds_targets_indexes(
        theta, peak_idx, df, classified, epsilon
    )
    return RetrievalRecall(top_k=k)(preds=preds, target=targets, indexes=indexes).item()


def calculate_metrics(
    classified_peaks: dict[str, dict[str, Any]],
    commensurate_angles: list[float],
    threshold: float,
) -> dict[str, dict[str, Any]]:
    metric_data = dict()
    for tol, dat in classified_peaks.items():
        theta = dat["theta"]
        peaks = dat["peaks"]
        classified = dat["classified"]

        scores = get_scores(peaks.keep_idx, peaks.df)
        ks = range(1, len(commensurate_angles) + 1)
        p_at_k = {
            k: precision_at_k(
                theta=theta,
                peak_idx=peaks.keep_idx,
                df=peaks.df,
                k=k,
                epsilon=threshold,
                classified=classified,
            )
            for k in ks
        }
        r_at_k = {
            k: recall_at_k(
                theta=theta,
                peak_idx=peaks.keep_idx,
                df=peaks.df,
                k=k,
                epsilon=threshold,
                classified=classified,
            )
            for k in ks
        }

        metric_data[tol] = {
            "df": peaks.df,
            "peaks": peaks.keep_idx,
            "scores": scores,
            "tp": classified["TP_Counts"],
            "fp": classified["FP_Counts"],
            "fn": classified["FN_Counts"],
            "precision": classified["precision"],
            "recall": classified["recall"],
            "f1": classified["f1"],
            "P@K": p_at_k,
            "R@K": r_at_k,
        }
    return metric_data


def construct_prf1_frame(metric_data: dict[str, dict[str, Any]]) -> pd.DataFrame:
    prf1_frame = pd.DataFrame(
        [(k, v["precision"], v["recall"], v["f1"]) for k, v in metric_data.items()],
        columns=["Tolerance", "Precision", "Recall", "F1"],
    )
    prf1_frame = pd.melt(
        prf1_frame,
        id_vars=["Tolerance"],
        var_name="Metric Name",
        value_name="Metric Score",
    )
    return prf1_frame


def robust_noise_from_df(df, kappa: float, peaks=None, exclude_halfwidth=2):
    """
    Estimate background noise from df by excluding a small window around each peak.
    Returns median, MAD, sigma_hat and #background samples used.
    """
    x = np.asarray(df, dtype=float)
    mask = np.ones_like(x, dtype=bool)

    if peaks is not None and len(peaks) > 0 and exclude_halfwidth is not None:
        peaks = np.asarray(peaks, dtype=int)
        for p in peaks:
            lo = max(0, p - exclude_halfwidth)
            hi = min(len(x), p + exclude_halfwidth + 1)
            mask[lo:hi] = False

    bg = x[mask]
    if bg.size == 0:  # fallback: use all samples
        bg = x

    med = np.median(bg)
    mad = np.median(np.abs(bg - med))
    sigma_hat = kappa * mad
    return {"median": med, "mad": mad, "sigma": sigma_hat, "n_bg": int(bg.size)}


def snr_for_peaks(df, peaks, sigma_hat, eps=1e-12):
    """
    Uses your convention score = -df[peak] (positive for down-jumps).
    Returns arrays: snr_linear, snr_db.
    """
    peaks = np.asarray(peaks, dtype=int)
    scores = -np.asarray(df, dtype=float)[peaks]
    denom = max(sigma_hat, eps)
    snr_lin = scores / denom
    snr_db = 20.0 * np.log10(np.maximum(snr_lin, eps))
    return scores, snr_lin, snr_db


def calculate_noise_summary(
    metric_data: dict[str, dict[str, Any]], kappa: float
) -> pd.DataFrame:
    # ---- compute for every tolerance in your metric_data ----
    noise_summary_rows = []
    for tol, v in metric_data.items():
        df = v["df"]
        peaks = v["peaks"]

        noise = robust_noise_from_df(df, kappa=kappa, peaks=peaks, exclude_halfwidth=2)
        scores = v.get("scores", -df[peaks])  # reuse if you already stored it
        _, snr_lin, snr_db = snr_for_peaks(df, peaks, sigma_hat=noise["sigma"])

        # stash into metric_data for later use/plots
        v["noise"] = noise
        v["scores"] = scores
        v["snr_linear_per_peak"] = snr_lin
        v["snr_db_per_peak"] = snr_db
        v["snr_linear_median"] = float(np.median(snr_lin)) if snr_lin.size else np.nan
        v["snr_linear_mean"] = float(np.mean(snr_lin)) if snr_lin.size else np.nan
        v["snr_linear_max"] = float(np.max(snr_lin)) if snr_lin.size else np.nan

        noise_summary_rows.append(
            (
                tol,
                noise["mad"],
                noise["sigma"],
                v["snr_linear_median"],
                v["snr_linear_mean"],
                v["snr_linear_max"],
                len(peaks),
                noise["n_bg"],
            )
        )

    noise_summary = pd.DataFrame(
        noise_summary_rows,
        columns=[
            "Tolerance",
            "Noise-MAD",
            "NoiseSigma",
            "SNR_median",
            "SNR",
            "SNR_max",
            "NumPeaks",
            "N_background",
        ],
    )
    return noise_summary


class Pipeline:
    def __init__(
        self,
        angles: list[float],
        data_dir: Path,
        fig_dir: Path,
        tolerances: list[float],
        Gamma: list[float],
    ):
        self.angles = angles
        self.data_dir = data_dir
        self.fig_dir = fig_dir
        self.tolerances = tolerances
        self.Gamma = Gamma

    @staticmethod
    def _normalize_tolerance_label(tol: Any) -> str:
        if tol is None:
            return ""
        if isinstance(tol, str):
            if tol in {"SSF", "Hausdorff"}:
                return tol
            try:
                tol = float(tol)
            except ValueError:
                return tol
        value = float(tol)
        return "0" if np.isclose(value, 0.0) else f"{value:.0e}"

    def _tolerance_tag(self, tolerances: list[Any]) -> str:
        labels = [
            self._normalize_tolerance_label(tol)
            for tol in tolerances
            if tol is not None
        ]
        if not labels:
            return "(none)"
        return f"({','.join(labels).replace('+', '')})"

    def _frame_matches_requested_tolerances(
        self, frame: pd.DataFrame, tolerances: list[float]
    ) -> bool:
        if "Tolerance" not in frame.columns:
            return False
        expected = {
            self._normalize_tolerance_label(tol)
            for tol in tolerances
            if tol is not None
        }
        actual = {
            self._normalize_tolerance_label(tol) for tol in frame["Tolerance"].unique()
        }
        specials = {"SSF", "Hausdorff"}
        return {v for v in actual if v not in specials} == expected

    def _run_once(
        self,
        data: list[DistancesModel],
        tolerances: list[float],
        fixed_box_size: bool,
        ssf_result: SSFRunResult,
        haus_dict: dict[float, float],
        config: ConfigModel,
        fixed: HoneycombPipeline,
        unfixed: HoneycombPipeline,
        trial: int,
        save_path: Path,
        add_noise: bool,
        kappa: float,
        display_plots: bool,
        save_plots: bool,
        save: bool,
        overwrite: bool,
        offset_for_vec: tuple[int, int] = (5, 0),
        xlim_for_pers: list[float | None] | None = None,
        ylim_for_pers: list[float | None] | None = None,
    ) -> pd.DataFrame:
        dtheta = np.diff(np.sort(np.asarray(self.angles, dtype=float)))
        m_grid = 0.5 * np.median(dtheta) if dtheta.size else np.inf

        Gamma_sorted = np.sort(np.asarray(self.Gamma, dtype=float))
        dGamma = np.diff(Gamma_sorted)
        m_gamma = 0.25 * np.min(dGamma) if dGamma.size else np.inf

        matching_threshold = float(min(m_grid, m_gamma))
        if not np.isfinite(matching_threshold):
            matching_threshold = 1.0
        print(
            "Using threshold of "
            f"{matching_threshold:.4f} from m_grid={m_grid:.4f} and m_gamma={m_gamma:.4f}."
        )

        # Classify peaks before generating downstream metrics and plots.
        print("CLASSIFYING PEAKS")
        classified_peaks = classify_peaks(
            data=data,
            ssf_result=ssf_result,
            haus_dict=haus_dict,
            kappa=kappa,
            threshold=matching_threshold,
            commensurate_angles=self.Gamma,
            fixed_box_size=fixed_box_size,
        )

        # Calculate Metrics
        print("CALCULATING METRICS")
        metric_data = calculate_metrics(
            classified_peaks=classified_peaks,
            commensurate_angles=self.Gamma,
            threshold=matching_threshold,
        )
        counts_frame = pd.DataFrame(
            [
                (tol, v["tp"], v["fp"], v["fn"], len(v["peaks"]))
                for tol, v in metric_data.items()
            ],
            columns=["Tolerance", "TP", "FP", "FN", "NumPeaks"],
        )
        prf1_frame = construct_prf1_frame(metric_data)

        # Noise Summary
        print("CALCULATING NOISE SUMMARY")
        noise_summary = calculate_noise_summary(metric_data=metric_data, kappa=kappa)

        # Generate plots together so the plotting stage is kept in one place.
        plot_permutation_distances(
            data=data,
            fig_dir=self.fig_dir,
            config=config,
            Gamma=self.Gamma,
            fixed=fixed,
            unfixed=unfixed,
            display_plot=display_plots,
            tolerances=self.tolerances,
            save=save_plots,
            offset_for_vec=offset_for_vec,
        )

        plot_delta_separation_comparison(
            data=data,
            delta=1e-2,
            angle=3.8902381690076453,
            config=config,
            fig_dir=self.fig_dir,
            display_plot=display_plots,
            save=save_plots,
            xlim=xlim_for_pers,
            ylim=ylim_for_pers,
            title=True,
        )

        plot_peak_classification(
            classified_peaks=classified_peaks,
            fig_dir=self.fig_dir,
            config=config,
            tolerances=tolerances,
            display_plot=display_plots,
            save=save_plots,
        )

        print("CALCULATING P@K AND R@K")
        plot_patk_ratk(
            metric_data=metric_data,
            fig_dir=self.fig_dir,
            config=config,
            tolerances=tolerances,
            display_plot=display_plots,
            save=save_plots,
        )

        # Combine PRF1 and Noise Summary for output
        melted_noise_summary = noise_summary[["Tolerance", "SNR"]].melt(
            id_vars="Tolerance", var_name="Metric Name", value_name="Metric Score"
        )
        total_dataframe = pd.concat(
            [prf1_frame, melted_noise_summary], axis=0, ignore_index=True
        )
        total_dataframe = total_dataframe.pivot(
            index="Tolerance", columns="Metric Name", values="Metric Score"
        ).reset_index()
        total_dataframe = total_dataframe.merge(
            counts_frame, on="Tolerance", how="left"
        )
        total_dataframe.columns.name = None
        total_dataframe = total_dataframe.sort_values("Tolerance", ascending=True)
        total_dataframe["Noise Level"] = config.noise_level
        total_dataframe["Apply Noise To"] = config.apply_noise_to
        total_dataframe["Box Size"] = "fixed" if fixed_box_size else "unfixed"
        if add_noise:
            total_dataframe["Trial"] = trial

        if save and (not save_path.exists() or overwrite):
            total_dataframe.to_csv(save_path, index=False)

        if display_plots:
            display(total_dataframe)  # type:ignore

        return total_dataframe

    def _condense_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        # condense by averaging and standard deviation over trials
        group_cols = ["Tolerance", "Noise Level", "Apply Noise To", "Box Size"]
        metric_cols = [
            col for col in frame.columns if col not in group_cols + ["Trial"]
        ]
        condensed_frame = (
            frame.groupby(group_cols, dropna=False)[metric_cols]
            .agg(["mean", "std"])
            .stack(0)
            .stack()
            .reset_index()
            .rename(columns={"level_4": "Metric", "level_5": "Measurement", 0: "Value"})
        )
        return condensed_frame

    def run_pipeline(
        self,
        noise_levels: list[float],
        apply_noise_to: list[float],
        fixed_box_size: bool,
        sub_tolerances: list[float] | None = None,
        kappa: float = 1.4826,
        sigma: float = 1,
        just_data: bool = False,
        display_plots: bool = False,
        overwrite: bool = False,
        condense_frame: bool = False,
        save: bool = True,
        save_plots: bool = True,
        ssf_configs: dict = {},
        number_of_trials: int = 15,
        offset_for_vec: tuple[int, int] = (5, 0),
        xlim_for_pers: list[float | None] | None = None,
        ylim_for_pers: list[float | None] | None = None,
    ):
        frames: list[pd.DataFrame] = []
        selected_tolerances = (
            self.tolerances if sub_tolerances is None else sub_tolerances
        )
        tol_tag = self._tolerance_tag(selected_tolerances)
        for noise_level in noise_levels:
            for ant in apply_noise_to:
                self.data_dir.mkdir(parents=True, exist_ok=True)
                num_trials = 1 if noise_level <= 0 or ant <= 0 else number_of_trials

                fix_box_size = "fixed" if fixed_box_size else "unfixed"
                add_noise = noise_level > 0 and ant > 0
                ant_tag = f"{ant:.1f}"

                satisfied = 0
                preloaded_trial_frames: list[pd.DataFrame] = []
                save_paths: dict[int, Path] = dict()

                # instantiate dir and make sure it exists
                metric_table_dir = self.data_dir / "metric_tables"
                metric_table_dir.mkdir(parents=True, exist_ok=True)

                for trial in range(num_trials):
                    trial_addifier = f"_trial={trial}" if add_noise else ""
                    save_path = (
                        metric_table_dir
                        / f"metric_table_kappa={kappa}_sigma={sigma}{trial_addifier}_tols={tol_tag}_fixboxsize={fix_box_size}.csv"
                        if not add_noise
                        else metric_table_dir
                        / f"metric_table_noise={noise_level}_applyto={ant_tag}_kappa={kappa}_sigma={sigma}{trial_addifier}_tols={tol_tag}_fixboxsize={fix_box_size}.csv"
                    )
                    save_paths[trial] = save_path

                    if not save_path.exists():
                        print(f"Save path {save_path} doesn't exist. Running now...")
                    else:
                        total_dataframe = pd.read_csv(save_path)
                        if display_plots:
                            display(total_dataframe)  # type:ignore
                        elif just_data and not overwrite:
                            if self._frame_matches_requested_tolerances(
                                total_dataframe, selected_tolerances
                            ):
                                print(f"Loading data from {save_path}")
                                preloaded_trial_frames.append(total_dataframe)
                                satisfied += 1
                                continue
                            print(
                                f"Found stale tolerance set in {save_path}. "
                                "Recomputing for requested tolerances."
                            )

                if satisfied == num_trials:
                    combined = pd.concat(preloaded_trial_frames, ignore_index=True)
                    if condense_frame:
                        combined = self._condense_frame(combined)
                    frames.append(combined)
                    continue

                else:
                    if overwrite:
                        print(
                            f"Overwriting existing data for tolerances={selected_tolerances}, noise_level={noise_level}, ant={ant}..."
                        )

                    data, config, fixed, unfixed = collect_honeycomb_across_parameters(
                        self.angles,
                        tolerances=selected_tolerances,
                        method="graph",
                        noise=noise_level,
                        apply_noise_to=ant,
                        data_dir=self.data_dir,
                        num_trials=num_trials,
                        verbose=False,
                        overwrite=overwrite,
                    )

                    selected_size_pipelines = fixed if fixed_box_size else unfixed

                    # Compute SSF once
                    size_selected_ssf_by_trial = calculate_ssf_across_angles(
                        selected_size_pipelines,
                        config=config,
                        scale_to_same_size=True,
                        **ssf_configs,
                    )
                    size_fix_ssf_dict_by_trial = {
                        trial: ssf_scores
                        for trial, ssf_scores in size_selected_ssf_by_trial.items()
                    }

                    # Compute Hausdorff once
                    size_selected_hausdorff_by_trial = compute_hausdorff_across_angles(
                        selected_size_pipelines, scale_to_same_size=True
                    )
                    size_fix_haus_dict_by_trial = {
                        trial: hausdorff_scores
                        for trial, hausdorff_scores in size_selected_hausdorff_by_trial.items()
                    }

                    trial_frames = []
                    for trial, trial_data in data.items():
                        trial_size_fix_ssf = size_fix_ssf_dict_by_trial[trial]
                        trial_size_fix_haus = size_fix_haus_dict_by_trial[trial]
                        trial_config = config[trial]
                        trial_fixed = fixed[trial]
                        trial_unfixed = unfixed[trial]
                        trial_frames.append(
                            self._run_once(
                                data=trial_data,
                                ssf_result=trial_size_fix_ssf,
                                haus_dict=trial_size_fix_haus,
                                config=trial_config,
                                fixed=trial_fixed,
                                unfixed=trial_unfixed,
                                trial=trial,
                                save_path=save_paths[trial],
                                add_noise=add_noise,
                                fixed_box_size=fixed_box_size,
                                tolerances=self.tolerances,
                                kappa=kappa,
                                display_plots=display_plots,
                                save_plots=save_plots,
                                overwrite=overwrite,
                                save=save,
                                offset_for_vec=offset_for_vec,
                                xlim_for_pers=xlim_for_pers,
                                ylim_for_pers=ylim_for_pers,
                            )
                        )

                    combined = pd.concat(trial_frames, ignore_index=True)
                    if condense_frame:
                        combined = self._condense_frame(combined)
                    frames.append(combined)

                    del (
                        data,
                        config,
                        fixed,
                        unfixed,
                        size_selected_ssf_by_trial,
                        size_fix_ssf_dict_by_trial,
                    )
                    gc.collect()

        if not frames:
            return pd.DataFrame()

        return pd.concat(frames, axis=0, ignore_index=True)
