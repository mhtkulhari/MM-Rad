#!/usr/bin/env python3
"""Journal-oriented feature analysis for the completed A_Patch pipeline.

The script is deliberately read-only with respect to A_Patch.  It creates a
large catalogue of figures, source-data CSV files, and a manifest under
``Output/x_feature_analysis``.  Missing optional inputs skip only the affected
figures.  The output is intentionally PNG-only at 600 dpi; numerical source
tables and run metadata are not written by this plotting script.

Run
----
  /home/mht/miniconda3/envs/mht/bin/python Code/x_feature_analysis.py

Notes
-----
* Helper radiomic importance is the mean native ExtraTrees importance across
  the estimators inside each calibrated classifier.
* Final csPCa selection plots come directly from the saved nested-CV folds.
* Held-out permutation and feature-count plots use a clearly labelled
  ExtraTrees surrogate trained/evaluated on the saved outer folds; they are not
  presented as importance from the final weighted stack.
* Zone input salience is an absolute path-weight product through the saved MIL
  network.  It is structural salience, not permutation importance or an
  ablation result.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mht_matplotlib_feature_analysis")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import calibration_curve
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline


REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

DEFAULT_INPUT = REPO_ROOT / "Output" / "A_Patch"
DEFAULT_OUTPUT = REPO_ROOT / "Output" / "x_feature_analysis"
COLORS = ["#2864a5", "#2a8c73", "#d17a22", "#7b5ab5", "#c64f7b", "#697386"]
META = {"case_id", "patient_id", "clin_sig", "binary", "scale", "outer_fold"}
ZONE_INPUT_NAMES = [
    "X: csPCa", "X: PZ", "X: TZ", "X: csPCa x PZ", "X: csPCa x TZ",
    "Y: csPCa", "Y: PZ", "Y: TZ", "Y: csPCa x PZ", "Y: csPCa x TZ",
    "z coordinate", "y coordinate", "x coordinate", "scale S1", "scale S2", "scale S3",
]


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 450, "font.family": "DejaVu Serif",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })


def clean(text: object, limit: int = 57) -> str:
    s = str(text)
    replacements = {
        "csPCa_likelihood": "csPCa", "non_csPCa_likelihood": "non-csPCa",
        "PZ_likelihood": "PZ", "TZ_likelihood": "TZ",
        "dominant_cspca_cluster": "dominant cluster", "smoothed_heatmap": "smooth map",
        "largest_hotspot": "largest hotspot", "feature--": "", "fusion(dh)": "Y (D+H)",
        "concat": "X (T2W+ADC)", "_": " ",
    }
    for a, b in replacements.items():
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


def save_fig(fig, path: Path, formats: tuple[str, ...], dpi: int, manifest: list[dict],
             category: str, description: str, source: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    manifest.append({"category": category, "figure": str(path.relative_to(path.parents[2])),
                     "description": description, "source": source})


def save_table(df: pd.DataFrame, path: Path) -> None:
    """Numerical exports are deliberately disabled; figures are PNG-only."""
    return None


def hbar(df: pd.DataFrame, label: str, value: str, title: str, xlabel: str,
         color: str = COLORS[0], figsize: tuple[float, float] | None = None):
    d = df.sort_values(value, ascending=True)
    fig, ax = plt.subplots(figsize=figsize or (7.2, max(3.5, 0.28 * len(d) + 1.2)))
    ax.barh([clean(x) for x in d[label]], d[value], color=color, edgecolor="white", linewidth=0.4)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="y", visible=False)
    return fig


def heatmap(matrix: pd.DataFrame, title: str, cbar_label: str, cmap="YlGnBu",
            annotate: bool = False, figsize: tuple[float, float] | None = None,
            vmin: float | None = None, vmax: float | None = None,
            cbar_ticks: list[float] | None = None,
            black_annotation_rows: set[int] | None = None,
            annotation_fontsize: float = 7,
            x_tick_rotation: float = 35,
            x_axis_label: str | None = None,
            y_axis_label: str | None = None,
            title_pad: float = 6,
            axis_label_pad: float = 8,
            colorbar_pad: float = 0.03,
            colorbar_label_pad: float = 8,
            annotation_decimals: int = 2,
            annotation_white_above: float | None = None):
    fig, ax = plt.subplots(figsize=figsize or (max(5.0, 1.1 * len(matrix.columns) + 2),
                                                max(3.5, 0.35 * len(matrix.index) + 1.5)))
    arr = matrix.to_numpy(dtype=float)
    im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    x_alignment = "center" if x_tick_rotation == 0 else "right"
    ax.set_xticks(
        range(len(matrix.columns)), [clean(x, 28) for x in matrix.columns],
        rotation=x_tick_rotation, ha=x_alignment,
    )
    ax.set_yticks(range(len(matrix.index)), [clean(x, 43) for x in matrix.index])
    ax.tick_params(axis="x", pad=7)
    ax.tick_params(axis="y", pad=6)
    if x_axis_label:
        ax.set_xlabel(x_axis_label, labelpad=axis_label_pad)
    if y_axis_label:
        ax.set_ylabel(y_axis_label, labelpad=axis_label_pad)
    ax.grid(False)
    ax.set_title(title, pad=title_pad)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=colorbar_pad)
    cb.set_label(cbar_label, labelpad=colorbar_label_pad)
    if cbar_ticks is not None:
        cb.set_ticks(cbar_ticks)
        cb.set_ticklabels([f"{value:.2f}" for value in cbar_ticks])
    if annotate and arr.size <= 150:
        threshold = np.nanmedian(arr)
        forced_black = black_annotation_rows or set()
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                if np.isfinite(arr[i, j]):
                    if i in forced_black:
                        annotation_color = "black"
                    elif annotation_white_above is not None:
                        annotation_color = "white" if arr[i, j] > annotation_white_above else "black"
                    else:
                        annotation_color = "white" if arr[i, j] > threshold else "black"
                    ax.text(j, i, f"{arr[i,j]:.{annotation_decimals}f}", ha="center", va="center",
                            fontsize=annotation_fontsize,
                            color=annotation_color)
    return fig


def radiomic_family(name: str) -> str:
    s = name.lower()
    if "mixed" in s or "t2w_adc" in s:
        return "Mixed T2W–ADC"
    if "glcm" in s:
        return "GLCM texture"
    if "grad" in s:
        return "Gradient"
    return "First-order"


def region_family(name: str) -> str:
    s = name.lower()
    if "mixed" in s or "t2w_adc" in s:
        return "Mixed"
    if "core_minus_ring" in s:
        return "Core–ring difference"
    if "core_ring_ratio" in s:
        return "Core/ring ratio"
    if s.startswith("ring_") or "_ring_" in s:
        return "Ring/context"
    if s.startswith("core_") or "_core_" in s:
        return "Core"
    return "Other"


def modality(name: str, stream: str) -> str:
    s = name.lower()
    if "mixed" in s or "t2w_adc" in s:
        return "Mixed"
    if s.endswith("_t2w") or "_t2w_" in s:
        return "T2W"
    if s.endswith("_adc") or "_adc_" in s:
        return "ADC"
    if s.endswith("_diff") or "_diff_" in s:
        return "D (difference)"
    if s.endswith("_hada") or "_hada_" in s:
        return "H (product)"
    return "Y-derived" if "fusion" in stream else "Other"


def final_family(name: str) -> str:
    s = name.lower()
    if "multiscale" in s:
        return "Multiscale agreement"
    if "cluster" in s:
        return "Cluster morphology"
    if "continuous" in s or any(x in s for x in ("centroid", "extent", "span", "axis")):
        return "Spatial/continuity"
    if "hotspot" in s or "heatmap" in s:
        return "Likelihood map/hotspot"
    if "count_ge" in s or "frac_ge" in s or "threshold" in s:
        return "Threshold burden"
    if "likelihood" in s:
        return "Likelihood statistics"
    if "n_patches" in s:
        return "Patch count"
    return "Other"


def feature_scale(name: str) -> str:
    m = re.match(r"s([123])_", name.lower())
    return "S" + m.group(1) if m else ("Multiscale" if "multiscale" in name.lower() else "Other")


def unwrap_extra_trees(model) -> list:
    """Return fitted tree ensembles from a pipeline/calibrator across sklearn versions."""
    final = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(final, "feature_importances_"):
        return [final]
    found = []
    for calibrated in getattr(final, "calibrated_classifiers_", []):
        est = getattr(calibrated, "estimator", None) or getattr(calibrated, "base_estimator", None)
        if est is not None and hasattr(est, "feature_importances_"):
            found.append(est)
    return found


def helper_analysis(root: Path, out: Path, top_n: int, formats: tuple[str, ...], dpi: int,
                    manifest: list[dict]) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "02_models_helper").glob("*.joblib")):
        package = joblib.load(path)
        features = list(package.get("feature_cols", []))
        ensembles = unwrap_extra_trees(package.get("model"))
        if not features or not ensembles:
            continue
        values = np.mean([np.asarray(e.feature_importances_) for e in ensembles], axis=0)
        scale = str(package.get("scale", {}).get("name", path.stem.split("_")[0]))
        task, stream = str(package.get("task")), str(package.get("feature_set"))
        for feature, value in zip(features, values):
            rows.append({"model": path.stem, "scale": scale.upper(), "task": task,
                         "stream": stream, "feature": feature, "importance": float(value),
                         "radiomic_family": radiomic_family(feature), "region": region_family(feature),
                         "modality": modality(feature, stream)})
        d = pd.DataFrame(rows)[lambda x: x.model.eq(path.stem)].nlargest(top_n, "importance")
        fig = hbar(d, "feature", "importance", f"Top helper features: {task} · {stream} · {scale.upper()}",
                   "Mean ExtraTrees importance", COLORS[0] if task == "cspca" else COLORS[1])
        save_fig(fig, out / "01_helper_native_importance" / f"top_{path.stem}", formats, dpi,
                 manifest, "helper", "Top native helper feature importance", str(path))

        ranked = np.sort(values)[::-1]
        fig, ax = plt.subplots(figsize=(5.8, 3.8))
        ax.plot(np.arange(1, len(ranked) + 1), np.cumsum(ranked), color=COLORS[0])
        ax.axhline(.80, ls="--", color=COLORS[2], lw=1); ax.axhline(.95, ls=":", color=COLORS[4], lw=1)
        ax.set(xlabel="Number of ranked features", ylabel="Cumulative importance",
               title=f"Importance concentration: {task} · {stream} · {scale.upper()}", ylim=(0, 1.02))
        save_fig(fig, out / "01_helper_native_importance" / f"cumulative_{path.stem}", formats, dpi,
                 manifest, "helper", "Cumulative native helper importance", str(path))

    all_imp = pd.DataFrame(rows)
    if all_imp.empty:
        return all_imp
    save_table(all_imp, out / "source_data" / "helper_native_importance.csv")

    # Aggregate scale-normalized model importances, keeping each model equally weighted.
    agg = (all_imp.groupby(["task", "stream", "feature", "radiomic_family", "region", "modality"], as_index=False)
           .agg(importance=("importance", "mean"), scale_sd=("importance", "std")))
    save_table(agg, out / "source_data" / "helper_importance_across_scales.csv")
    for (task, stream), d in agg.groupby(["task", "stream"]):
        top = d.nlargest(top_n, "importance")
        fig = hbar(top, "feature", "importance", f"Top features across scales: {task} · {stream}",
                   "Mean importance across S1–S3", COLORS[3] if stream == "fusion(dh)" else COLORS[0])
        save_fig(fig, out / "02_helper_grouped" / f"top_across_scales_{task}_{stream}", formats, dpi,
                 manifest, "helper", "Top helper features averaged across patch scales")
        for group, label in [("radiomic_family", "Radiomic family"), ("region", "Core/context family"),
                             ("modality", "Modality/representation")]:
            grouped_input = d
            if group == "radiomic_family":
                grouped_input = grouped_input[grouped_input.radiomic_family.ne("Mixed T2W–ADC")]
            elif group == "modality":
                grouped_input = grouped_input[grouped_input.modality.ne("Mixed")]
            g = grouped_input.groupby(group, as_index=False).importance.sum()
            g["importance"] /= g.importance.sum()
            fig = hbar(g, group, "importance", f"{label}: {task} · {stream}",
                       "Share of total importance", COLORS[1])
            save_fig(fig, out / "02_helper_grouped" / f"{group}_{task}_{stream}", formats, dpi,
                     manifest, "helper", f"Helper importance grouped by {label.lower()}")

    fam = all_imp.groupby(["radiomic_family", "task"], as_index=False).importance.sum()
    fam["normalized"] = fam.groupby("task").importance.transform(lambda x: x / x.sum())
    mat = fam.pivot(index="radiomic_family", columns="task", values="normalized").fillna(0)
    save_table(mat.reset_index(), out / "source_data" / "radiomic_family_by_task.csv")
    fig = heatmap(mat, "Radiomic family × helper task", "Normalized importance", annotate=True)
    save_fig(fig, out / "02_helper_grouped" / "radiomic_family_by_task", formats, dpi, manifest,
             "helper", "Normalized radiomic-family importance for csPCa and zone helpers")

    # Explicit cross-modality summary features are intentionally omitted here.
    # Renormalize the four remaining X/Y components to sum to one.
    fm_input = all_imp[
        all_imp.radiomic_family.ne("Mixed T2W–ADC") & all_imp.modality.ne("Mixed")
    ].copy()
    fm = fm_input.groupby(["radiomic_family", "modality"], as_index=False).importance.sum()
    fm["normalized"] = fm.importance / fm.importance.sum()
    mat = fm.pivot(index="radiomic_family", columns="modality", values="normalized").fillna(0)
    mat = mat.rename(columns={
        "T2W": "X–T2W", "ADC": "X–ADC",
        "D (difference)": "Y-Difference", "H (product)": "Y-Hadamard",
    })
    wanted = ["X–T2W", "X–ADC", "Y-Difference", "Y-Hadamard"]
    mat = mat.reindex(columns=[c for c in wanted if c in mat.columns])
    row_order = ["First-order", "Gradient", "GLCM texture"]
    mat = mat.reindex(index=[row for row in row_order if row in mat.index])
    fig = heatmap(
        mat, "", "Fraction of retained importance",
        annotate=True, vmin=0.0, vmax=0.20, cbar_ticks=[0.00, 0.05, 0.10, 0.15, 0.20],
        black_annotation_rows={1, 2}, annotation_fontsize=14,
        x_tick_rotation=0, x_axis_label="X / Y Feature Set",
        y_axis_label="Radiomic feature family", title_pad=14,
        axis_label_pad=12, colorbar_pad=0.05, colorbar_label_pad=12,
        annotation_decimals=3, annotation_white_above=0.10,
    )
    plot_ax, colorbar_ax = fig.axes[0], fig.axes[1]
    plot_ax.set_xticks(np.arange(-0.5, len(mat.columns), 1), minor=True)
    plot_ax.set_yticks(np.arange(-0.5, len(mat.index), 1), minor=True)
    plot_ax.grid(
        which="minor", axis="both", linestyle="--", linewidth=0.55,
        color="#3f4650", alpha=0.70,
    )
    plot_ax.tick_params(which="minor", bottom=False, left=False)
    plot_ax.xaxis.label.set_fontsize(13)
    plot_ax.yaxis.label.set_fontsize(13)
    plot_ax.tick_params(axis="x", labelsize=11)
    plot_ax.tick_params(axis="y", labelsize=12)
    colorbar_ax.yaxis.label.set_fontsize(13)
    colorbar_ax.tick_params(axis="y", labelsize=13)
    save_fig(fig, out / "02_helper_grouped" / "radiomics_family", formats, dpi, manifest,
             "helper", "Radiomic feature-family by modality/representation")

    component_names = {
        "T2W": "X–T2W", "ADC": "X–ADC",
        "D (difference)": "Y-Difference", "H (product)": "Y-Hadamard",
    }
    component_order = ["X–T2W", "X–ADC", "Y-Difference", "Y-Hadamard"]

    def grouped_component_matrix(data: pd.DataFrame, row_field: str,
                                 row_order: list[str]) -> pd.DataFrame:
        retained = data[
            data[row_field].isin(row_order) & data.modality.isin(component_names)
        ]
        grouped = retained.groupby([row_field, "modality"], as_index=False).importance.sum()
        grouped["normalized"] = grouped.importance / grouped.importance.sum()
        matrix = grouped.pivot(index=row_field, columns="modality", values="normalized").fillna(0)
        matrix = matrix.rename(columns=component_names)
        matrix = matrix.reindex(index=row_order, columns=component_order, fill_value=0)
        return matrix.rename(index={
            "Ring/context": "Ring",
            "Core/ring ratio": "Core/ring\nratio",
            "Core–ring difference": "Core–ring\ndifference",
        })

    def add_cell_boundaries(ax, matrix: pd.DataFrame) -> None:
        ax.grid(False, which="major")
        ax.set_xticks(np.arange(-0.5, len(matrix.columns), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(matrix.index), 1), minor=True)
        ax.grid(which="minor", axis="both", linestyle="--", linewidth=0.55,
                color="#3f4650", alpha=0.70)
        ax.tick_params(which="minor", bottom=False, left=False)

    def two_task_panels(row_field: str, row_order: list[str], vmax: float,
                        output_name: str, description: str,
                        annotation_white_above: float) -> None:
        task_items = [
            ("cspca", "(a) csPCa Helper Models"),
            ("zone", "(b) Zone Helper Models"),
        ]
        matrices = [
            grouped_component_matrix(all_imp[all_imp.task.eq(task)], row_field, row_order)
            for task, _ in task_items
        ]
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), sharey=True)
        image = None
        for ax, matrix, (_, panel_title) in zip(axes, matrices, task_items):
            image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="YlGnBu",
                              vmin=0.0, vmax=vmax)
            ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=0, ha="center")
            ax.set_yticks(range(len(matrix.index)), matrix.index)
            ax.set_xlabel("X / Y Feature Set", fontsize=14, labelpad=11)
            ax.tick_params(axis="x", labelsize=11, pad=6)
            ax.tick_params(axis="y", labelsize=12, pad=6)
            add_cell_boundaries(ax, matrix)
            ax.text(0.5, -0.245, panel_title, transform=ax.transAxes,
                    ha="center", va="top", fontsize=14, fontweight="normal")
            values = matrix.to_numpy(dtype=float)
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center",
                            fontsize=14,
                            color="white" if values[i, j] > annotation_white_above else "black")
        axes[0].set_ylabel("Radiomic feature family" if row_field == "radiomic_family"
                           else "Core and Ring feature group", fontsize=14, labelpad=12)
        axes[1].tick_params(axis="y", labelleft=False)
        ticks = np.arange(0.0, vmax + 0.001, 0.05)
        fig.subplots_adjust(left=0.13, right=0.855, bottom=0.27, top=0.95, wspace=0.10)
        right_panel = axes[1].get_position()
        colorbar_ax = fig.add_axes([0.88, right_panel.y0, 0.018, right_panel.height])
        colorbar = fig.colorbar(image, cax=colorbar_ax, ticks=ticks)
        colorbar.ax.set_yticklabels([f"{value:.2f}" for value in ticks])
        colorbar.set_label("Fraction of retained importance", fontsize=14, labelpad=12)
        colorbar.ax.tick_params(labelsize=13, pad=5)
        save_fig(fig, out / "02_helper_grouped" / output_name, formats, dpi, manifest,
                 "helper", description)

    # Task-specific counterpart of the pooled radiomic-family heatmap.
    two_task_panels(
        "radiomic_family", ["First-order", "Gradient", "GLCM texture"], 0.25,
        "radiomics_family_by_task",
        "Radiomic family by X/Y component, separately for csPCa and zone helpers",
        annotation_white_above=0.15,
    )

    # Core/context decomposition, excluding explicit mixed features.
    region_order = ["Core", "Ring/context", "Core–ring difference", "Core/ring ratio"]
    region_mat = grouped_component_matrix(all_imp, "region", region_order)
    fig = heatmap(
        region_mat, "", "Fraction of retained importance", annotate=True,
        vmin=0.0, vmax=0.15, cbar_ticks=[0.00, 0.05, 0.10, 0.15],
        annotation_fontsize=14, x_tick_rotation=0, x_axis_label="X / Y Feature Set",
        y_axis_label="Core and Ring feature group", axis_label_pad=12,
        colorbar_pad=0.05, colorbar_label_pad=12,
        annotation_decimals=3, annotation_white_above=0.10,
    )
    plot_ax, colorbar_ax = fig.axes[0], fig.axes[1]
    add_cell_boundaries(plot_ax, region_mat)
    plot_ax.xaxis.label.set_fontsize(13); plot_ax.yaxis.label.set_fontsize(13)
    plot_ax.tick_params(axis="x", labelsize=11)
    plot_ax.tick_params(axis="y", labelsize=12)
    colorbar_ax.yaxis.label.set_fontsize(13); colorbar_ax.tick_params(axis="y", labelsize=13)
    save_fig(fig, out / "02_helper_grouped" / "region_group", formats, dpi, manifest,
             "helper", "Core/context feature group by X/Y component")

    # Pooled radiomic-family and core/ring summaries as a single journal panel.
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    pooled_panels = [
        (mat, "Radiomic feature family", "(a) Radiomic Feature Family Importance"),
        (region_mat, "Core and Ring feature group", "(b) Core and Ring Feature Group"),
    ]
    image = None
    for ax, matrix, y_label, panel_caption in [
        (axes[i], *panel) for i, panel in enumerate(pooled_panels)
    ]:
        values = matrix.to_numpy(dtype=float)
        image = ax.imshow(values, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=0.20)
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=0, ha="center")
        ax.set_yticks(range(len(matrix.index)), matrix.index)
        ax.tick_params(axis="x", labelsize=11, pad=6)
        ax.tick_params(axis="y", labelsize=12, pad=6)
        add_cell_boundaries(ax, matrix)
        ax.text(0.5, -0.16, panel_caption, transform=ax.transAxes,
                ha="center", va="top", fontsize=14, fontweight="normal")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center",
                        fontsize=14, color="white" if values[i, j] > 0.11 else "black")
    fig.subplots_adjust(left=0.12, right=0.855, bottom=0.22, top=0.95, wspace=0.30)
    right_panel = axes[1].get_position()
    colorbar_ax = fig.add_axes([0.88, right_panel.y0, 0.018, right_panel.height])
    ticks = [0.00, 0.05, 0.10, 0.15, 0.20]
    colorbar = fig.colorbar(image, cax=colorbar_ax, ticks=ticks)
    colorbar.ax.set_yticklabels([f"{value:.2f}" for value in ticks])
    colorbar.set_label("Fraction of retained importance", fontsize=14, labelpad=12)
    colorbar.ax.tick_params(labelsize=13, pad=5)
    save_fig(
        fig, out / "02_helper_grouped" / "radiomics_family_and_region_group",
        formats, dpi, manifest, "helper",
        "Pooled radiomic-family and core/ring importance by X/Y component",
    )

    two_task_panels(
        "region", region_order, 0.15, "region_group_by_task",
        "Core/context feature group by X/Y component, separately for csPCa and zone helpers",
        annotation_white_above=0.10,
    )
    return all_imp


def load_selection(root: Path) -> pd.DataFrame:
    parts = []
    for p in sorted((root / "06_results").glob("random_seed*/feature--*/results_cs_*.xlsx")):
        try:
            d = pd.read_excel(p, sheet_name="selected_features")
            d["workbook"] = str(p)
            parts.append(d)
        except Exception:
            pass
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def final_selection_analysis(root: Path, out: Path, selection: pd.DataFrame, top_n: int,
                             formats: tuple[str, ...], dpi: int, manifest: list[dict]) -> list[str]:
    if selection.empty:
        return []
    selection["stream"] = selection["file"].astype(str).str.replace("feature--", "", regex=False)
    n_folds = max(1, selection.outer_fold.nunique())
    selection["final_family"] = selection.feature.map(final_family)
    selection["scale_group"] = selection.feature.map(feature_scale)
    save_table(selection, out / "source_data" / "final_selected_features_by_fold.csv")
    agg = (selection.groupby(["stream", "feature", "final_family", "scale_group"], as_index=False)
           .agg(folds_selected=("outer_fold", "nunique"), mean_rank=("rank", "mean"),
                mean_score=("score", "mean")))
    agg["selection_frequency_pct"] = 100 * agg.folds_selected / n_folds
    save_table(agg, out / "source_data" / "final_selection_frequency.csv")

    for stream, d in agg.groupby("stream"):
        top = d.sort_values(["selection_frequency_pct", "mean_score"], ascending=False).head(top_n)
        fig = hbar(top, "feature", "selection_frequency_pct",
                   f"Final csPCa feature stability: {clean(stream)}", "% outer folds selected",
                   COLORS[3] if "fusion" in stream else COLORS[0])
        save_fig(fig, out / "03_final_selection" / f"selection_frequency_{stream}", formats, dpi,
                 manifest, "final selection", "Outer-fold feature-selection frequency")

        names = top.feature.tolist()
        binary = (selection[selection.stream.eq(stream) & selection.feature.isin(names)]
                  .assign(selected=1).pivot_table(index="feature", columns="outer_fold", values="selected",
                                                  aggfunc="max", fill_value=0).reindex(names))
        fig = heatmap(binary, f"Selected-feature map: {clean(stream)}", "Selected (1/0)", "Blues", True)
        save_fig(fig, out / "03_final_selection" / f"binary_heatmap_{stream}", formats, dpi,
                 manifest, "final selection", "Binary selected-feature heatmap across outer folds")

        ranks = selection[selection.stream.eq(stream) & selection.feature.isin(names)].pivot_table(
            index="feature", columns="outer_fold", values="rank", aggfunc="mean").reindex(names)
        ranks = ranks.fillna(selection.selected_k.max() + 2)
        fig = heatmap(ranks, f"Feature-rank stability: {clean(stream)}", "Rank (lower is better)", "viridis_r", True)
        save_fig(fig, out / "03_final_selection" / f"rank_heatmap_{stream}", formats, dpi,
                 manifest, "final selection", "Selected-feature rank stability across outer folds")

        for group, title in [("final_family", "Final feature group"), ("scale_group", "Patch scale")]:
            g = d.groupby(group, as_index=False).mean_score.sum().sort_values("mean_score")
            fig = hbar(g, group, "mean_score", f"{title} contribution: {clean(stream)}",
                       "Summed mean selection score", COLORS[1])
            save_fig(fig, out / "03_final_selection" / f"{group}_{stream}", formats, dpi,
                     manifest, "final selection", f"Selected final features grouped by {title.lower()}")
    return agg.sort_values(["selection_frequency_pct", "mean_score"], ascending=False).feature.drop_duplicates().tolist()


def load_summary(root: Path) -> dict[str, pd.DataFrame]:
    result = {}
    for p in sorted((root / "05_summary_features").glob("feature--*.csv")):
        result[p.stem.replace("feature--", "")] = pd.read_csv(p, dtype={"case_id": str})
    return result


def correlation_and_distributions(out: Path, summaries: dict[str, pd.DataFrame], selection: pd.DataFrame,
                                  top_n: int, formats: tuple[str, ...], dpi: int,
                                  manifest: list[dict]) -> None:
    for stream, df in summaries.items():
        selected = selection[selection.file.astype(str).str.contains(re.escape(stream), regex=True)] if not selection.empty else pd.DataFrame()
        names = (selected.groupby("feature").outer_fold.nunique().sort_values(ascending=False).head(min(20, top_n)).index.tolist()
                 if not selected.empty else [])
        names = [x for x in names if x in df.columns]
        if len(names) >= 2:
            corr = df[names].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
            fig = heatmap(corr, f"Selected-feature correlation: {clean(stream)}", "Spearman ρ", "coolwarm")
            save_fig(fig, out / "04_final_distributions" / f"correlation_{stream}", formats, dpi,
                     manifest, "final features", "Spearman correlation among selected final features")
            save_table(corr.reset_index(names="feature"), out / "source_data" / f"correlation_{stream}.csv")

        for feature in names[:6]:
            x = pd.to_numeric(df[feature], errors="coerce")
            y = df.clin_sig.astype(str).str.lower().isin(["true", "1", "yes"])
            groups = [x[~y].dropna().to_numpy(), x[y].dropna().to_numpy()]
            if min(map(len, groups), default=0) < 2:
                continue
            fig, ax = plt.subplots(figsize=(4.8, 3.8))
            parts = ax.violinplot(groups, [0, 1], showmeans=False, showmedians=True)
            for body, color in zip(parts["bodies"], [COLORS[5], COLORS[4]]):
                body.set_facecolor(color); body.set_alpha(.65)
            ax.boxplot(groups, positions=[0, 1], widths=.18, showfliers=False,
                       medianprops={"color": "black"}, boxprops={"color": "black"})
            ax.set_xticks([0, 1], ["non-csPCa", "csPCa"])
            ax.set(ylabel=clean(feature, 45), title=f"Selected feature by class · {clean(stream)}")
            save_fig(fig, out / "04_final_distributions" / f"class_{stream}_{safe(feature)}", formats, dpi,
                     manifest, "final features", "Distribution of a selected final feature by csPCa class")


def safe(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")[:120]


def detection_analysis(root: Path, out: Path, summaries: dict[str, pd.DataFrame], formats: tuple[str, ...],
                       dpi: int, manifest: list[dict], max_points: int) -> None:
    detections = {}
    for p in sorted((root / "04_detection_by_helper").glob("feature--*.csv")):
        stream = p.stem.replace("feature--", "")
        d = pd.read_csv(p, dtype={"case_id": str})
        labels = summaries.get(stream, next(iter(summaries.values()), pd.DataFrame()))
        keep = [c for c in ("case_id", "clin_sig", "binary") if c in labels.columns]
        d = d.merge(labels[keep].drop_duplicates("case_id"), on="case_id", how="left")
        detections[stream] = d

        for score in ["csPCa_likelihood", "PZ_likelihood", "TZ_likelihood"]:
            if score not in d:
                continue
            # Equal patient weighting: one summary value per patient and scale.
            patient = d.groupby(["case_id", "scale", "clin_sig", "binary"], dropna=False)[score].agg(["mean", "max"]).reset_index()
            patient["cs"] = patient.clin_sig.astype(str).str.lower().isin(["true", "1", "yes"])
            for stat in ("mean", "max"):
                groups = [patient.loc[~patient.cs, stat].dropna(), patient.loc[patient.cs, stat].dropna()]
                if min(map(len, groups), default=0) < 2:
                    continue
                fig, ax = plt.subplots(figsize=(5.0, 3.8))
                parts = ax.violinplot(groups, [0, 1], showmedians=True)
                for b, color in zip(parts["bodies"], [COLORS[5], COLORS[4]]): b.set_facecolor(color); b.set_alpha(.7)
                ax.boxplot(groups, positions=[0, 1], widths=.18, showfliers=False)
                ax.set_xticks([0, 1], ["non-csPCa", "csPCa"])
                ax.set(ylabel=f"Patient {stat} likelihood", title=f"{clean(score)} by csPCa · {clean(stream)}")
                save_fig(fig, out / "05_likelihood" / f"violin_{stream}_{score}_{stat}", formats, dpi,
                         manifest, "likelihood", "Patient-weighted helper likelihood distribution by csPCa")

        # Patch-scale performance using patient maximum csPCa response.
        if "csPCa_likelihood" in d and "clin_sig" in d:
            pmax = d.groupby(["case_id", "scale", "clin_sig"], dropna=False).csPCa_likelihood.max().reset_index()
            pmax["y"] = pmax.clin_sig.astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
            aucs = []
            for scale, q in pmax.groupby("scale"):
                if q.y.nunique() == 2:
                    aucs.append({"scale": str(scale).upper(), "auc": roc_auc_score(q.y, q.csPCa_likelihood)})
            if aucs:
                ad = pd.DataFrame(aucs)
                fig = hbar(ad, "scale", "auc", f"Scale-specific patient AUC · {clean(stream)}",
                           "ROC AUC from maximum helper likelihood", COLORS[2], (5.0, 3.4))
                save_fig(fig, out / "05_likelihood" / f"scale_auc_{stream}", formats, dpi,
                         manifest, "likelihood", "Patient-level discrimination by patch scale")

    # X versus Y agreement and complementary helper scatter plots.
    if {"concat", "fusion(dh)"}.issubset(detections):
        keys = ["case_id", "scale", "center_z", "center_y", "center_x"]
        a, b = detections["concat"], detections["fusion(dh)"]
        cols = [c for c in ("clin_sig", "binary") if c in a.columns]
        for score in ("csPCa_likelihood", "PZ_likelihood", "TZ_likelihood"):
            merged = a[keys + [score] + cols].merge(b[keys + [score]], on=keys, suffixes=("_X", "_Y"))
            if len(merged) > max_points:
                merged = merged.sample(max_points, random_state=42)
            fig, ax = plt.subplots(figsize=(4.7, 4.2))
            if "clin_sig" in merged:
                cs = merged.clin_sig.astype(str).str.lower().isin(["true", "1", "yes"])
                ax.scatter(merged.loc[~cs, score + "_X"], merged.loc[~cs, score + "_Y"], s=8, alpha=.22,
                           color=COLORS[5], label="non-csPCa")
                ax.scatter(merged.loc[cs, score + "_X"], merged.loc[cs, score + "_Y"], s=8, alpha=.25,
                           color=COLORS[4], label="csPCa")
                ax.legend(frameon=False)
            else:
                ax.scatter(merged[score + "_X"], merged[score + "_Y"], s=8, alpha=.25)
            ax.plot([0, 1], [0, 1], "--", color="black", lw=1)
            rho = merged[[score + "_X", score + "_Y"]].corr(method="spearman").iloc[0, 1]
            ax.set(xlabel="X likelihood", ylabel="Y likelihood", xlim=(0, 1), ylim=(0, 1),
                   title=f"X–Y agreement: {clean(score)} (ρ={rho:.2f})")
            save_fig(fig, out / "05_likelihood" / f"agreement_X_Y_{score}", formats, dpi,
                     manifest, "likelihood", "Patch-level X versus Y helper-likelihood agreement")

        # Within-stream separation of csPCa and zone evidence.
        for stream, d in detections.items():
            q = d.sample(min(len(d), max_points), random_state=42)
            fig, ax = plt.subplots(figsize=(5.0, 4.1))
            zone = q.binary.astype(str).str.upper() if "binary" in q else pd.Series("NA", index=q.index)
            for value, color in [("PZ", COLORS[0]), ("TZ", COLORS[2])]:
                m = zone.eq(value)
                ax.scatter(q.loc[m, "csPCa_likelihood"], q.loc[m, "TZ_likelihood"], s=8, alpha=.25,
                           label=value, color=color)
            ax.set(xlabel="csPCa likelihood", ylabel="TZ likelihood", title=f"Helper evidence plane · {clean(stream)}")
            ax.legend(frameon=False)
            save_fig(fig, out / "05_likelihood" / f"helper_scatter_{stream}", formats, dpi,
                     manifest, "likelihood", "Joint csPCa and zone helper likelihoods")


def prediction_figures(root: Path, out: Path, formats: tuple[str, ...], dpi: int,
                       manifest: list[dict]) -> None:
    paths = list((root / "06_results").glob("random_seed*/final_stacking.xlsx"))
    curves = []
    if paths:
        try:
            cs = pd.read_excel(paths[0], sheet_name="meta_predictions")
            curves.append(("csPCa final stack", cs.y_true.to_numpy(), cs.y_score.to_numpy(), COLORS[0]))
        except Exception:
            pass
    paths = list((root / "06_results").glob("random_seed*/maxpool_zone.xlsx"))
    if paths:
        try:
            z = pd.read_excel(paths[0], sheet_name="predictions")
            curves.append(("Zone MIL head", z.y_true.to_numpy(), z.y_score.to_numpy(), COLORS[2]))
        except Exception:
            pass
    if not curves:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for label, y, score, color in curves:
        fpr, tpr, _ = roc_curve(y, score); precision, recall, _ = precision_recall_curve(y, score)
        ax1.plot(fpr, tpr, color=color, label=f"{label} (AUC {roc_auc_score(y,score):.3f})")
        ax2.plot(recall, precision, color=color, label=f"{label} (AP {average_precision_score(y,score):.3f})")
    ax1.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax1.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Outer-fold ROC curves")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Outer-fold precision–recall curves")
    for ax in (ax1, ax2): ax.legend(frameon=False)
    save_fig(fig, out / "06_prediction_context" / "roc_pr", formats, dpi, manifest,
             "performance", "Pooled outer-fold ROC and precision–recall curves")

    fig, axes = plt.subplots(1, len(curves), figsize=(4.5 * len(curves), 3.7), squeeze=False)
    reliability_rows = []
    for ax, (label, y, score, color) in zip(axes[0], curves):
        frac, mean = calibration_curve(y, score, n_bins=8, strategy="quantile")
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1); ax.plot(mean, frac, "o-", color=color)
        ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction", title=label)
        reliability_rows.extend({"model": label, "mean_probability": a, "observed_fraction": b}
                                for a, b in zip(mean, frac))
    save_table(pd.DataFrame(reliability_rows), out / "source_data" / "reliability.csv")
    save_fig(fig, out / "06_prediction_context" / "reliability", formats, dpi, manifest,
             "performance", "Outer-fold reliability diagrams")


def zone_salience(root: Path, out: Path, formats: tuple[str, ...], dpi: int,
                  manifest: list[dict]) -> None:
    models = list((root / "07_final_model").glob("random_seed*/maxpool_zone.joblib"))
    if not models:
        return
    package = joblib.load(models[0])
    rows = []
    for i, member in enumerate(package.get("members", []), 1):
        sd = member["state_dict"]
        w1 = np.abs(np.asarray(sd["encoder.0.weight"])); w2 = np.abs(np.asarray(sd["encoder.3.weight"]))
        w3 = np.abs(np.asarray(sd["classifier.weight"])).reshape(-1)
        sal = (w3 @ w2 @ w1)
        sal = sal / sal.sum()
        rows.extend({"member": i, "input": name, "salience": float(value)} for name, value in zip(ZONE_INPUT_NAMES, sal))
    d = pd.DataFrame(rows)
    agg = d.groupby("input", as_index=False).agg(salience=("salience", "mean"), sd=("salience", "std"))
    save_table(d, out / "source_data" / "zone_path_weight_salience.csv")
    fig = hbar(agg, "input", "salience", "Zone MIL individual-input salience",
               "Mean normalized absolute path-weight product", COLORS[2], (7.0, 5.2))
    save_fig(fig, out / "07_zone_head" / "individual_input_salience", formats, dpi, manifest,
             "zone", "Structural path-weight salience of the 16 zone-head inputs", str(models[0]))
    def zg(name):
        if name.startswith("X:"): return "X helper responses"
        if name.startswith("Y:"): return "Y helper responses"
        if "coordinate" in name: return "Spatial coordinates"
        return "Scale encoding"
    d["group"] = d.input.map(zg)
    g = d.groupby(["member", "group"], as_index=False).salience.sum().groupby("group", as_index=False).salience.mean()
    fig = hbar(g, "group", "salience", "Zone MIL grouped input salience",
               "Mean normalized absolute path-weight product", COLORS[1], (6.0, 3.6))
    save_fig(fig, out / "07_zone_head" / "grouped_input_salience", formats, dpi, manifest,
             "zone", "Zone-head structural salience grouped into streams, coordinates, and scale")


def surrogate_analysis(root: Path, out: Path, summaries: dict[str, pd.DataFrame], selection: pd.DataFrame,
                       top_n: int, formats: tuple[str, ...], dpi: int, manifest: list[dict]) -> None:
    """Held-out permutation importance using the exact saved outer-fold assignment."""
    stack_paths = list((root / "06_results").glob("random_seed*/final_stacking.xlsx"))
    if not stack_paths or selection.empty:
        return
    folds = pd.read_excel(stack_paths[0], sheet_name="meta_predictions")[["case_id", "outer_fold", "y_true"]].drop_duplicates()
    rows, count_rows = [], []
    for stream, df in summaries.items():
        sel = selection[selection.file.astype(str).str.contains(re.escape(stream), regex=True)]
        ranked = (sel.groupby("feature").agg(freq=("outer_fold", "nunique"), score=("score", "mean"))
                  .sort_values(["freq", "score"], ascending=False).index.tolist())
        features = [x for x in ranked[:max(40, top_n)] if x in df.columns]
        if len(features) < 2:
            continue
        data = folds.merge(df[["case_id"] + features], on="case_id", how="inner")
        fold_scores = defaultdict(list)
        for fold in sorted(data.outer_fold.unique()):
            train, test = data[data.outer_fold.ne(fold)], data[data.outer_fold.eq(fold)]
            if train.y_true.nunique() < 2 or test.y_true.nunique() < 2:
                continue
            model = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(
                n_estimators=500, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1))
            model.fit(train[features], train.y_true)
            result = permutation_importance(model, test[features], test.y_true, scoring="roc_auc",
                                            n_repeats=12, random_state=100 + int(fold), n_jobs=-1)
            for feature, mean, sd in zip(features, result.importances_mean, result.importances_std):
                rows.append({"stream": stream, "outer_fold": fold, "feature": feature,
                             "auc_drop": mean, "repeat_sd": sd, "family": final_family(feature)})
            native = model[-1].feature_importances_
            for k in sorted(set([5, 10, 15, 20, 30, min(40, len(features))])):
                if k > len(features): continue
                chosen = [features[i] for i in np.argsort(native)[::-1][:k]]
                m2 = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(
                    n_estimators=350, min_samples_leaf=3, class_weight="balanced", random_state=43, n_jobs=-1))
                m2.fit(train[chosen], train.y_true)
                fold_scores[k].append(roc_auc_score(test.y_true, m2.predict_proba(test[chosen])[:, 1]))
        for k, vals in fold_scores.items():
            count_rows.append({"stream": stream, "n_features": k, "mean_auc": np.mean(vals), "sd_auc": np.std(vals)})

    perm = pd.DataFrame(rows)
    if perm.empty:
        return
    save_table(perm, out / "source_data" / "surrogate_outer_fold_permutation.csv")
    for stream, d in perm.groupby("stream"):
        agg = d.groupby("feature", as_index=False).agg(auc_drop=("auc_drop", "mean"), fold_sd=("auc_drop", "std"))
        fig = hbar(agg.nlargest(top_n, "auc_drop"), "feature", "auc_drop",
                   f"Held-out permutation importance · {clean(stream)}",
                   "Mean decrease in outer-fold AUC (surrogate)", COLORS[4])
        save_fig(fig, out / "08_surrogate_permutation" / f"individual_{stream}", formats, dpi, manifest,
                 "surrogate", "Held-out permutation importance from a cross-validated ExtraTrees surrogate")
        fam = d.groupby(["outer_fold", "family"], as_index=False).auc_drop.sum().groupby("family", as_index=False).auc_drop.mean()
        fig = hbar(fam, "family", "auc_drop", f"Grouped held-out permutation · {clean(stream)}",
                   "Summed mean decrease in AUC (surrogate)", COLORS[1])
        save_fig(fig, out / "08_surrogate_permutation" / f"grouped_{stream}", formats, dpi, manifest,
                 "surrogate", "Grouped held-out permutation importance from a cross-validated surrogate")
    counts = pd.DataFrame(count_rows)
    if not counts.empty:
        save_table(counts, out / "source_data" / "surrogate_feature_count_auc.csv")
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        for i, (stream, d) in enumerate(counts.groupby("stream")):
            d = d.sort_values("n_features")
            ax.errorbar(d.n_features, d.mean_auc, yerr=d.sd_auc, marker="o", capsize=3,
                        color=COLORS[i], label=clean(stream))
        ax.set(xlabel="Number of ranked features", ylabel="Outer-fold ROC AUC",
               title="Representation compactness (ExtraTrees surrogate)")
        ax.legend(frameon=False)
        save_fig(fig, out / "08_surrogate_permutation" / "number_features_vs_auc", formats, dpi,
                 manifest, "surrogate", "Held-out AUC versus number of surrogate-ranked final features")


def ablation_plot(out: Path, formats: tuple[str, ...], dpi: int, manifest: list[dict]) -> None:
    book = REPO_ROOT / "Output" / "x_ablation" / "feature_workbooks.xlsx"
    if not book.exists():
        return
    try:
        xls = pd.ExcelFile(book)
        for sheet in xls.sheet_names:
            d = pd.read_excel(book, sheet_name=sheet)
            # Parse the first AUC-looking column into mean values.
            metric = next((c for c in d.columns if str(c).lower() == "auc"), None)
            label = next((c for c in d.columns if str(c).lower() in {"feature", "representation", "input", "stream"}), d.columns[0])
            if metric is None: continue
            values = pd.to_numeric(d[metric].astype(str).str.split("±").str[0].str.strip(), errors="coerce")
            q = pd.DataFrame({"representation": d[label].astype(str), "auc": values}).dropna()
            if q.empty: continue
            fig = hbar(q, "representation", "auc", f"Representation ablation · {clean(sheet)}", "Mean outer-fold AUC", COLORS[3])
            save_fig(fig, out / "09_ablation" / f"representation_{safe(sheet)}", formats, dpi, manifest,
                     "ablation", "Existing X/Y/modality representation ablation", str(book))
    except Exception:
        return


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="A_Patch output directory")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--top-n", type=int, default=20)
    p.add_argument("--dpi", type=int, default=600, help=argparse.SUPPRESS)
    p.add_argument("--formats", default="png", help=argparse.SUPPRESS)
    p.add_argument("--max-scatter-points", type=int, default=12000)
    p.add_argument("--skip-surrogate", action="store_true", help="Skip the slower held-out surrogate analysis")
    return p.parse_args()


def main() -> int:
    args = parse_args(); style()
    root, out = args.input.resolve(), args.output.resolve()
    formats = ("png",)
    args.dpi = 600
    if not root.exists():
        raise FileNotFoundError(f"A_Patch output not found: {root}")
    out.mkdir(parents=True, exist_ok=True)
    manifest, errors = [], []

    def run(name, fn):
        print(f"[FEATURE ANALYSIS] {name}", flush=True)
        try:
            return fn()
        except Exception as exc:
            errors.append({"section": name, "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"[FEATURE ANALYSIS] WARNING {name}: {exc}", flush=True)
            return None

    run("helper native and grouped importance",
        lambda: helper_analysis(root, out, args.top_n, formats, args.dpi, manifest))
    selection = run("load nested-CV selections", lambda: load_selection(root))
    if selection is None: selection = pd.DataFrame()
    run("final selection stability",
        lambda: final_selection_analysis(root, out, selection, args.top_n, formats, args.dpi, manifest))
    summaries = run("load patient summary features", lambda: load_summary(root)) or {}
    run("final correlation and distributions",
        lambda: correlation_and_distributions(out, summaries, selection, args.top_n, formats, args.dpi, manifest))
    run("helper likelihood distributions and agreement",
        lambda: detection_analysis(root, out, summaries, formats, args.dpi, manifest, args.max_scatter_points))
    run("prediction context", lambda: prediction_figures(root, out, formats, args.dpi, manifest))
    run("zone MIL input salience", lambda: zone_salience(root, out, formats, args.dpi, manifest))
    if not args.skip_surrogate:
        run("outer-fold ExtraTrees surrogate", lambda: surrogate_analysis(
            root, out, summaries, selection, args.top_n, formats, args.dpi, manifest))
    run("existing representation ablations", lambda: ablation_plot(out, formats, args.dpi, manifest))

    print(f"[FEATURE ANALYSIS] complete: {len(manifest)} figure concepts, {len(errors)} skipped sections -> {out}")
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
