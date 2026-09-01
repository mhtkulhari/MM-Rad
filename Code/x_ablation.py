# nohup /home/mht/miniconda3/envs/mht/bin/python -u "Code/x_ablation.py" > "logs/Code_$(date +%Y%m%d_%H%M%S)_x_ablation.log" 2>&1 &

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

import all_config as cfg
from all_config import A_PATCH_DIR, OUTPUT_ROOT


SEED = 42
FEATURE_ROWS: tuple[tuple[str, str], ...] = (
    ("T2W", "feature--t2w"),
    ("ADC", "feature--adc"),
    ("X: T2W + ADC", "feature--concat"),
    ("D: T2W - ADC", "feature--diff"),
    ("H: T2W dot ADC", "feature--hada"),
    ("Y: D + H", "feature--fusion(dh)"),
)
METRICS = ("auc", "ap", "balanced_acc", "f1", "accuracy", "sensitivity", "specificity")

# Current saved X+Y approach used only for the Final row.
CURRENT_RESULTS_DIR = A_PATCH_DIR / "06_results" / f"random_seed{SEED}"
OUTPUT_PATH = OUTPUT_ROOT / "x_ablation" / "feature_workbooks.xlsx"
ABLATION_DIR = OUTPUT_ROOT / "x_ablation"
CACHE_DIR = ABLATION_DIR / "cache"
# The first X/Y ablation run stored its final workbooks here. They are copied
# once into the direct per-stream folders below, then reused without rerunning.
LEGACY_RESULT_DIR = CACHE_DIR

# Keep every generated intermediate in the existing x_ablation cache, mirroring
# the standard A_Patch directory names. Only final per-stream workbooks belong
# directly under Output/x_ablation/<stream>/.
HELPER_MODEL_DIR = CACHE_DIR / "02_models_helper"
DETECTION_DIR = CACHE_DIR / "04_detection_by_helper"
WORKBOOK_DIR = CACHE_DIR / "05_summary_features"
ML_RESULT_DIR = CACHE_DIR / "06_results" / f"random_seed{SEED}"
CURRENT_WORKBOOK_DIR = A_PATCH_DIR / "05_summary_features"
NEW_FEATURE_SETS = ("t2w", "adc", "diff", "hada")


def _fmt_saved(value: object) -> str:
    text = str(value).strip().replace("+/-", "±")
    parts = [part.strip() for part in text.split("±", maxsplit=1)]
    mean = float(parts[0])
    std = float(parts[1]) if len(parts) == 2 else 0.0
    return f"{mean:.3f} ± {std:.3f}"


def _final_xy(metric: str) -> dict[str, str]:
    sources = {
        "csPCa": (CURRENT_RESULTS_DIR / "final_stacking.xlsx", "cs"),
        "Zone": (CURRENT_RESULTS_DIR / "maxpool_zone.xlsx", "zone"),
    }
    values: dict[str, str] = {}
    for label, (path, task) in sources.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing current X+Y result: {path}")
        df = pd.read_excel(path, sheet_name="mean_outer")
        metric_col = "bal_acc" if metric == "balanced_acc" and "bal_acc" in df.columns else metric
        task_rows = df[df["task"].astype(str).str.lower().eq(task)]
        if task_rows.empty or metric_col not in task_rows.columns:
            raise ValueError(f"Missing task={task!r} or metric={metric!r} in {path}:mean_outer")
        values[label] = _fmt_saved(task_rows.iloc[0][metric_col])
    return values


def _single_stream_paths(feature_set: str) -> tuple[Path, Path]:
    return (
        ABLATION_DIR / feature_set / "final_stacking.xlsx",
        ABLATION_DIR / feature_set / "maxpool_zone.xlsx",
    )


def _reuse_legacy_xy_results(feature_set: str) -> None:
    """Keep the completed X/Y run when upgrading from the old cache layout."""
    if feature_set not in {"concat", "fusion(dh)"}:
        return
    destinations = _single_stream_paths(feature_set)
    sources = (
        LEGACY_RESULT_DIR / feature_set / "final_stacking.xlsx",
        LEGACY_RESULT_DIR / feature_set / "maxpool_zone.xlsx",
    )
    for source, destination in zip(sources, destinations):
        if not destination.exists() and source.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            print(f"[ABLATION] reused completed result: {destination}")


def _configure_ablation_helpers() -> None:
    """Scope the four new streams to the standard-named x_ablation cache."""
    import b_patch

    feature_files = tuple(f"feature--{feature_set}.csv" for feature_set in NEW_FEATURE_SETS)
    feature_map = dict(zip(NEW_FEATURE_SETS, feature_files))
    reverse_map = dict(zip(feature_files, NEW_FEATURE_SETS))

    b_patch.PATCH_FEATURE_SETS = NEW_FEATURE_SETS
    b_patch.FEATURE_FILES = feature_files
    b_patch.PATCH_FEATURE_FILE_MAP = feature_map
    b_patch.PATCH_FEATURE_SET_BY_FILE = reverse_map
    b_patch.PATCH_HELPER_MODEL_DIR = HELPER_MODEL_DIR
    b_patch.PATCH_INFERENCE_RAW_PRED_DIR = DETECTION_DIR
    b_patch.PATCH_ONLY_WORKBOOK_DIR = WORKBOOK_DIR
    b_patch._MODEL_CACHE.clear()

    # The ablation only needs models, NPZ bags, and summary workbooks. Suppress
    # b_patch's optional first-case raw CSV views and avoid creating 01/03 dirs.
    def _ensure_ablation_dirs() -> None:
        for path in (HELPER_MODEL_DIR, DETECTION_DIR, WORKBOOK_DIR):
            path.mkdir(parents=True, exist_ok=True)

    b_patch._ensure_dirs = _ensure_ablation_dirs
    b_patch._write_training_feature_set_table = lambda feature_set, df: None


def ensure_new_feature_inputs(required_feature_sets: set[str]) -> None:
    """Train/apply only the four ablation helper streams that are still needed."""
    needed = required_feature_sets & set(NEW_FEATURE_SETS)
    if not needed:
        return
    import b_patch

    _configure_ablation_helpers()
    b_patch.train_patch_helpers()
    b_patch.apply_patch_helpers(write_views=False)


def ensure_ml_candidates(required_stack_feature_sets: set[str]) -> None:
    """Build the csPCa candidate cache consumed by single-stream stacking."""
    needed = required_stack_feature_sets & set(NEW_FEATURE_SETS)
    if not needed:
        return
    import e_ml

    files = [f"feature--{feature_set}.csv" for feature_set in NEW_FEATURE_SETS if feature_set in needed]
    config = dict(e_ml.CONFIG)
    config.update(
        {
            "base_dir": str(WORKBOOK_DIR),
            "results_dir_name": str(ML_RESULT_DIR),
            "json_path": str(CURRENT_RESULTS_DIR / "data_split.json"),
            "random_state": SEED,
            "file_order": files,
            "tasks": ["cs"],
            "enabled_feature_selectors": list(cfg.ML_FEATURE_SELECTORS),
            "enabled_models": list(cfg.ML_CLASSIFIERS),
        }
    )
    e_ml.run_pipeline(config)


def ensure_single_stream_results(feature_set: str) -> None:
    """Apply the current csPCa and Zone heads to one feature stream."""
    import f_stack
    import g_maxPool

    _reuse_legacy_xy_results(feature_set)
    stack_path, zone_path = _single_stream_paths(feature_set)
    if not stack_path.exists():
        is_new = feature_set in NEW_FEATURE_SETS
        config = dict(f_stack.CONFIG)
        config.update(
            {
                "experiment_key": "A",
                "experiment_name": f"A_Patch_{feature_set}_only",
                "stack_kind": "single",
                "tasks": ["cs"],
                "base_dir": str(WORKBOOK_DIR if is_new else CURRENT_WORKBOOK_DIR),
                "previous_results_dir": str(ML_RESULT_DIR if is_new else CURRENT_RESULTS_DIR),
                "results_dir": str(stack_path.parent),
                "json_path": str(CURRENT_RESULTS_DIR / "data_split.json"),
                "file_order": [f"feature--{feature_set}.csv"],
                "enabled_feature_selectors": list(cfg.ML_FEATURE_SELECTORS),
                "enabled_models": list(cfg.ML_CLASSIFIERS),
            }
        )
        f_stack.run_pipeline(config)

    if not zone_path.exists():
        g_maxPool.run_internal(
            seed=SEED,
            feature_sets=(feature_set,),
            detection_root=DETECTION_DIR if feature_set in NEW_FEATURE_SETS else A_PATCH_DIR / "04_detection_by_helper",
            out_path=zone_path,
            force=True,
        )


def _single_stream_values(feature_set: str, metric: str) -> dict[str, str]:
    stack_path, zone_path = _single_stream_paths(feature_set)
    values: dict[str, str] = {}
    for label, path, task in (
        ("csPCa", stack_path, "cs"),
        ("Zone", zone_path, "zone"),
    ):
        df = pd.read_excel(path, sheet_name="mean_outer")
        metric_col = "bal_acc" if metric == "balanced_acc" and "bal_acc" in df.columns else metric
        task_rows = df[df["task"].astype(str).str.lower().eq(task)]
        values[label] = _fmt_saved(task_rows.iloc[0][metric_col])
    return values


def build_table(metric: str = "auc") -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for method, tag in FEATURE_ROWS:
        row = {"Method": method}
        feature_set = tag.removeprefix("feature--")
        row.update(_single_stream_values(feature_set, metric))
        rows.append(row)

    final = {"Method": "Final (X and Y)"}
    final.update(_final_xy(metric))
    rows.append(final)
    return pd.DataFrame(rows, columns=["Method", "csPCa", "Zone"])


def write_excel(table: pd.DataFrame) -> Path:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
        table.to_excel(writer, index=False, sheet_name="ablation")
        ws = writer.book["ablation"]
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="EAEAEA")
            cell.alignment = Alignment(horizontal="center")
        ws.freeze_panes = "A2"
        ws.column_dimensions["A"].width = 22
        ws.column_dimensions["B"].width = 18
        ws.column_dimensions["C"].width = 18
        for row in ws.iter_rows(min_row=2):
            row[0].alignment = Alignment(horizontal="left")
            row[1].alignment = Alignment(horizontal="center")
            row[2].alignment = Alignment(horizontal="center")
        for cell in ws[ws.max_row]:
            cell.font = Font(bold=True)
    return OUTPUT_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Current-head A_Patch feature ablation for seed 42.")
    parser.add_argument("--metric", choices=METRICS, default="auc")
    args = parser.parse_args()
    for feature_set in ("concat", "fusion(dh)"):
        _reuse_legacy_xy_results(feature_set)
    required = {
        tag.removeprefix("feature--")
        for _, tag in FEATURE_ROWS
        if not all(path.exists() for path in _single_stream_paths(tag.removeprefix("feature--")))
    }
    required_stacks = {
        feature_set
        for feature_set in required
        if not _single_stream_paths(feature_set)[0].exists()
    }
    ensure_new_feature_inputs(required)
    ensure_ml_candidates(required_stacks)
    for _, tag in FEATURE_ROWS:
        ensure_single_stream_results(tag.removeprefix("feature--"))
    table = build_table(args.metric)
    output = write_excel(table)
    print(table.to_string(index=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
