from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from common import load_workflow_config, resolve_path


FFR_PATTERN = re.compile(r"^ffr_mean_(?P<month>\d{2})\.tif$", re.IGNORECASE)
LEGACY_COMPREHENSIVE_PATTERN = re.compile(r"^comprehensive_mean_(?P<month>\d{2})\.tif$", re.IGNORECASE)
FFS_PATTERN = re.compile(r"^ffs_mean_(?P<month>\d{2})\.tif$", re.IGNORECASE)
LEGACY_SUSCEPTIBILITY_PATTERN = re.compile(r"^risk_mean_(?P<month>\d{2})\.tif$", re.IGNORECASE)
SUS_THRESHOLDS = (0.2, 0.4, 0.6, 0.8)
OUTPUT_NODATA = -9999
MISMATCH_LEVELS = tuple(range(-4, 5))


def build_month_index(folder: Path, patterns: tuple[re.Pattern, ...], label: str):
    if not folder.exists():
        raise FileNotFoundError(f"{label} directory does not exist: {folder}")

    index = {}
    skipped = []
    for path in sorted(folder.glob("*.tif")):
        match = None
        for pattern in patterns:
            match = pattern.match(path.name)
            if match is not None:
                break
        if match is None:
            skipped.append(path.name)
            continue
        month = int(match.group("month"))
        if 1 <= month <= 12:
            index[month] = path
        else:
            skipped.append(path.name)

    missing = [month for month in range(1, 13) if month not in index]
    if missing:
        raise FileNotFoundError(f"{label} is missing monthly rasters: {missing}")

    return index, skipped


def classify_susceptibility(array: np.ndarray):
    graded = np.full(array.shape, np.nan, dtype=np.float32)
    valid_mask = np.isfinite(array)
    if not valid_mask.any():
        return graded

    valid = array[valid_mask]
    graded_valid = np.full(valid.shape, 5, dtype=np.float32)
    graded_valid[valid <= SUS_THRESHOLDS[3]] = 4
    graded_valid[valid <= SUS_THRESHOLDS[2]] = 3
    graded_valid[valid <= SUS_THRESHOLDS[1]] = 2
    graded_valid[valid <= SUS_THRESHOLDS[0]] = 1
    graded[valid_mask] = graded_valid
    return graded


def read_aligned_array(src_path: Path, ref_ds):
    with rasterio.open(src_path) as src:
        same_grid = (
            src.crs == ref_ds.crs
            and src.transform == ref_ds.transform
            and src.width == ref_ds.width
            and src.height == ref_ds.height
        )
        if same_grid:
            return src.read(1, masked=True).astype(np.float32).filled(np.nan)

        with WarpedVRT(
            src,
            crs=ref_ds.crs,
            transform=ref_ds.transform,
            width=ref_ds.width,
            height=ref_ds.height,
            resampling=Resampling.bilinear,
            nodata=src.nodata,
        ) as vrt:
            return vrt.read(1, masked=True).astype(np.float32).filled(np.nan)


def write_output(output_path: Path, profile, array: np.ndarray):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(dtype="int16", count=1, nodata=OUTPUT_NODATA, compress="lzw")
    out_array = np.where(np.isfinite(array), array, OUTPUT_NODATA).astype(np.int16)
    with rasterio.open(output_path, "w", **out_profile) as dst:
        dst.write(out_array, 1)


def summarize_mismatch(month: int, output_name: str, mismatch: np.ndarray):
    valid_values = mismatch[np.isfinite(mismatch)].astype(np.int16)
    total_valid = int(valid_values.size)
    row = {
        "month": month,
        "output_name": output_name,
        "valid_pixel_count": total_valid,
    }
    for level in MISMATCH_LEVELS:
        count = int(np.count_nonzero(valid_values == level))
        row[f"count_{level}"] = count
        row[f"prop_{level}"] = (count / total_valid) if total_valid > 0 else 0.0
    return row


def write_summary(rows, summary_csv_path: Path):
    fieldnames = ["month", "output_name", "valid_pixel_count"]
    for level in MISMATCH_LEVELS:
        fieldnames.append(f"count_{level}")
        fieldnames.append(f"prop_{level}")

    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_settings(config_path: str | None):
    config, root = load_workflow_config(config_path)
    section = config["compute_mismatch_12m"]

    ffr_climatology_dir = section.get("ffr_climatology_dir", section.get("comprehensive_dir"))
    ffs_climatology_dir = section.get("ffs_climatology_dir", section.get("susceptibility_dir"))
    if ffr_climatology_dir is None or ffs_climatology_dir is None:
        raise KeyError(
            "The mismatch configuration must define 'ffr_climatology_dir'/'ffs_climatology_dir' "
            "or the legacy keys 'comprehensive_dir'/'susceptibility_dir'."
        )

    return {
        "comprehensive_dir": resolve_path(root, ffr_climatology_dir),
        "susceptibility_dir": resolve_path(root, ffs_climatology_dir),
        "output_dir": resolve_path(root, section["output_dir"]),
        "summary_csv_path": resolve_path(root, section["summary_csv_path"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute 12-month mismatch rasters and per-level summaries.")
    parser.add_argument("--config", help="Optional path to workflow JSON config.")
    args = parser.parse_args()

    settings = load_settings(args.config)
    comprehensive_index, comprehensive_skipped = build_month_index(
        settings["comprehensive_dir"],
        (FFR_PATTERN, LEGACY_COMPREHENSIVE_PATTERN),
        "FFR climatology",
    )
    susceptibility_index, susceptibility_skipped = build_month_index(
        settings["susceptibility_dir"],
        (FFS_PATTERN, LEGACY_SUSCEPTIBILITY_PATTERN),
        "FFS climatology",
    )

    summary_rows = []
    for month in range(1, 13):
        comprehensive_path = comprehensive_index[month]
        susceptibility_path = susceptibility_index[month]
        output_path = settings["output_dir"] / f"mismatch_{month:02d}.tif"

        with rasterio.open(comprehensive_path) as comprehensive_ds:
            comprehensive_arr = comprehensive_ds.read(1, masked=True).astype(np.float32).filled(np.nan)
            susceptibility_arr = read_aligned_array(susceptibility_path, comprehensive_ds)

            comprehensive_grade = np.full(comprehensive_arr.shape, np.nan, dtype=np.float32)
            valid_comp = np.isfinite(comprehensive_arr) & (comprehensive_arr > 0)
            comprehensive_grade[valid_comp] = comprehensive_arr[valid_comp]
            susceptibility_grade = classify_susceptibility(susceptibility_arr)

            valid_mask = np.isfinite(comprehensive_grade) & np.isfinite(susceptibility_grade)
            mismatch = np.full(comprehensive_grade.shape, np.nan, dtype=np.float32)
            mismatch[valid_mask] = comprehensive_grade[valid_mask] - susceptibility_grade[valid_mask]

            write_output(output_path, comprehensive_ds.profile, mismatch)
            summary_rows.append(summarize_mismatch(month, output_path.name, mismatch))

        print(f"Month {month:02d}: {output_path.name}")

    write_summary(summary_rows, settings["summary_csv_path"])

    if comprehensive_skipped:
        print("Skipped extra comprehensive files:")
        for name in comprehensive_skipped:
            print(f"  {name}")

    if susceptibility_skipped:
        print("Skipped extra susceptibility files:")
        for name in susceptibility_skipped:
            print(f"  {name}")

    print(f"Summary CSV: {settings['summary_csv_path']}")


if __name__ == "__main__":
    main()
