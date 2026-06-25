from __future__ import annotations

import argparse
import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from common import load_workflow_config, resolve_path


POP_PATTERN = re.compile(r"^merged_(?P<year>\d{4})_clip\.tif$", re.IGNORECASE)
FFS_PATTERN = re.compile(r"^ffs_(?P<year>\d{4})(?P<month>\d{2})\.tif$", re.IGNORECASE)
LEGACY_RISK_PATTERN = re.compile(r"^risk_(?P<year>\d{4})(?P<month>\d{2})\.tif$", re.IGNORECASE)
QUANTILES = (0.2, 0.4, 0.6, 0.8)
RISK_THRESHOLDS = (0.2, 0.4, 0.6, 0.8)
POP_REPROJECT_NODATA = -9999.0
CLASS_NODATA = 0


def parse_population_year(path: Path) -> int | None:
    match = POP_PATTERN.match(path.name)
    return int(match.group("year")) if match else None


def parse_ffs_year_month(path: Path) -> tuple[int, int] | None:
    match = FFS_PATTERN.match(path.name) or LEGACY_RISK_PATTERN.match(path.name)
    if match is None:
        return None
    return int(match.group("year")), int(match.group("month"))


def choose_nearest_year(available_years, target_year: int) -> int:
    return min(available_years, key=lambda year: (abs(year - target_year), year))


def build_population_index(pop_dir: Path):
    if not pop_dir.exists():
        raise FileNotFoundError(f"Population directory not found: {pop_dir}")

    index = {}
    for path in sorted(pop_dir.glob("*.tif")):
        year = parse_population_year(path)
        if year is not None:
            index[year] = path

    if not index:
        raise FileNotFoundError(f"No population rasters matched {POP_PATTERN.pattern} in {pop_dir}")

    return index


def build_ffs_file_list(ffs_dir: Path):
    if not ffs_dir.exists():
        raise FileNotFoundError(f"FFS directory not found: {ffs_dir}")

    ffs_files = []
    for path in sorted(ffs_dir.glob("*.tif")):
        parsed = parse_ffs_year_month(path)
        if parsed is not None:
            ffs_files.append((parsed[0], parsed[1], path))

    if not ffs_files:
        raise FileNotFoundError(
            "No monthly FFS rasters matched "
            f"{FFS_PATTERN.pattern} or {LEGACY_RISK_PATTERN.pattern} in {ffs_dir}"
        )

    return ffs_files


def get_reference_profile(ffs_files):
    reference_path = ffs_files[0][2]
    with rasterio.open(reference_path) as src:
        profile = src.profile.copy()
        profile.update(dtype="uint8", count=1, nodata=CLASS_NODATA, compress="lzw")
        reference = {
            "profile": profile,
            "height": src.height,
            "width": src.width,
            "transform": src.transform,
            "crs": src.crs,
        }
    return reference


def count_valid_population_values(pop_path: Path) -> int:
    with rasterio.open(pop_path) as src:
        return int(src.read(1, masked=True).count())


def sorted_quantile(sorted_values: np.memmap, q: float) -> float:
    count = len(sorted_values)
    if count == 0:
        raise ValueError("Population rasters contain no valid values.")

    position = (count - 1) * q
    lower_idx = int(np.floor(position))
    upper_idx = int(np.ceil(position))
    lower_value = float(sorted_values[lower_idx])
    upper_value = float(sorted_values[upper_idx])
    if lower_idx == upper_idx:
        return lower_value
    weight = position - lower_idx
    return lower_value + (upper_value - lower_value) * weight


def compute_population_thresholds(pop_index, temp_path: Path, threshold_log_path: Path):
    total_valid = 0
    for year, pop_path in sorted(pop_index.items()):
        valid_count = count_valid_population_values(pop_path)
        total_valid += valid_count
        print(f"Population valid cells {year}: {valid_count}")

    if total_valid == 0:
        raise ValueError("Population rasters contain no valid values.")

    temp_path.parent.mkdir(parents=True, exist_ok=True)
    values = np.memmap(temp_path, dtype="float32", mode="w+", shape=(total_valid,))

    offset = 0
    for year, pop_path in sorted(pop_index.items()):
        with rasterio.open(pop_path) as src:
            valid_values = src.read(1, masked=True).compressed().astype(np.float32, copy=False)
        next_offset = offset + valid_values.size
        values[offset:next_offset] = valid_values
        offset = next_offset
        print(f"Loaded population {year}: {valid_values.size} values")

    values.flush()
    values.sort()
    thresholds = tuple(sorted_quantile(values, q) for q in QUANTILES)

    del values
    if temp_path.exists():
        temp_path.unlink()

    threshold_log_path.parent.mkdir(parents=True, exist_ok=True)
    with threshold_log_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["quantile_20", "quantile_40", "quantile_60", "quantile_80", "valid_value_count"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "quantile_20": thresholds[0],
                "quantile_40": thresholds[1],
                "quantile_60": thresholds[2],
                "quantile_80": thresholds[3],
                "valid_value_count": total_valid,
            }
        )

    return thresholds


def reproject_population_to_reference(pop_path: Path, reference):
    with rasterio.open(pop_path) as src:
        destination = np.full((reference["height"], reference["width"]), POP_REPROJECT_NODATA, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=reference["transform"],
            dst_crs=reference["crs"],
            dst_nodata=POP_REPROJECT_NODATA,
            resampling=Resampling.bilinear,
            num_threads=2,
        )
    destination[destination == POP_REPROJECT_NODATA] = np.nan
    return destination


def classify_population(pop_data: np.ndarray, thresholds):
    classified = np.zeros(pop_data.shape, dtype=np.uint8)
    valid_mask = np.isfinite(pop_data)
    if not valid_mask.any():
        return classified

    classified[valid_mask] = 1
    classified[valid_mask & (pop_data > thresholds[0])] = 2
    classified[valid_mask & (pop_data > thresholds[1])] = 3
    classified[valid_mask & (pop_data > thresholds[2])] = 4
    classified[valid_mask & (pop_data > thresholds[3])] = 5
    return classified


def save_classified_raster(output_path: Path, array: np.ndarray, profile):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(array, 1)


def build_population_grade_for_year(year: int, pop_path: Path, thresholds, reference, pop_grade_dir: Path, skip_existing: bool):
    output_path = pop_grade_dir / f"pop_grade_{year}.tif"
    if skip_existing and output_path.exists():
        return year, output_path

    pop_data = reproject_population_to_reference(pop_path, reference)
    classified = classify_population(pop_data, thresholds)
    save_classified_raster(output_path, classified, reference["profile"])
    return year, output_path


def generate_population_grades(pop_index, thresholds, reference, pop_grade_dir: Path, max_workers: int, skip_existing: bool):
    pop_grade_dir.mkdir(parents=True, exist_ok=True)
    output_index = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                build_population_grade_for_year,
                year,
                path,
                thresholds,
                reference,
                pop_grade_dir,
                skip_existing,
            ): year
            for year, path in sorted(pop_index.items())
        }
        for future in as_completed(futures):
            year, output_path = future.result()
            output_index[year] = output_path
            print(f"Population class ready {year}: {output_path.name}")

    return output_index


def load_population_grade_cache(pop_grade_index):
    cache = {}
    for year, path in sorted(pop_grade_index.items()):
        with rasterio.open(path) as src:
            cache[year] = src.read(1)
    return cache


def classify_ffs(ffs_data: np.ndarray):
    classified = np.zeros(ffs_data.shape, dtype=np.uint8)
    valid_mask = np.isfinite(ffs_data)
    if not valid_mask.any():
        return classified

    classified[valid_mask] = 1
    classified[valid_mask & (ffs_data > RISK_THRESHOLDS[0])] = 2
    classified[valid_mask & (ffs_data > RISK_THRESHOLDS[1])] = 3
    classified[valid_mask & (ffs_data > RISK_THRESHOLDS[2])] = 4
    classified[valid_mask & (ffs_data > RISK_THRESHOLDS[3])] = 5
    return classified


def combine_classes(ffs_class: np.ndarray, pop_class: np.ndarray):
    combined = np.zeros(ffs_class.shape, dtype=np.uint8)
    valid_mask = (ffs_class > 0) & (pop_class > 0)
    if not valid_mask.any():
        return combined

    values = np.sqrt(ffs_class[valid_mask].astype(np.float32) * pop_class[valid_mask].astype(np.float32))
    combined_values = np.rint(values).astype(np.uint8)
    combined[valid_mask] = np.clip(combined_values, 1, 5)
    return combined


def process_one_ffs_file(
    year: int,
    month: int,
    ffs_path: Path,
    pop_year: int,
    pop_grade_cache,
    reference_profile,
    ffr_output_dir: Path,
    skip_existing: bool,
):
    output_path = ffr_output_dir / f"ffr_{year}{month:02d}.tif"
    if skip_existing and output_path.exists():
        return year, month, pop_year, output_path, True

    with rasterio.open(ffs_path) as src:
        ffs_data = src.read(1, masked=True).astype(np.float32).filled(np.nan)

    ffs_class = classify_ffs(ffs_data)
    pop_class = pop_grade_cache[pop_year]
    combined = combine_classes(ffs_class, pop_class)
    save_classified_raster(output_path, combined, reference_profile)
    return year, month, pop_year, output_path, False


def write_fallback_log(rows, fallback_log_path: Path):
    fallback_log_path.parent.mkdir(parents=True, exist_ok=True)
    with fallback_log_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["ffs_year", "ffs_month", "population_year", "used_fallback", "output_path"],
        )
        writer.writeheader()
        writer.writerows(rows)


def generate_monthly_ffr_rasters(
    ffs_files,
    pop_grade_cache,
    pop_grade_index,
    reference_profile,
    ffr_output_dir: Path,
    fallback_log_path: Path,
    max_workers: int,
    skip_existing: bool,
):
    ffr_output_dir.mkdir(parents=True, exist_ok=True)
    available_pop_years = sorted(pop_grade_index.keys())
    fallback_rows = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for year, month, ffs_path in ffs_files:
            pop_year = choose_nearest_year(available_pop_years, year)
            future = executor.submit(
                process_one_ffs_file,
                year,
                month,
                ffs_path,
                pop_year,
                pop_grade_cache,
                reference_profile,
                ffr_output_dir,
                skip_existing,
            )
            futures[future] = (year, month, pop_year)

        total = len(futures)
        for completed, future in enumerate(as_completed(futures), start=1):
            year, month, pop_year, output_path, skipped = future.result()
            fallback_rows.append(
                {
                    "ffs_year": year,
                    "ffs_month": month,
                    "population_year": pop_year,
                    "used_fallback": pop_year != year,
                    "output_path": str(output_path),
                }
            )
            status = "Skipped" if skipped else "Finished"
            print(f"[{completed}/{total}] {status} {year}-{month:02d} with population {pop_year}")

    write_fallback_log(sorted(fallback_rows, key=lambda row: (row["ffs_year"], row["ffs_month"])), fallback_log_path)


def load_settings(config_path: str | None):
    config, root = load_workflow_config(config_path)
    section = config.get("build_monthly_ffr") or config["build_monthly_comprehensive_sensitivity"]

    ffs_dir = section.get("ffs_dir", section.get("risk_dir"))
    ffr_output_dir = section.get("ffr_output_dir", section.get("comprehensive_dir"))
    if ffs_dir is None or ffr_output_dir is None:
        raise KeyError(
            "The monthly FFR configuration must define 'ffs_dir'/'ffr_output_dir' "
            "or the legacy keys 'risk_dir'/'comprehensive_dir'."
        )

    max_workers = section.get("max_workers")
    if max_workers in (None, 0):
        max_workers = max(1, min(4, os.cpu_count() or 1))

    return {
        "population_dir": resolve_path(root, section["population_dir"]),
        "ffs_dir": resolve_path(root, ffs_dir),
        "population_grade_dir": resolve_path(root, section["population_grade_dir"]),
        "ffr_output_dir": resolve_path(root, ffr_output_dir),
        "population_threshold_log_path": resolve_path(root, section["population_threshold_log_path"]),
        "population_fallback_log_path": resolve_path(root, section["population_fallback_log_path"]),
        "population_values_temp_path": resolve_path(root, section["population_values_temp_path"]),
        "skip_existing": bool(section["skip_existing"]),
        "max_workers": int(max_workers),
    }


def main():
    parser = argparse.ArgumentParser(description="Build monthly flash flood risk (FFR) rasters by combining FFS and population exposure.")
    parser.add_argument("--config", help="Optional path to workflow JSON config.")
    args = parser.parse_args()

    settings = load_settings(args.config)
    pop_index = build_population_index(settings["population_dir"])
    ffs_files = build_ffs_file_list(settings["ffs_dir"])
    reference = get_reference_profile(ffs_files)

    print(f"Population directory: {settings['population_dir']}")
    print(f"FFS directory: {settings['ffs_dir']}")
    print(f"Population class directory: {settings['population_grade_dir']}")
    print(f"FFR output directory: {settings['ffr_output_dir']}")

    thresholds = compute_population_thresholds(
        pop_index,
        temp_path=settings["population_values_temp_path"],
        threshold_log_path=settings["population_threshold_log_path"],
    )
    print(
        "Population thresholds: "
        f"20%={thresholds[0]:.6f}, 40%={thresholds[1]:.6f}, "
        f"60%={thresholds[2]:.6f}, 80%={thresholds[3]:.6f}"
    )

    pop_grade_index = generate_population_grades(
        pop_index=pop_index,
        thresholds=thresholds,
        reference=reference,
        pop_grade_dir=settings["population_grade_dir"],
        max_workers=settings["max_workers"],
        skip_existing=settings["skip_existing"],
    )
    pop_grade_cache = load_population_grade_cache(pop_grade_index)
    generate_monthly_ffr_rasters(
        ffs_files=ffs_files,
        pop_grade_cache=pop_grade_cache,
        pop_grade_index=pop_grade_index,
        reference_profile=reference["profile"],
        ffr_output_dir=settings["ffr_output_dir"],
        fallback_log_path=settings["population_fallback_log_path"],
        max_workers=settings["max_workers"],
        skip_existing=settings["skip_existing"],
    )

    print("Done.")


if __name__ == "__main__":
    main()
