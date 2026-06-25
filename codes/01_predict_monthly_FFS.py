from __future__ import annotations

import argparse
import csv
import pickle
import re
import time
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from common import load_workflow_config, resolve_optional_path, resolve_path


LANDUSE_PATTERN = re.compile(r"^CLCD_v01_(\d{4})_albert\.tif$", re.IGNORECASE)
OUTPUT_NODATA = -9999.0


def load_model(model_path: Path, model_n_jobs: int):
    with model_path.open("rb") as f:
        model = pickle.load(f)

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        raise ValueError("The model does not expose feature_names_in_.")

    if hasattr(model, "n_jobs"):
        model.n_jobs = model_n_jobs

    return model, list(feature_names)


def make_static_feature_paths(factor_dir: Path):
    return {
        "TWI": factor_dir / "wetness.tif",
        "Slope": factor_dir / "slope_re.tif",
        "Lithology": factor_dir / "lithology_re.tif",
        "Elevation": factor_dir / "elevation_re.tif",
        "Dis_Road": factor_dir / "dis_road.tif",
        "Dis_River": factor_dir / "dis_river.tif",
        "Curvature": factor_dir / "curvature_re.tif",
        "Soil": factor_dir / "soil_1km.tif",
    }


def make_monthly_feature_specs(ex_factors_dir: Path):
    return {
        "Rx1day": {
            "directory": ex_factors_dir / "max1",
            "pattern": re.compile(r"^max1_(\d{4})(\d{2})\.tif$", re.IGNORECASE),
        },
        "Rx5day": {
            "directory": ex_factors_dir / "max2",
            "pattern": re.compile(r"^max2_(\d{4})(\d{2})\.tif$", re.IGNORECASE),
        },
        "CWD": {
            "directory": ex_factors_dir / "cd",
            "pattern": re.compile(r"^cpd_(\d{4})(\d{2})\.tif$", re.IGNORECASE),
        },
        "PreTot": {
            "directory": ex_factors_dir / "total",
            "pattern": re.compile(r"^total_(\d{4})(\d{2})\.tif$", re.IGNORECASE),
        },
        "NDVI": {
            "directory": ex_factors_dir / "NDVI_merged",
            "pattern": re.compile(r"^(\d{4})_(\d{1,2})\.tif$", re.IGNORECASE),
        },
    }


FEATURE_RESAMPLING = {
    # "Majority resampling" in the manuscript corresponds to categorical mode resampling here.
    "Lulc": Resampling.mode,
    "Lithology": Resampling.mode,
    "Soil": Resampling.mode,
    "Rx1day": Resampling.bilinear,
    "Rx5day": Resampling.bilinear,
    "CWD": Resampling.nearest,
    "PreTot": Resampling.bilinear,
    "NDVI": Resampling.bilinear,
    "TWI": Resampling.bilinear,
    "Slope": Resampling.bilinear,
    "Elevation": Resampling.bilinear,
    "Dis_Road": Resampling.bilinear,
    "Dis_River": Resampling.bilinear,
    "Curvature": Resampling.bilinear,
}

FEATURE_SCALE_FACTORS = {
    "NDVI": 10000.0,
}


def build_monthly_feature_indices(monthly_feature_specs):
    indices = {}
    for feature_name, spec in monthly_feature_specs.items():
        directory = spec["directory"]
        pattern = spec["pattern"]

        if not directory.exists():
            raise FileNotFoundError(f"Missing monthly feature directory: {directory}")

        feature_index = {}
        for path in directory.glob("*.tif"):
            match = pattern.match(path.name)
            if match is None:
                continue

            year, month = (int(value) for value in match.groups())
            feature_index[(year, month)] = path

        if not feature_index:
            raise FileNotFoundError(f"No matching rasters found for {feature_name}: {directory}")

        indices[feature_name] = feature_index

    return indices


def build_landuse_index(landuse_dir: Path):
    if not landuse_dir.exists():
        raise FileNotFoundError(f"Missing land-use directory: {landuse_dir}")

    landuse_index = {}
    for path in landuse_dir.glob("*.tif"):
        match = LANDUSE_PATTERN.match(path.name)
        if match is None:
            continue
        landuse_index[int(match.group(1))] = path

    if not landuse_index:
        raise FileNotFoundError(f"No land-use rasters matched {LANDUSE_PATTERN.pattern} in {landuse_dir}")

    return landuse_index


def choose_nearest_year(available_years, target_year: int) -> int:
    return min(available_years, key=lambda year: (abs(year - target_year), year))


def resolve_monthly_feature_path(feature_name: str, year: int, month: int, monthly_indices):
    feature_index = monthly_indices[feature_name]
    exact_path = feature_index.get((year, month))
    if exact_path is not None:
        return exact_path, year, month, False

    same_month_candidates = sorted(
        ((source_year, path) for (source_year, source_month), path in feature_index.items() if source_month == month),
        key=lambda item: (abs(item[0] - year), item[0]),
    )
    if not same_month_candidates:
        raise FileNotFoundError(f"No fallback raster found for {feature_name} month {month:02d}.")

    source_year, source_path = same_month_candidates[0]
    return source_path, source_year, month, True


def resolve_landuse_path(year: int, landuse_index):
    exact_path = landuse_index.get(year)
    if exact_path is not None:
        return exact_path, year, False

    source_year = choose_nearest_year(landuse_index.keys(), year)
    return landuse_index[source_year], source_year, True


def resolve_feature_paths(feature_names, year: int, month: int, monthly_indices, landuse_index, static_feature_paths):
    feature_paths = {}
    source_rows = []

    for feature_name in feature_names:
        if feature_name in monthly_indices:
            path, source_year, source_month, is_fallback = resolve_monthly_feature_path(
                feature_name, year, month, monthly_indices
            )
            feature_paths[feature_name] = path
            source_rows.append(
                {
                    "target_year": year,
                    "target_month": month,
                    "feature": feature_name,
                    "source_year": source_year,
                    "source_month": source_month,
                    "used_fallback": is_fallback,
                    "source_path": str(path),
                }
            )
        elif feature_name == "Lulc":
            path, source_year, is_fallback = resolve_landuse_path(year, landuse_index)
            feature_paths[feature_name] = path
            source_rows.append(
                {
                    "target_year": year,
                    "target_month": month,
                    "feature": feature_name,
                    "source_year": source_year,
                    "source_month": "",
                    "used_fallback": is_fallback,
                    "source_path": str(path),
                }
            )
        elif feature_name in static_feature_paths:
            path = static_feature_paths[feature_name]
            feature_paths[feature_name] = path
            source_rows.append(
                {
                    "target_year": year,
                    "target_month": month,
                    "feature": feature_name,
                    "source_year": "",
                    "source_month": "",
                    "used_fallback": False,
                    "source_path": str(path),
                }
            )
        else:
            raise KeyError(f"Unmapped feature name: {feature_name}")

    missing_paths = [str(path) for path in feature_paths.values() if not path.exists()]
    if missing_paths:
        raise FileNotFoundError("Missing feature rasters:\n" + "\n".join(missing_paths))

    return feature_paths, source_rows


def iter_windows(height: int, width: int, window_size: int):
    for row_off in range(0, height, window_size):
        block_height = min(window_size, height - row_off)
        for col_off in range(0, width, window_size):
            block_width = min(window_size, width - col_off)
            yield Window(col_off=col_off, row_off=row_off, width=block_width, height=block_height)


def open_datasets(feature_paths, feature_names):
    return {feature_name: rasterio.open(feature_paths[feature_name]) for feature_name in feature_names}


def open_reference_grid(reference_grid_path: Path | None, fallback_path: Path):
    if reference_grid_path is not None and reference_grid_path.exists():
        return rasterio.open(reference_grid_path)
    return rasterio.open(fallback_path)


def align_datasets(datasets, feature_names, ref):
    aligned = {}
    for feature_name in feature_names:
        ds = datasets[feature_name]
        same_grid = (
            ds.height == ref.height
            and ds.width == ref.width
            and ds.transform == ref.transform
            and ds.crs == ref.crs
        )
        if same_grid:
            aligned[feature_name] = ds
        else:
            aligned[feature_name] = WarpedVRT(
                ds,
                crs=ref.crs,
                transform=ref.transform,
                width=ref.width,
                height=ref.height,
                resampling=FEATURE_RESAMPLING[feature_name],
                nodata=ds.nodata,
            )
    return aligned


def validate_datasets(datasets, feature_names, ref):
    for feature_name in feature_names:
        ds = datasets[feature_name]
        if ds.height != ref.height or ds.width != ref.width:
            raise ValueError(f"Shape mismatch for {feature_name}: {ds.name}")
        if ds.transform != ref.transform:
            raise ValueError(f"Transform mismatch for {feature_name}: {ds.name}")
        if ds.crs != ref.crs:
            raise ValueError(f"CRS mismatch for {feature_name}: {ds.name}")


def transform_feature_data(feature_name: str, band_data: np.ndarray) -> np.ndarray:
    scale_factor = FEATURE_SCALE_FACTORS.get(feature_name)
    if scale_factor is not None:
        band_data = band_data / np.float32(scale_factor)
    return band_data


def predict_one_month(
    model,
    feature_names,
    year: int,
    month: int,
    monthly_indices,
    landuse_index,
    static_feature_paths,
    reference_grid_path: Path | None,
    output_dir: Path,
    window_size: int,
):
    feature_paths, source_rows = resolve_feature_paths(
        feature_names=feature_names,
        year=year,
        month=month,
        monthly_indices=monthly_indices,
        landuse_index=landuse_index,
        static_feature_paths=static_feature_paths,
    )

    raw_datasets = open_datasets(feature_paths, feature_names)
    reference_grid = None
    datasets = {}

    try:
        reference_grid = open_reference_grid(reference_grid_path, static_feature_paths["TWI"])
        datasets = align_datasets(raw_datasets, feature_names, reference_grid)
        validate_datasets(datasets, feature_names, reference_grid)

        profile = reference_grid.profile.copy()
        profile.update(dtype="float32", count=1, nodata=OUTPUT_NODATA, compress="lzw")

        output_path = output_dir / f"ffs_{year}{month:02d}.tif"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(output_path, "w", **profile) as dst:
            for window in iter_windows(reference_grid.height, reference_grid.width, window_size):
                feature_stack = []
                invalid_mask = None

                for feature_name in feature_names:
                    band = datasets[feature_name].read(1, window=window, masked=True)
                    band_data = band.astype(np.float32).filled(np.nan)
                    band_data = transform_feature_data(feature_name, band_data)
                    band_invalid = ~np.isfinite(band_data)
                    invalid_mask = band_invalid if invalid_mask is None else (invalid_mask | band_invalid)
                    feature_stack.append(band_data)

                feature_array = np.stack(feature_stack, axis=-1)
                flat_features = feature_array.reshape(-1, len(feature_names))
                flat_invalid = invalid_mask.reshape(-1)

                out_block = np.full(flat_invalid.shape, OUTPUT_NODATA, dtype=np.float32)
                if not flat_invalid.all():
                    valid_features = flat_features.copy()
                    valid_features[flat_invalid] = 0.0
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="X does not have valid feature names, but RandomForestClassifier was fitted with feature names",
                            category=UserWarning,
                        )
                        probabilities = model.predict_proba(valid_features)[:, 1].astype(np.float32)
                    out_block[~flat_invalid] = probabilities[~flat_invalid]

                dst.write(out_block.reshape(invalid_mask.shape), 1, window=window)

        return output_path, source_rows
    finally:
        if reference_grid is not None:
            reference_grid.close()
        for ds in raw_datasets.values():
            ds.close()
        for ds in datasets.values():
            if all(ds is not raw_ds for raw_ds in raw_datasets.values()):
                ds.close()


def write_source_log(source_rows, source_log_path: Path):
    source_log_path.parent.mkdir(parents=True, exist_ok=True)
    with source_log_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target_year",
                "target_month",
                "feature",
                "source_year",
                "source_month",
                "used_fallback",
                "source_path",
            ],
        )
        writer.writeheader()
        writer.writerows(source_rows)


def load_settings(config_path: str | None):
    config, root = load_workflow_config(config_path)
    section = config.get("predict_monthly_ffs") or config["predict_monthly_risk"]

    monthly_factor_dir = section.get("monthly_factor_dir", section.get("ex_factors_dir"))
    static_factor_dir = section.get("static_factor_dir", section.get("factor_dir"))
    if monthly_factor_dir is None or static_factor_dir is None:
        raise KeyError(
            "The monthly FFS configuration must define 'monthly_factor_dir'/'static_factor_dir' "
            "or the legacy keys 'ex_factors_dir'/'factor_dir'."
        )

    return {
        "root": root,
        "model_path": resolve_path(root, section["model_path"]),
        "reference_grid_path": resolve_optional_path(root, section.get("reference_grid_path")),
        "ex_factors_dir": resolve_path(root, monthly_factor_dir),
        "factor_dir": resolve_path(root, static_factor_dir),
        "landuse_dir": resolve_path(root, section["landuse_dir"]),
        "output_dir": resolve_path(root, section["output_dir"]),
        "log_dir": resolve_path(root, section["log_dir"]),
        "source_log_path": resolve_path(root, section["source_log_path"]),
        "start_year": int(section["start_year"]),
        "end_year": int(section["end_year"]),
        "skip_existing": bool(section["skip_existing"]),
        "window_size": int(section["window_size"]),
        "model_n_jobs": int(section["model_n_jobs"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Predict monthly flash flood susceptibility (FFS) rasters from the trained RF model.")
    parser.add_argument("--config", help="Optional path to workflow JSON config.")
    args = parser.parse_args()

    settings = load_settings(args.config)
    model, feature_names = load_model(settings["model_path"], settings["model_n_jobs"])
    static_feature_paths = make_static_feature_paths(settings["factor_dir"])
    monthly_feature_specs = make_monthly_feature_specs(settings["ex_factors_dir"])
    monthly_indices = build_monthly_feature_indices(monthly_feature_specs)
    landuse_index = build_landuse_index(settings["landuse_dir"])

    settings["output_dir"].mkdir(parents=True, exist_ok=True)
    settings["log_dir"].mkdir(parents=True, exist_ok=True)

    print("Feature order:")
    print(", ".join(feature_names))
    print(f"Output directory: {settings['output_dir']}")
    print(f"Log directory: {settings['log_dir']}")

    all_source_rows = []
    total_months = (settings["end_year"] - settings["start_year"] + 1) * 12
    processed = 0

    for year in range(settings["start_year"], settings["end_year"] + 1):
        for month in range(1, 13):
            processed += 1
            output_path = settings["output_dir"] / f"ffs_{year}{month:02d}.tif"

            if settings["skip_existing"] and output_path.exists():
                _, source_rows = resolve_feature_paths(
                    feature_names=feature_names,
                    year=year,
                    month=month,
                    monthly_indices=monthly_indices,
                    landuse_index=landuse_index,
                    static_feature_paths=static_feature_paths,
                )
                all_source_rows.extend(source_rows)
                print(f"[{processed}/{total_months}] Skipped existing file: {output_path.name}")
                continue

            started = time.perf_counter()
            result_path, source_rows = predict_one_month(
                model=model,
                feature_names=feature_names,
                year=year,
                month=month,
                monthly_indices=monthly_indices,
                landuse_index=landuse_index,
                static_feature_paths=static_feature_paths,
                reference_grid_path=settings["reference_grid_path"],
                output_dir=settings["output_dir"],
                window_size=settings["window_size"],
            )
            elapsed = time.perf_counter() - started
            fallback_count = sum(1 for row in source_rows if row["used_fallback"])
            all_source_rows.extend(source_rows)
            print(
                f"[{processed}/{total_months}] Finished {year}-{month:02d}: "
                f"{result_path.name}, fallback features={fallback_count}, elapsed={elapsed:.1f}s"
            )

    write_source_log(all_source_rows, settings["source_log_path"])
    print(f"Source log: {settings['source_log_path']}")


if __name__ == "__main__":
    main()
