from __future__ import annotations

import argparse
import csv
from pathlib import Path

import fiona
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from common import load_workflow_config, resolve_path


MISMATCH_LEVELS = tuple(range(-4, 5))
RASTER_NODATA = -9999


def build_input_files(input_dir: Path):
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    files = []
    for month in range(1, 13):
        path = input_dir / f"mismatch_{month:02d}.tif"
        if not path.exists():
            raise FileNotFoundError(f"Missing mismatch raster: {path}")
        files.append((month, path))
    return files


def normalize_crs(crs_obj):
    if crs_obj is None:
        return None
    return str(crs_obj)


def build_zone_raster(shp_path: Path, label_field: str, ref_path: Path):
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    with rasterio.open(ref_path) as ref_ds:
        ref_shape = (ref_ds.height, ref_ds.width)
        ref_transform = ref_ds.transform
        ref_crs = ref_ds.crs

    shapes = []
    zone_records = []

    with fiona.open(shp_path) as src:
        schema_properties = src.schema.get("properties", {})
        if label_field not in schema_properties:
            raise KeyError(f"Missing label field '{label_field}'. Available fields: {list(schema_properties.keys())}")

        src_crs = src.crs_wkt or src.crs
        src_crs_norm = normalize_crs(src_crs)
        ref_crs_norm = normalize_crs(ref_crs)

        for zone_id, feature in enumerate(src, start=1):
            geometry = feature["geometry"]
            if geometry is None:
                continue

            if src_crs_norm and ref_crs_norm and src_crs_norm != ref_crs_norm:
                geometry = transform_geom(src_crs, ref_crs, geometry, precision=6)

            shapes.append((geometry, zone_id))
            zone_records.append({"zone_id": zone_id, "label": feature["properties"][label_field]})

    if not shapes:
        raise ValueError("The shapefile contains no usable polygons.")

    zone_array = rasterize(shapes=shapes, out_shape=ref_shape, transform=ref_transform, fill=0, dtype="int32")
    return zone_array, zone_records


def compute_one_raster_stats(month: int, raster_path: Path, zone_array: np.ndarray, zone_records, pixel_area_km2: float):
    with rasterio.open(raster_path) as ds:
        data = ds.read(1, masked=True).astype(np.float32).filled(np.nan)
        valid_mask = np.isfinite(data) & (data != RASTER_NODATA) & (zone_array > 0)

    rows = []
    for zone in zone_records:
        zone_id = zone["zone_id"]
        zone_mask = valid_mask & (zone_array == zone_id)
        zone_values = data[zone_mask].astype(np.int16)
        valid_pixel_count = int(zone_values.size)

        row = {
            "month": month,
            "tif_name": raster_path.name,
            "zone_id": zone_id,
            "label": zone["label"],
            "valid_pixel_count": valid_pixel_count,
            "total_area_km2": valid_pixel_count * pixel_area_km2,
        }

        for level in MISMATCH_LEVELS:
            count = int(np.count_nonzero(zone_values == level))
            row[f"count_{level}"] = count
            row[f"area_km2_{level}"] = count * pixel_area_km2
            row[f"prop_{level}"] = (count / valid_pixel_count) if valid_pixel_count > 0 else 0.0

        rows.append(row)

    return rows


def write_csv(rows, output_csv_path: Path):
    fieldnames = ["month", "tif_name", "zone_id", "label", "valid_pixel_count", "total_area_km2"]
    for level in MISMATCH_LEVELS:
        fieldnames.append(f"count_{level}")
        fieldnames.append(f"area_km2_{level}")
        fieldnames.append(f"prop_{level}")

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_settings(config_path: str | None):
    config, root = load_workflow_config(config_path)
    section = config["compute_mismatch_zonal_stats"]

    return {
        "shp_path": resolve_path(root, section["shp_path"]),
        "label_field": section["label_field"],
        "input_dir": resolve_path(root, section["input_dir"]),
        "output_csv_path": resolve_path(root, section["output_csv_path"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize mismatch classes by geomorphic regions.")
    parser.add_argument("--config", help="Optional path to workflow JSON config.")
    args = parser.parse_args()

    settings = load_settings(args.config)
    input_files = build_input_files(settings["input_dir"])
    ref_path = input_files[0][1]

    with rasterio.open(ref_path) as ref_ds:
        if ref_ds.crs is not None and ref_ds.crs.is_geographic:
            raise ValueError("The reference raster uses a geographic CRS; area_km2 requires a projected CRS in meters.")
        pixel_area_km2 = abs(ref_ds.res[0] * ref_ds.res[1]) / 1_000_000.0

    zone_array, zone_records = build_zone_raster(settings["shp_path"], settings["label_field"], ref_path)
    all_rows = []
    for month, raster_path in input_files:
        all_rows.extend(compute_one_raster_stats(month, raster_path, zone_array, zone_records, pixel_area_km2))
        print(f"Month {month:02d}: {raster_path.name}")

    write_csv(all_rows, settings["output_csv_path"])
    print(f"Output CSV: {settings['output_csv_path']}")


if __name__ == "__main__":
    main()
