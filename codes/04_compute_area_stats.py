from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import fiona
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from common import load_workflow_config, resolve_path


CLASS_LEVELS = (1, 2, 3, 4, 5)
CLASS_LABELS = {
    1: "Extremely Low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Extremely High",
}


def build_input_files(input_dir: Path, input_pattern: str):
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    pattern = re.compile(input_pattern, re.IGNORECASE)
    files = []
    skipped = []

    for path in sorted(input_dir.glob("*.tif")):
        match = pattern.match(path.name)
        if match is None:
            skipped.append(path.name)
            continue

        month = int(match.group("month"))
        year_text = match.groupdict().get("year")
        year = int(year_text) if year_text not in (None, "") else None
        files.append((month, year, path))

    if not files:
        raise FileNotFoundError(f"No classified rasters matched {pattern.pattern} in {input_dir}")

    files.sort(key=lambda item: ((item[1] if item[1] is not None else 0), item[0], item[2].name))
    return files, skipped


def normalize_crs(crs_obj):
    if crs_obj is None:
        return None
    return str(crs_obj)


def build_zone_raster(shp_path: Path, zone_name_field: str, ref_path: Path):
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
        if zone_name_field not in schema_properties:
            raise KeyError(
                f"Missing zone field '{zone_name_field}'. Available fields: {list(schema_properties.keys())}"
            )

        src_crs = src.crs_wkt or src.crs
        src_crs_norm = normalize_crs(src_crs)
        ref_crs_norm = normalize_crs(ref_crs)

        for zone_id, feature in enumerate(src, start=1):
            geometry = feature["geometry"]
            if geometry is None:
                continue

            if src_crs_norm and ref_crs_norm and src_crs_norm != ref_crs_norm:
                geometry = transform_geom(src_crs, ref_crs, geometry, precision=6)

            zone_name = str(feature["properties"][zone_name_field])
            shapes.append((geometry, zone_id))
            zone_records.append({"zone_id": zone_id, "zone_name": zone_name})

    if not shapes:
        raise ValueError("The shapefile contains no usable polygons.")

    zone_array = rasterize(shapes=shapes, out_shape=ref_shape, transform=ref_transform, fill=0, dtype="int32")
    return zone_array, zone_records


def build_rows_for_region(
    *,
    month: int,
    year: int | None,
    tif_name: str,
    zone_id: int,
    zone_name: str,
    values: np.ndarray,
    pixel_area_km2: float,
):
    valid_values = values[np.isin(values, CLASS_LEVELS)].astype(np.uint8)
    valid_pixel_count = int(valid_values.size)
    total_area_km2 = valid_pixel_count * pixel_area_km2

    rows = []
    for level in CLASS_LEVELS:
        class_pixel_count = int(np.count_nonzero(valid_values == level))
        class_area_km2 = class_pixel_count * pixel_area_km2
        area_fraction = (class_area_km2 / total_area_km2) if total_area_km2 > 0 else 0.0
        rows.append(
            {
                "year": year if year is not None else "",
                "month": month,
                "tif_name": tif_name,
                "zone_id": zone_id,
                "zone_name": zone_name,
                "valid_pixel_count": valid_pixel_count,
                "total_area_km2": total_area_km2,
                "class_value": level,
                "class_name": CLASS_LABELS[level],
                "class_pixel_count": class_pixel_count,
                "class_area_km2": class_area_km2,
                "class_area_fraction": area_fraction,
                "class_area_percent": area_fraction * 100.0,
            }
        )

    return rows


def compute_one_raster_stats(month: int, year: int | None, raster_path: Path, zone_array: np.ndarray, zone_records, pixel_area_km2: float):
    with rasterio.open(raster_path) as ds:
        data = ds.read(1, masked=True).astype(np.float32).filled(np.nan)
        valid_mask = np.isfinite(data) & (zone_array > 0)
        classified_mask = np.isin(data, CLASS_LEVELS) & valid_mask

    if not classified_mask.any():
        raise ValueError(
            f"{raster_path.name} contains no valid classified cells in the expected 1-5 range. "
            "This script summarizes graded class rasters rather than continuous-valued rasters."
        )

    rows = []
    china_values = data[classified_mask]
    rows.extend(
        build_rows_for_region(
            month=month,
            year=year,
            tif_name=raster_path.name,
            zone_id=0,
            zone_name="China",
            values=china_values,
            pixel_area_km2=pixel_area_km2,
        )
    )

    for zone in zone_records:
        zone_id = zone["zone_id"]
        zone_mask = classified_mask & (zone_array == zone_id)
        zone_values = data[zone_mask]
        rows.extend(
            build_rows_for_region(
                month=month,
                year=year,
                tif_name=raster_path.name,
                zone_id=zone_id,
                zone_name=zone["zone_name"],
                values=zone_values,
                pixel_area_km2=pixel_area_km2,
            )
        )

    return rows


def write_csv(rows, output_csv_path: Path):
    fieldnames = [
        "year",
        "month",
        "tif_name",
        "zone_id",
        "zone_name",
        "valid_pixel_count",
        "total_area_km2",
        "class_value",
        "class_name",
        "class_pixel_count",
        "class_area_km2",
        "class_area_fraction",
        "class_area_percent",
    ]

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_settings(config_path: str | None):
    config, root = load_workflow_config(config_path)
    section = config["compute_area_stats"]

    return {
        "shp_path": resolve_path(root, section["shp_path"]),
        "zone_name_field": section.get("zone_name_field", "zonename"),
        "input_dir": resolve_path(root, section["input_dir"]),
        "input_pattern": section.get("input_pattern", r"^class_mean_(?P<month>\d{2})\.tif$"),
        "output_csv_path": resolve_path(root, section["output_csv_path"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize monthly classified raster areas by geomorphic region.")
    parser.add_argument("--config", help="Optional path to workflow JSON config.")
    args = parser.parse_args()

    settings = load_settings(args.config)
    input_files, skipped = build_input_files(settings["input_dir"], settings["input_pattern"])
    ref_path = input_files[0][2]

    with rasterio.open(ref_path) as ref_ds:
        if ref_ds.crs is not None and ref_ds.crs.is_geographic:
            raise ValueError("The reference raster uses a geographic CRS; area_km2 requires a projected CRS in meters.")
        pixel_area_km2 = abs(ref_ds.res[0] * ref_ds.res[1]) / 1_000_000.0

    zone_array, zone_records = build_zone_raster(settings["shp_path"], settings["zone_name_field"], ref_path)
    all_rows = []
    for month, year, raster_path in input_files:
        all_rows.extend(compute_one_raster_stats(month, year, raster_path, zone_array, zone_records, pixel_area_km2))
        if year is None:
            print(f"Month {month:02d}: {raster_path.name}")
        else:
            print(f"{year}-{month:02d}: {raster_path.name}")

    write_csv(all_rows, settings["output_csv_path"])

    if skipped:
        print("Skipped extra files:")
        for name in skipped:
            print(f"  {name}")

    print(f"Output CSV: {settings['output_csv_path']}")


if __name__ == "__main__":
    main()
