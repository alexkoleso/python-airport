#!/usr/bin/env python3
"""
Convert a local .osm file into a simplified local 2D airport scene.

Coordinate logic
----------------
1. Read OSM and reproject to meters
2. Shift full scene to an initial local coordinate system
3. Optionally crop in that initial local frame
4. If crop is provided, re-zero cropped scene so crop origin becomes (0,0)
5. Simplify / classify / export in the post-crop local frame

This means:
- JSON object coordinates are ready for downstream placement
- scene bounds and crop window are consistent with the cropped scene
- preview coordinates match exported coordinates
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import osmnx as ox
import pandas as pd
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon, box, mapping
from shapely.ops import unary_union


# ============================================================
# Feature selection rules
# ============================================================

KEEP_BUILDING = True
KEEP_AEROWAY = True
KEEP_HIGHWAY = True
KEEP_RAILWAY = True
KEEP_LANDUSE = True
KEEP_NATURAL = True
KEEP_WATER = True

AEROWAY_KEEP = {"runway", "taxiway", "apron", "terminal"}

HIGHWAY_KEEP = {
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "service",
    "living_street",
}

RAILWAY_KEEP = {
    "rail",
    "light_rail",
    "monorail",
    "subway",
    "tram",
}

LANDUSE_KEEP = {"commercial", "industrial", "retail", "transportation", "airport"}
NATURAL_KEEP = {"water", "wetland", "wood"}
WATER_KEEP = {"pond", "lake", "basin"}


# ============================================================
# Width defaults for line buffering
# ============================================================

DEFAULT_ROAD_WIDTHS_M = {
    "motorway": 28.0,
    "trunk": 24.0,
    "primary": 18.0,
    "secondary": 14.0,
    "tertiary": 12.0,
    "unclassified": 10.0,
    "residential": 10.0,
    "service": 8.0,
    "living_street": 8.0,
}

DEFAULT_RUNWAY_WIDTH_M = 60.0
DEFAULT_TAXIWAY_WIDTH_M = 25.0
DEFAULT_APRON_LINE_WIDTH_M = 20.0
DEFAULT_RAILWAY_WIDTH_M = 4.0


# ============================================================
# Class behavior
# ============================================================

CONTEXT_ONLY_CLASSES = {
    "water",
    "terrain",
    "road_or_pavement",
    "runway",
    "taxiway",
    "apron",
}

EXTRUDABLE_CLASSES = {
    "terminal",
    "hangar",
    "building",
    "parking_garage",
    "control_tower",
    "radio_tower",
    "railway",
}

LABEL_CLASSES_DEFAULT = {
    "terminal",
    "hangar",
    "building",
    "parking_garage",
    "control_tower",
    "radio_tower",
}

LABEL_RAILWAYS = False
LABEL_CONTEXT = False


# ============================================================
# Export filtering
# ============================================================

GENERIC_BUILDING_MIN_AREA_M2 = 500.0
RAILWAY_MIN_AREA_M2 = 80.0
EXPORT_EXTRUDABLE_ONLY = True


# ============================================================
# Plot styling
# ============================================================

CLASS_STYLES: dict[str, dict[str, Any]] = {
    "terminal": {"color": "#8c6d5a", "edgecolor": "black", "alpha": 0.85},
    "hangar": {"color": "#9c8a7b", "edgecolor": "black", "alpha": 0.85},
    "building": {"color": "#8c6d5a", "edgecolor": "black", "alpha": 0.80},
    "parking_garage": {"color": "#9c8a7b", "edgecolor": "black", "alpha": 0.85},
    "control_tower": {"color": "#7a5f4f", "edgecolor": "black", "alpha": 0.90},
    "radio_tower": {"color": "#6b5649", "edgecolor": "black", "alpha": 0.90},
    "railway": {"color": "#666666", "edgecolor": "black", "alpha": 0.85},
    "runway": {"color": "#8d8da5", "edgecolor": "none", "alpha": 0.50},
    "taxiway": {"color": "#a8a8bf", "edgecolor": "none", "alpha": 0.45},
    "apron": {"color": "#b8b8c8", "edgecolor": "none", "alpha": 0.45},
    "road_or_pavement": {"color": "#dddddd", "edgecolor": "none", "alpha": 0.55},
    "water": {"color": "#9fc5d5", "edgecolor": "none", "alpha": 0.55},
    "terrain": {"color": "#c7ddb3", "edgecolor": "none", "alpha": 0.35},
    "other": {"color": "#cccccc", "edgecolor": "black", "alpha": 0.35},
}

EXTRUDABLE_LABEL_COLOR = "red"
CONTEXT_LABEL_COLOR = "#1f3a5f"


# ============================================================
# Config / metadata
# ============================================================

@dataclass
class SimplifyConfig:
    area_min_m2: float
    simplify_tol_m: float
    merge_touching_buildings: bool
    keep_only_buildings: bool
    road_default_width_m: float
    max_label_count: int
    label_clearance_m: float
    label_search_radius_m: float
    label_search_step_m: float


@dataclass
class CropInfo:
    crop_bounds_pre_shift_local_m: tuple[float, float, float, float] | None
    crop_bounds_post_shift_local_m: tuple[float, float, float, float] | None
    cropped_scene_origin_pre_shift_local_xy_m: tuple[float, float]
    has_crop: bool


# ============================================================
# Utility helpers
# ============================================================

def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def ensure_valid(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.buffer(0)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    return gdf


def flatten_multipolygons(geom: Polygon | MultiPolygon) -> list[Polygon]:
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [poly for poly in geom.geoms if not poly.is_empty]
    return []


def safe_value(row: pd.Series, key: str) -> Any:
    return row[key] if key in row and pd.notna(row[key]) else None


def road_width_from_highway(highway: Any, fallback_width_m: float) -> float:
    if highway is None:
        return fallback_width_m
    return float(DEFAULT_ROAD_WIDTHS_M.get(str(highway).lower(), fallback_width_m))


def default_extrude_flag(scene_class: str) -> bool:
    return scene_class in EXTRUDABLE_CLASSES


def shift_to_local_coordinates(gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, float, float]:
    """
    Shift scene so full-scene min bounds become (0,0).
    Returns shifted gdf and the global offsets that were removed.
    """
    gdf = gdf.copy()
    minx, miny, _, _ = gdf.total_bounds
    gdf["geometry"] = gdf.geometry.apply(
        lambda geom: affinity.translate(geom, xoff=-minx, yoff=-miny)
    )
    return gdf, float(minx), float(miny)


def shift_by_offsets(gdf: gpd.GeoDataFrame, xoff: float, yoff: float) -> gpd.GeoDataFrame:
    """
    Shift by explicit offsets.
    """
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.apply(
        lambda geom: affinity.translate(geom, xoff=-xoff, yoff=-yoff)
    )
    return gdf


def normalize_crop_bounds(
    xmin: float | None,
    ymin: float | None,
    xmax: float | None,
    ymax: float | None,
) -> tuple[float, float, float, float] | None:
    if any(v is None for v in (xmin, ymin, xmax, ymax)):
        return None

    xmin_f, xmax_f = sorted([float(xmin), float(xmax)])
    ymin_f, ymax_f = sorted([float(ymin), float(ymax)])

    if xmax_f <= xmin_f or ymax_f <= ymin_f:
        fail("Invalid crop bounds: xmax must be > xmin and ymax must be > ymin.")

    return xmin_f, ymin_f, xmax_f, ymax_f


def crop_and_rezero_local(
    gdf: gpd.GeoDataFrame,
    xmin: float | None,
    ymin: float | None,
    xmax: float | None,
    ymax: float | None,
) -> tuple[gpd.GeoDataFrame, CropInfo]:
    """
    Crop in current local coordinates.
    If crop exists, re-zero cropped scene so crop origin becomes (0,0).
    """
    crop_bounds = normalize_crop_bounds(xmin, ymin, xmax, ymax)

    if crop_bounds is None:
        return gdf.copy(), CropInfo(
            crop_bounds_pre_shift_local_m=None,
            crop_bounds_post_shift_local_m=None,
            cropped_scene_origin_pre_shift_local_xy_m=(0.0, 0.0),
            has_crop=False,
        )

    xmin_f, ymin_f, xmax_f, ymax_f = crop_bounds
    crop_geom = box(xmin_f, ymin_f, xmax_f, ymax_f)

    cropped = gpd.clip(gdf, crop_geom, keep_geom_type=False)
    cropped = ensure_valid(cropped)
    cropped = cropped[cropped.geometry.notna() & ~cropped.geometry.is_empty].copy()

    if cropped.empty:
        fail(
            "Local crop removed all features. "
            f"Crop box={list(crop_bounds)}, "
            f"scene bounds={list(map(float, gdf.total_bounds))}"
        )

    # Re-zero by crop origin, not by cropped min bounds.
    # This keeps downstream placement consistent with the requested crop window.
    cropped = shift_by_offsets(cropped, xmin_f, ymin_f)

    crop_info = CropInfo(
        crop_bounds_pre_shift_local_m=(xmin_f, ymin_f, xmax_f, ymax_f),
        crop_bounds_post_shift_local_m=(0.0, 0.0, xmax_f - xmin_f, ymax_f - ymin_f),
        cropped_scene_origin_pre_shift_local_xy_m=(xmin_f, ymin_f),
        has_crop=True,
    )
    return cropped, crop_info


# ============================================================
# Height parsing
# ============================================================

def parse_length_to_meters(value: Any) -> float | None:
    if value is None:
        return None

    s = str(value).strip().lower()
    if not s:
        return None

    s = s.replace(",", ".")
    s = s.replace("meters", "m").replace("meter", "m")
    s = s.replace("metres", "m").replace("metre", "m")

    ft_in = re.match(r"^\s*(\d+(?:\.\d+)?)\s*'\s*(\d+(?:\.\d+)?)?\s*\"?\s*$", s)
    if ft_in:
        ft = float(ft_in.group(1))
        inches = float(ft_in.group(2)) if ft_in.group(2) else 0.0
        return ft * 0.3048 + inches * 0.0254

    ft_only = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(ft|feet|foot)\s*$", s)
    if ft_only:
        return float(ft_only.group(1)) * 0.3048

    m_explicit = re.match(r"^\s*(\d+(?:\.\d+)?)\s*m\s*$", s)
    if m_explicit:
        return float(m_explicit.group(1))

    bare = re.match(r"^\s*(\d+(?:\.\d+)?)\s*$", s)
    if bare:
        return float(bare.group(1))

    return None


def parse_levels(value: Any) -> int | None:
    if value is None:
        return None
    s = str(value).strip()
    if re.fullmatch(r"\d+", s):
        return int(s)
    return None


def extract_height_info(row: pd.Series) -> tuple[float | None, int | None]:
    height_raw = safe_value(row, "height")
    levels_raw = safe_value(row, "building:levels")
    height_m = parse_length_to_meters(height_raw)
    levels = parse_levels(levels_raw)
    return height_m, levels


# ============================================================
# Classification
# ============================================================

def classify_feature(row: pd.Series) -> str:
    building = safe_value(row, "building")
    aeroway = safe_value(row, "aeroway")
    highway = safe_value(row, "highway")
    railway = safe_value(row, "railway")
    landuse = safe_value(row, "landuse")
    natural = safe_value(row, "natural")
    water = safe_value(row, "water")
    name = safe_value(row, "name")

    if building is not None:
        b = str(building).lower()
        n = str(name).lower() if name is not None else ""

        parking_words = ("garage", "parking", "car park")
        if any(word in n for word in parking_words) or b in {"parking", "garage"}:
            return "parking_garage"

        if b in {"terminal", "transportation"}:
            return "terminal"
        if b in {"hangar"}:
            return "hangar"
        if "control tower" in n or b in {"tower"}:
            return "control_tower"
        if "radio" in n and "tower" in n:
            return "radio_tower"
        return "building"

    if aeroway is not None:
        a = str(aeroway).lower()
        if a == "terminal":
            return "terminal"
        if a == "runway":
            return "runway"
        if a == "taxiway":
            return "taxiway"
        if a == "apron":
            return "apron"
        return "other"

    if railway is not None:
        return "railway"

    if highway is not None:
        return "road_or_pavement"

    if water is not None or natural == "water":
        return "water"

    if landuse is not None or natural is not None:
        return "terrain"

    return "other"


def feature_priority(scene_class: str) -> int:
    order = {
        "terminal": 0,
        "hangar": 1,
        "parking_garage": 2,
        "control_tower": 3,
        "radio_tower": 4,
        "building": 5,
        "railway": 6,
        "runway": 7,
        "taxiway": 8,
        "apron": 9,
        "road_or_pavement": 10,
        "water": 11,
        "terrain": 12,
        "other": 13,
    }
    return order.get(scene_class, 99)


def make_object_id(scene_class: str, index: int) -> str:
    prefix_map = {
        "terminal": "T",
        "hangar": "H",
        "building": "B",
        "parking_garage": "PG",
        "control_tower": "CT",
        "radio_tower": "RT",
        "railway": "RW",
        "runway": "R",
        "taxiway": "X",
        "apron": "A",
        "road_or_pavement": "P",
        "water": "W",
        "terrain": "G",
        "other": "O",
    }
    return f"{prefix_map.get(scene_class, 'O')}{index:03d}"


# ============================================================
# OSM loading and feature extraction
# ============================================================

def load_osm(osm_path: Path) -> gpd.GeoDataFrame:
    try:
        raw = ox.features_from_xml(str(osm_path))
    except Exception as exc:
        fail(f"Failed to read OSM XML via osmnx: {exc}")

    if raw.empty:
        fail("OSM file loaded but no features were found.")

    gdf = raw.reset_index(drop=False)
    if "geometry" not in gdf.columns:
        fail("OSM data has no geometry column.")

    return gpd.GeoDataFrame(gdf, geometry="geometry", crs=raw.crs)


def select_relevant_features(
    gdf: gpd.GeoDataFrame,
    keep_only_buildings: bool,
    road_default_width_m: float,
) -> gpd.GeoDataFrame:
    rows: list[dict[str, Any]] = []

    for _, row in gdf.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue

        geom_type = geometry.geom_type
        building = safe_value(row, "building")
        aeroway = safe_value(row, "aeroway")
        highway = safe_value(row, "highway")
        railway = safe_value(row, "railway")
        landuse = safe_value(row, "landuse")
        natural = safe_value(row, "natural")
        water = safe_value(row, "water")

        feature_class: str | None = None
        polygon_geometry = None

        if KEEP_BUILDING and building is not None and geom_type in {"Polygon", "MultiPolygon"}:
            feature_class = "building"
            polygon_geometry = geometry

        elif (
            not keep_only_buildings
            and KEEP_AEROWAY
            and aeroway is not None
            and str(aeroway).lower() in AEROWAY_KEEP
        ):
            aero = str(aeroway).lower()
            feature_class = "aeroway"

            if geom_type in {"Polygon", "MultiPolygon"}:
                polygon_geometry = geometry
            elif geom_type in {"LineString", "MultiLineString"}:
                if aero == "runway":
                    width_m = DEFAULT_RUNWAY_WIDTH_M
                elif aero == "taxiway":
                    width_m = DEFAULT_TAXIWAY_WIDTH_M
                else:
                    width_m = DEFAULT_APRON_LINE_WIDTH_M
                polygon_geometry = geometry.buffer(width_m / 2.0, cap_style=2, join_style=2)

        elif (
            not keep_only_buildings
            and KEEP_HIGHWAY
            and highway is not None
            and str(highway).lower() in HIGHWAY_KEEP
            and geom_type in {"LineString", "MultiLineString"}
        ):
            feature_class = "highway"
            width_m = road_width_from_highway(highway, road_default_width_m)
            polygon_geometry = geometry.buffer(width_m / 2.0, cap_style=2, join_style=2)

        elif (
            not keep_only_buildings
            and KEEP_RAILWAY
            and railway is not None
            and str(railway).lower() in RAILWAY_KEEP
            and geom_type in {"LineString", "MultiLineString"}
        ):
            feature_class = "railway"
            polygon_geometry = geometry.buffer(DEFAULT_RAILWAY_WIDTH_M / 2.0, cap_style=2, join_style=2)

        elif (
            not keep_only_buildings
            and KEEP_WATER
            and water is not None
            and str(water).lower() in WATER_KEEP
            and geom_type in {"Polygon", "MultiPolygon"}
        ):
            feature_class = "water"
            polygon_geometry = geometry

        elif (
            not keep_only_buildings
            and KEEP_NATURAL
            and natural is not None
            and str(natural).lower() in NATURAL_KEEP
            and geom_type in {"Polygon", "MultiPolygon"}
        ):
            feature_class = "natural"
            polygon_geometry = geometry

        elif (
            not keep_only_buildings
            and KEEP_LANDUSE
            and landuse is not None
            and str(landuse).lower() in LANDUSE_KEEP
            and geom_type in {"Polygon", "MultiPolygon"}
        ):
            feature_class = "landuse"
            polygon_geometry = geometry

        if feature_class is None or polygon_geometry is None:
            continue

        polygon_geometry = polygon_geometry.buffer(0)
        if polygon_geometry.is_empty:
            continue

        height_m, levels = extract_height_info(row)

        tags = {}
        for key in [
            "building",
            "aeroway",
            "highway",
            "railway",
            "landuse",
            "natural",
            "water",
            "name",
            "height",
            "building:levels",
            "amenity",
            "parking",
        ]:
            val = safe_value(row, key)
            if val is not None:
                tags[key] = str(val)

        for poly in flatten_multipolygons(polygon_geometry):
            rows.append(
                {
                    "geometry": poly,
                    "feature_class": feature_class,
                    "building": building,
                    "aeroway": aeroway,
                    "highway": highway,
                    "railway": railway,
                    "landuse": landuse,
                    "natural": natural,
                    "water": water,
                    "name": safe_value(row, "name"),
                    "source_tags": tags,
                    "height_m": height_m,
                    "building_levels": levels,
                }
            )

    if not rows:
        fail("No relevant features found after filtering.")

    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=gdf.crs)
    return ensure_valid(out)


# ============================================================
# Simplification / filtering / IDs
# ============================================================

def merge_touching_buildings_if_requested(gdf: gpd.GeoDataFrame, merge_enabled: bool) -> gpd.GeoDataFrame:
    if not merge_enabled:
        return gdf

    gdf = gdf.copy()
    building_gdf = gdf[gdf["feature_class"] == "building"].copy()
    others = gdf[gdf["feature_class"] != "building"].copy()

    if building_gdf.empty:
        return gdf

    merged = unary_union(list(building_gdf.geometry))
    merged_rows: list[dict[str, Any]] = []

    for poly in flatten_multipolygons(merged):
        merged_rows.append(
            {
                "geometry": poly,
                "feature_class": "building",
                "building": "merged",
                "aeroway": None,
                "highway": None,
                "railway": None,
                "landuse": None,
                "natural": None,
                "water": None,
                "name": None,
                "source_tags": {"building": "merged"},
                "height_m": None,
                "building_levels": None,
            }
        )

    merged_gdf = gpd.GeoDataFrame(merged_rows, geometry="geometry", crs=gdf.crs)
    merged_gdf["area_m2"] = merged_gdf.geometry.area

    out = pd.concat([merged_gdf, others], ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=gdf.crs)
    return ensure_valid(out)


def prepare_scene_full(gdf: gpd.GeoDataFrame, cfg: SimplifyConfig) -> gpd.GeoDataFrame:
    gdf = gdf.copy()

    gdf["geometry"] = gdf.geometry.simplify(cfg.simplify_tol_m, preserve_topology=True)
    gdf = ensure_valid(gdf)

    gdf["area_m2"] = gdf.geometry.area
    gdf = gdf[gdf["area_m2"] >= cfg.area_min_m2].copy()

    if gdf.empty:
        fail("All geometries were removed by area filtering. Reduce --area-min-m2.")

    gdf = merge_touching_buildings_if_requested(gdf, cfg.merge_touching_buildings)

    gdf["scene_class"] = gdf.apply(classify_feature, axis=1)
    gdf["priority"] = gdf["scene_class"].map(feature_priority)
    gdf["area_m2"] = gdf.geometry.area

    return gdf


def filter_export_objects(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()

    if EXPORT_EXTRUDABLE_ONLY:
        gdf = gdf[gdf["scene_class"].isin(EXTRUDABLE_CLASSES)].copy()

    if gdf.empty:
        return gdf

    generic_buildings = (gdf["scene_class"] == "building") & (gdf["area_m2"] < GENERIC_BUILDING_MIN_AREA_M2)
    gdf = gdf[~generic_buildings].copy()

    tiny_rail = (gdf["scene_class"] == "railway") & (gdf["area_m2"] < RAILWAY_MIN_AREA_M2)
    gdf = gdf[~tiny_rail].copy()

    return gdf


def assign_object_ids(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.sort_values(["priority", "area_m2"], ascending=[True, False]).reset_index(drop=True).copy()

    counters: dict[str, int] = {}
    object_ids: list[str] = []

    for _, row in gdf.iterrows():
        scene_class = row["scene_class"]
        counters[scene_class] = counters.get(scene_class, 0) + 1
        object_ids.append(make_object_id(scene_class, counters[scene_class]))

    gdf["object_id"] = object_ids
    return gdf


# ============================================================
# JSON export
# ============================================================

def row_to_record(row: pd.Series) -> dict[str, Any]:
    geom = row.geometry
    centroid = geom.centroid
    minx, miny, maxx, maxy = geom.bounds
    scene_class = row["scene_class"]

    return {
        "id": row["object_id"],
        "class": scene_class,
        "source_feature_class": row["feature_class"],
        "area_m2": float(geom.area),
        "centroid_m": [float(centroid.x), float(centroid.y)],
        "bbox_m": [float(minx), float(miny), float(maxx), float(maxy)],
        "geometry": mapping(geom),
        "source_tags": row["source_tags"],
        "extrude": default_extrude_flag(scene_class),
        "context_only": not default_extrude_flag(scene_class),
        "height_m": row["height_m"],
        "building_levels": row["building_levels"],
    }


def save_scene_json(
    gdf: gpd.GeoDataFrame,
    out_path: Path,
    exported_global_origin_xy_m: tuple[float, float],
    crop_info: CropInfo,
) -> None:
    records = [row_to_record(row) for _, row in gdf.iterrows()]

    scene_bounds = list(map(float, gdf.total_bounds))

    # Recommended downstream domain reference.
    # If crop exists, use full crop window, not just occupied geometry bounds.
    if crop_info.has_crop and crop_info.crop_bounds_post_shift_local_m is not None:
        recommended_domain_bounds = list(map(float, crop_info.crop_bounds_post_shift_local_m))
    else:
        recommended_domain_bounds = scene_bounds

    payload = {
        "coordinate_system": "cropped_local_scene_xy_m" if crop_info.has_crop else "local_scene_xy_m",
        "units": "meters",
        "exported_global_origin_xy_m": [
            float(exported_global_origin_xy_m[0]),
            float(exported_global_origin_xy_m[1]),
        ],
        "crop_bounds_pre_shift_local_m": (
            list(map(float, crop_info.crop_bounds_pre_shift_local_m))
            if crop_info.crop_bounds_pre_shift_local_m is not None else None
        ),
        "crop_bounds_post_shift_local_m": (
            list(map(float, crop_info.crop_bounds_post_shift_local_m))
            if crop_info.crop_bounds_post_shift_local_m is not None else None
        ),
        "cropped_scene_origin_pre_shift_local_xy_m": [
            float(crop_info.cropped_scene_origin_pre_shift_local_xy_m[0]),
            float(crop_info.cropped_scene_origin_pre_shift_local_xy_m[1]),
        ],
        "scene_bounds_m": scene_bounds,
        "recommended_domain_bounds_m": recommended_domain_bounds,
        "object_count": len(records),
        "objects": records,
    }

    out_path.write_text(json.dumps(payload, indent=2))


def save_geojson(gdf: gpd.GeoDataFrame, out_path: Path) -> None:
    export = gdf[["object_id", "scene_class", "feature_class", "area_m2", "geometry"]].copy()
    export.to_file(out_path, driver="GeoJSON")


# ============================================================
# Label placement / plotting
# ============================================================

def point_clear(x: float, y: float, placed: list[tuple[float, float]], clearance_m: float) -> bool:
    for px, py in placed:
        dx = x - px
        dy = y - py
        if (dx * dx + dy * dy) ** 0.5 < clearance_m:
            return False
    return True


def find_label_position(
    geom: Polygon,
    placed: list[tuple[float, float]],
    clearance_m: float,
    search_radius_m: float,
    search_step_m: float,
) -> tuple[float, float] | None:
    rep = geom.representative_point()

    if point_clear(rep.x, rep.y, placed, clearance_m):
        return rep.x, rep.y

    radius = search_step_m
    while radius <= search_radius_m:
        num_angles = max(12, int(2 * math.pi * radius / max(search_step_m, 1.0)))
        for i in range(num_angles):
            theta = 2.0 * math.pi * i / num_angles
            x = rep.x + radius * math.cos(theta)
            y = rep.y + radius * math.sin(theta)
            candidate = Point(x, y)

            if geom.contains(candidate) and point_clear(x, y, placed, clearance_m):
                return x, y

        radius += search_step_m

    return None


def plot_scene(
    gdf: gpd.GeoDataFrame,
    out_path: Path,
    max_label_count: int,
    label_clearance_m: float,
    label_search_radius_m: float,
    label_search_step_m: float,
    crop_bounds: tuple[float, float, float, float] | None = None,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Warning: preview plot skipped because matplotlib could not be imported: {exc}")
        return

    fig, ax = plt.subplots(figsize=(10, 10))

    ordered_classes = list(dict.fromkeys(gdf["scene_class"].tolist()))
    for scene_class in ordered_classes:
        subset = gdf[gdf["scene_class"] == scene_class]
        style = CLASS_STYLES.get(scene_class, CLASS_STYLES["other"])
        subset.plot(
            ax=ax,
            color=style["color"],
            edgecolor=style["edgecolor"],
            alpha=style["alpha"],
            linewidth=0.6,
        )

    label_classes = set(LABEL_CLASSES_DEFAULT)
    if LABEL_RAILWAYS:
        label_classes.add("railway")
    if LABEL_CONTEXT:
        label_classes.update(CONTEXT_ONLY_CLASSES)

    label_df = gdf[gdf["scene_class"].isin(label_classes)].copy()
    label_df = label_df.sort_values("area_m2", ascending=False).head(max_label_count)

    placed: list[tuple[float, float]] = []

    for _, row in label_df.iterrows():
        pos = find_label_position(
            row.geometry,
            placed,
            clearance_m=label_clearance_m,
            search_radius_m=label_search_radius_m,
            search_step_m=label_search_step_m,
        )
        if pos is None:
            continue

        x, y = pos
        scene_class = row["scene_class"]
        label_color = EXTRUDABLE_LABEL_COLOR if default_extrude_flag(scene_class) else CONTEXT_LABEL_COLOR

        ax.text(
            x,
            y,
            row["object_id"],
            fontsize=6,
            ha="center",
            va="center",
            color=label_color,
            fontweight="normal",
            alpha=0.9,
            bbox=dict(
                boxstyle="round,pad=0.05",
                facecolor="white",
                edgecolor="none",
                alpha=0.35,
            ),
        )
        placed.append((x, y))

    if crop_bounds is not None:
        xmin, ymin, xmax, ymax = crop_bounds
        ax.plot(
            [xmin, xmax, xmax, xmin, xmin],
            [ymin, ymin, ymax, ymax, ymin],
            linestyle="--",
            linewidth=1.2,
            color="black",
            alpha=0.8,
        )
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
    else:
        minx, miny, maxx, maxy = gdf.total_bounds
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)

    ax.set_title("Simplified Scene Preview (Local Coordinates)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.ticklabel_format(style="plain", axis="both", useOffset=False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


# ============================================================
# CLI summary
# ============================================================

def print_summary(gdf: gpd.GeoDataFrame, max_rows: int = 100) -> None:
    show = gdf.sort_values(["priority", "area_m2"], ascending=[True, False]).head(max_rows)

    print("\nExported object summary:")
    for _, row in show.iterrows():
        minx, miny, maxx, maxy = row.geometry.bounds
        print(
            f"  {row['object_id']:>7} | "
            f"{row['scene_class']:<16} | "
            f"area={row['area_m2']:10.1f} m^2 | "
            f"height_m={str(row['height_m']):<8} | "
            f"levels={str(row['building_levels']):<4} | "
            f"bbox=[{minx:7.1f}, {miny:7.1f}, {maxx:7.1f}, {maxy:7.1f}]"
        )


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert raw OSM XML into a simplified local 2D airport scene.")

    parser.add_argument("osm_path", type=Path, help="Path to local .osm file")
    parser.add_argument("--outdir", type=Path, default=Path("scene_out"), help="Output directory")

    parser.add_argument("--crop-xmin", type=float, default=None, help="Local crop min x in meters")
    parser.add_argument("--crop-ymin", type=float, default=None, help="Local crop min y in meters")
    parser.add_argument("--crop-xmax", type=float, default=None, help="Local crop max x in meters")
    parser.add_argument("--crop-ymax", type=float, default=None, help="Local crop max y in meters")

    parser.add_argument("--area-min-m2", type=float, default=120.0, help="Discard polygons smaller than this area")
    parser.add_argument("--simplify-tol-m", type=float, default=2.0, help="Geometry simplification tolerance in meters")
    parser.add_argument("--merge-touching-buildings", action="store_true", help="Merge touching/intersecting building polygons")
    parser.add_argument("--keep-only-buildings", action="store_true", help="Ignore roads/runways/terrain and keep only buildings")
    parser.add_argument("--road-default-width-m", type=float, default=10.0, help="Fallback width used when buffering road line features")

    parser.add_argument("--max-label-count", type=int, default=250, help="Maximum number of labels")
    parser.add_argument("--label-clearance-m", type=float, default=45.0, help="Minimum spacing between labels")
    parser.add_argument("--label-search-radius-m", type=float, default=100.0, help="Max radius for searching label positions")
    parser.add_argument("--label-search-step-m", type=float, default=8.0, help="Step size for searching label positions")

    parser.add_argument("--save-geojson", action="store_true", help="Also export simplified scene as GeoJSON")
    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()

    if not args.osm_path.exists():
        fail(f"OSM file does not exist: {args.osm_path}")

    args.outdir.mkdir(parents=True, exist_ok=True)

    cfg = SimplifyConfig(
        area_min_m2=args.area_min_m2,
        simplify_tol_m=args.simplify_tol_m,
        merge_touching_buildings=args.merge_touching_buildings,
        keep_only_buildings=args.keep_only_buildings,
        road_default_width_m=args.road_default_width_m,
        max_label_count=args.max_label_count,
        label_clearance_m=args.label_clearance_m,
        label_search_radius_m=args.label_search_radius_m,
        label_search_step_m=args.label_search_step_m,
    )

    print("[1/7] Loading OSM...")
    gdf = load_osm(args.osm_path)

    print("[2/7] Reprojecting to meters...")
    gdf = gdf.to_crs(epsg=3857)

    print("[3/7] Selecting relevant features...")
    gdf = select_relevant_features(
        gdf,
        keep_only_buildings=cfg.keep_only_buildings,
        road_default_width_m=cfg.road_default_width_m,
    )

    print("[4/7] Converting full scene to local coordinates...")
    gdf, exported_global_origin_x, exported_global_origin_y = shift_to_local_coordinates(gdf)

    print("[5/7] Applying crop and recalibrating local coordinates...")
    gdf, crop_info = crop_and_rezero_local(
        gdf,
        args.crop_xmin,
        args.crop_ymin,
        args.crop_xmax,
        args.crop_ymax,
    )

    print("[6/7] Simplifying / classifying...")
    gdf_full = prepare_scene_full(gdf, cfg)

    gdf_preview = assign_object_ids(gdf_full.copy())

    gdf_export = filter_export_objects(gdf_full.copy())
    if gdf_export.empty:
        fail("All objects were filtered out before export. Relax filtering or adjust crop.")
    gdf_export = assign_object_ids(gdf_export)

    print("[7/7] Writing outputs...")
    scene_json_path = args.outdir / "scene_2d.json"
    preview_path = args.outdir / "scene_preview.png"

    save_scene_json(
        gdf_export,
        scene_json_path,
        exported_global_origin_xy_m=(exported_global_origin_x, exported_global_origin_y),
        crop_info=crop_info,
    )

    plot_scene(
        gdf_preview,
        preview_path,
        max_label_count=cfg.max_label_count,
        label_clearance_m=cfg.label_clearance_m,
        label_search_radius_m=cfg.label_search_radius_m,
        label_search_step_m=cfg.label_search_step_m,
        crop_bounds=crop_info.crop_bounds_post_shift_local_m,
    )

    if args.save_geojson:
        save_geojson(gdf_export, args.outdir / "scene_simplified.geojson")

    print_summary(gdf_export)

    print("\nDone.")
    print(f"  Preview objects: {len(gdf_preview)}")
    print(f"  Exported objects: {len(gdf_export)}")
    print(f"  Exported scene global origin -> local (0,0): [{exported_global_origin_x:.3f}, {exported_global_origin_y:.3f}] m")
    print(f"  Crop bounds pre-shift local: {crop_info.crop_bounds_pre_shift_local_m}")
    print(f"  Crop bounds post-shift local: {crop_info.crop_bounds_post_shift_local_m}")
    print(f"  Cropped scene origin in pre-shift local frame: {crop_info.cropped_scene_origin_pre_shift_local_xy_m}")
    print(f"  Final preview bounds [xmin, ymin, xmax, ymax]: {list(map(float, gdf_preview.total_bounds))}")
    print(f"  Preview: {preview_path}")
    print(f"  Scene JSON: {scene_json_path}")
    if args.save_geojson:
        print(f"  GeoJSON: {args.outdir / 'scene_simplified.geojson'}")


if __name__ == "__main__":
    main()