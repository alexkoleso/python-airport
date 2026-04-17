#!/usr/bin/env python3
"""
Convert a local .osm file into a simplified local 2D airport scene.

Design:
- Read OSM and reproject to meters internally
- Immediately shift the full exported scene so its min corner is at local (0,0)
- Perform all user-facing cropping in LOCAL coordinates
- Simplify and classify the cropped scene
- Shift the final cropped scene again so the final output starts at local (0,0)

This keeps the workflow focused on relative/local placement and sizing, not Earth coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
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
DEFAULT_RAILWAY_WIDTH_M = 8.0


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
    "control_tower",
    "radio_tower",
    "railway",
}

LABEL_CLASSES_DEFAULT = {
    "terminal",
    "hangar",
    "building",
    "control_tower",
    "radio_tower",
}

LABEL_RAILWAYS = False
LABEL_CONTEXT = False


# ============================================================
# Plot styling
# ============================================================

CLASS_STYLES: dict[str, dict[str, Any]] = {
    "terminal": {"color": "#8c6d5a", "edgecolor": "black", "alpha": 0.85},
    "hangar": {"color": "#9c8a7b", "edgecolor": "black", "alpha": 0.85},
    "building": {"color": "#8c6d5a", "edgecolor": "black", "alpha": 0.80},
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
# Config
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


# ============================================================
# Utility helpers
# ============================================================

def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def ensure_valid(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.buffer(0)
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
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


def default_height_m(scene_class: str) -> float | None:
    if scene_class in CONTEXT_ONLY_CLASSES:
        return 0.0
    return None


def shift_to_local_coordinates(gdf: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, float, float]:
    """Shift geometry so the scene minimum corner becomes (0,0)."""
    gdf = gdf.copy()
    minx, miny, _, _ = gdf.total_bounds
    gdf["geometry"] = gdf.geometry.apply(lambda geom: affinity.translate(geom, xoff=-minx, yoff=-miny))
    return gdf, float(minx), float(miny)


def maybe_crop_local(
    gdf: gpd.GeoDataFrame,
    xmin: float | None,
    ymin: float | None,
    xmax: float | None,
    ymax: float | None,
) -> gpd.GeoDataFrame:
    """Crop in LOCAL coordinates."""
    if any(v is None for v in [xmin, ymin, xmax, ymax]):
        return gdf

    crop_geom = box(xmin, ymin, xmax, ymax)
    cropped = gdf[gdf.intersects(crop_geom)].copy()

    if cropped.empty:
        fail("Local crop removed all features. Adjust crop bounds.")

    cropped["geometry"] = cropped.geometry.intersection(crop_geom)
    cropped = ensure_valid(cropped)
    cropped = cropped[~cropped.geometry.is_empty].copy()

    if cropped.empty:
        fail("Local crop intersection produced no valid geometries.")

    return cropped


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
        "control_tower": 2,
        "radio_tower": 3,
        "building": 4,
        "railway": 5,
        "runway": 6,
        "taxiway": 7,
        "apron": 8,
        "road_or_pavement": 9,
        "water": 10,
        "terrain": 11,
        "other": 12,
    }
    return order.get(scene_class, 99)


def make_object_id(scene_class: str, index: int) -> str:
    prefix_map = {
        "terminal": "T",
        "hangar": "H",
        "building": "B",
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
        "height_m": default_height_m(scene_class),
    }


def save_scene_json(
    gdf: gpd.GeoDataFrame,
    out_path: Path,
    exported_global_origin_xy_m: tuple[float, float],
    pre_crop_local_origin_xy_m: tuple[float, float],
) -> None:
    records = [row_to_record(row) for _, row in gdf.iterrows()]
    payload = {
        "coordinate_system": "local_scene_xy_m",
        "units": "meters",
        "exported_global_origin_xy_m": [
            exported_global_origin_xy_m[0],
            exported_global_origin_xy_m[1],
        ],
        "pre_crop_local_origin_xy_m": [
            pre_crop_local_origin_xy_m[0],
            pre_crop_local_origin_xy_m[1],
        ],
        "object_count": len(records),
        "scene_bounds_m": list(map(float, gdf.total_bounds)),
        "objects": records,
    }
    out_path.write_text(json.dumps(payload, indent=2))


def save_geojson(gdf: gpd.GeoDataFrame, out_path: Path) -> None:
    export = gdf[["object_id", "scene_class", "feature_class", "area_m2", "geometry"]].copy()
    export.to_file(out_path, driver="GeoJSON")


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

        elif not keep_only_buildings and KEEP_AEROWAY and aeroway is not None and str(aeroway).lower() in AEROWAY_KEEP:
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

        tags = {}
        for key in ["building", "aeroway", "highway", "railway", "landuse", "natural", "water", "name"]:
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
                }
            )

    if not rows:
        fail("No relevant features found after filtering.")

    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=gdf.crs)
    return ensure_valid(out)


# ============================================================
# Simplification and ID assignment
# ============================================================

def simplify_features(gdf: gpd.GeoDataFrame, cfg: SimplifyConfig) -> gpd.GeoDataFrame:
    gdf = gdf.copy()

    gdf["geometry"] = gdf.geometry.simplify(cfg.simplify_tol_m, preserve_topology=True)
    gdf = ensure_valid(gdf)

    gdf["area_m2"] = gdf.geometry.area
    gdf = gdf[gdf["area_m2"] >= cfg.area_min_m2].copy()

    if gdf.empty:
        fail("All geometries were removed by area filtering. Reduce --area-min-m2.")

    if cfg.merge_touching_buildings:
        building_gdf = gdf[gdf["feature_class"] == "building"].copy()
        others = gdf[gdf["feature_class"] != "building"].copy()

        if not building_gdf.empty:
            merged = unary_union(list(building_gdf.geometry))
            merged_rows = []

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
                    }
                )

            building_gdf = gpd.GeoDataFrame(merged_rows, geometry="geometry", crs=gdf.crs)
            building_gdf["area_m2"] = building_gdf.geometry.area

            gdf = pd.concat([building_gdf, others], ignore_index=True)
            gdf = gpd.GeoDataFrame(
                gdf,
                geometry="geometry",
                crs=others.crs if not others.empty else building_gdf.crs,
            )
            gdf = ensure_valid(gdf)

    # Merge rail segments into larger rail objects.
    railway_gdf = gdf[gdf["feature_class"] == "railway"].copy()
    non_railway = gdf[gdf["feature_class"] != "railway"].copy()

    if not railway_gdf.empty:
        merged = unary_union(list(railway_gdf.geometry))
        merged_rows = []

        for poly in flatten_multipolygons(merged):
            merged_rows.append(
                {
                    "geometry": poly,
                    "feature_class": "railway",
                    "building": None,
                    "aeroway": None,
                    "highway": None,
                    "railway": "merged",
                    "landuse": None,
                    "natural": None,
                    "water": None,
                    "name": None,
                    "source_tags": {"railway": "merged"},
                }
            )

        railway_gdf = gpd.GeoDataFrame(merged_rows, geometry="geometry", crs=gdf.crs)
        railway_gdf["area_m2"] = railway_gdf.geometry.area

        gdf = pd.concat([non_railway, railway_gdf], ignore_index=True)
        gdf = gpd.GeoDataFrame(
            gdf,
            geometry="geometry",
            crs=non_railway.crs if not non_railway.empty else railway_gdf.crs,
        )
        gdf = ensure_valid(gdf)

    gdf["scene_class"] = gdf.apply(classify_feature, axis=1)
    gdf["priority"] = gdf["scene_class"].map(feature_priority)
    gdf["area_m2"] = gdf.geometry.area
    gdf = gdf.sort_values(["priority", "area_m2"], ascending=[True, False]).reset_index(drop=True)

    counters: dict[str, int] = {}
    object_ids = []

    for _, row in gdf.iterrows():
        scene_class = row["scene_class"]
        counters[scene_class] = counters.get(scene_class, 0) + 1
        object_ids.append(make_object_id(scene_class, counters[scene_class]))

    gdf["object_id"] = object_ids
    return gdf


# ============================================================
# Label placement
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


# ============================================================
# Plotting
# ============================================================

def plot_scene(
    gdf: gpd.GeoDataFrame,
    out_path: Path,
    max_label_count: int,
    label_clearance_m: float,
    label_search_radius_m: float,
    label_search_step_m: float,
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

    print("\nObject summary:")
    for _, row in show.iterrows():
        minx, miny, maxx, maxy = row.geometry.bounds
        scene_class = row["scene_class"]
        print(
            f"  {row['object_id']:>6} | "
            f"{scene_class:<16} | "
            f"extrude={str(default_extrude_flag(scene_class)):<5} | "
            f"area={row['area_m2']:10.1f} m^2 | "
            f"bbox=[{minx:7.1f}, {miny:7.1f}, {maxx:7.1f}, {maxy:7.1f}]"
        )


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert raw OSM XML into a simplified local 2D airport scene.")

    parser.add_argument("osm_path", type=Path, help="Path to local .osm file")
    parser.add_argument("--outdir", type=Path, default=Path("scene_out"), help="Output directory")

    # LOCAL crop arguments only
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

    # First normalization: full exported scene -> local coordinates
    print("[4/7] Converting exported scene to local coordinates...")
    gdf, exported_global_origin_x, exported_global_origin_y = shift_to_local_coordinates(gdf)

    # Local crop in local scene coordinates
    print("[5/7] Applying local crop...")
    gdf = maybe_crop_local(
        gdf,
        args.crop_xmin,
        args.crop_ymin,
        args.crop_xmax,
        args.crop_ymax,
    )

    print("[6/7] Simplifying / classifying...")
    gdf = simplify_features(gdf, cfg)

    # Final normalization: cropped scene -> local coordinates
    print("[7/7] Shifting final cropped scene to local origin...")
    gdf, cropped_local_origin_x, cropped_local_origin_y = shift_to_local_coordinates(gdf)

    scene_json_path = args.outdir / "scene_2d.json"
    preview_path = args.outdir / "scene_preview.png"

    save_scene_json(
        gdf,
        scene_json_path,
        exported_global_origin_xy_m=(exported_global_origin_x, exported_global_origin_y),
        pre_crop_local_origin_xy_m=(cropped_local_origin_x, cropped_local_origin_y),
    )
    plot_scene(
        gdf,
        preview_path,
        max_label_count=cfg.max_label_count,
        label_clearance_m=cfg.label_clearance_m,
        label_search_radius_m=cfg.label_search_radius_m,
        label_search_step_m=cfg.label_search_step_m,
    )

    if args.save_geojson:
        save_geojson(gdf, args.outdir / "scene_simplified.geojson")

    print_summary(gdf)

    print("\nDone.")
    print(f"  Objects: {len(gdf)}")
    print(f"  Exported scene global origin -> local (0,0): [{exported_global_origin_x:.3f}, {exported_global_origin_y:.3f}] m")
    print(f"  Final cropped scene pre-shift local origin -> local (0,0): [{cropped_local_origin_x:.3f}, {cropped_local_origin_y:.3f}] m")
    print(f"  Final local scene bounds [xmin, ymin, xmax, ymax]: {list(map(float, gdf.total_bounds))}")
    print(f"  Preview: {preview_path}")
    print(f"  Scene JSON: {scene_json_path}")
    if args.save_geojson:
        print(f"  GeoJSON: {args.outdir / 'scene_simplified.geojson'}")


if __name__ == "__main__":
    main()