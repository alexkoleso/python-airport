#!/usr/bin/env python3
"""
Generate waLBerla Body objects from scene_2d.json.

Conventions
-----------
- scene_2d.json geometry is in physical meters
- lx, ly, lz are physical domain lengths in meters
- dx is physical meters per cell
- x,y = horizontal plane
- z = height

Height logic
------------
1. If height_m exists in JSON, use it directly
2. Else if building_levels exists, estimate height from levels
3. Else fall back to class-based defaults / heuristics

Geometry policy
---------------
- terminal / hangar / parking_garage / building:
    preserve footprint shape using polygon rasterization -> merged rectangles
- railway:
    coarse stair-step boxes
- control_tower:
    shaft cylinder + top cylinder
- radio_tower:
    one cylinder
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from shapely import affinity
from shapely.geometry import Polygon, box, shape


HEIGHTS_M = {
    "terminal": 22.0,
    "hangar": 14.0,
    "building": 8.0,
    "parking_garage": 16.0,
    "control_tower": 105.0,
    "radio_tower": 40.0,
    "railway": 3.0,
}

LEVEL_HEIGHT_M = {
    "building": 3.5,
    "terminal": 4.0,
    "hangar": 5.0,
    "parking_garage": 3.4,
}

CONTROL_TOWER_SHAFT_RADIUS_M = 5.0
CONTROL_TOWER_TOP_RADIUS_M = 10.0
CONTROL_TOWER_TOP_HEIGHT_M = 8.0
RADIO_TOWER_RADIUS_M = 1.5

MIN_RADIUS_CELLS = 2
MIN_FILL_FRACTION = 0.15
POLYGON_SHRINK_FACTOR = 0.35
MAX_RECT_CELLS_X = 12
MAX_RECT_CELLS_Y = 12
RAIL_STEP_CELLS = 2

EXTRUDABLE_CLASSES = {
    "terminal",
    "hangar",
    "building",
    "parking_garage",
    "control_tower",
    "radio_tower",
    "railway",
}

STAIR_STEP_CLASSES = {
    "railway",
}


@dataclass
class BoxLU:
    source_id: Any
    klass: str
    min_lu: tuple[int, int, int]
    max_lu: tuple[int, int, int]


@dataclass
class CylinderLU:
    source_id: Any
    klass: str
    min_lu: tuple[int, int, int]
    max_lu: tuple[int, int, int]
    radius_lu: int


def load_scene(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def ceil_div_length(length_m: float, dx: float) -> int:
    return int(math.ceil(length_m / dx))


def floor_index(x_m: float, dx: float) -> int:
    return int(math.floor(x_m / dx))


def ceil_index(x_m: float, dx: float) -> int:
    return int(math.ceil(x_m / dx))


def round_index(x_m: float, dx: float) -> int:
    return int(round(x_m / dx))


def effective_radius_m(radius_m: float, dx: float) -> float:
    return max(radius_m, MIN_RADIUS_CELLS * dx)


def centered_offset(scene: dict[str, Any], lx: float, ly: float) -> tuple[float, float]:
    sxmin, symin, sxmax, symax = scene["scene_bounds_m"]

    scene_cx = 0.5 * (sxmin + sxmax)
    scene_cy = 0.5 * (symin + symax)

    domain_cx = 0.5 * lx
    domain_cy = 0.5 * ly

    return domain_cx - scene_cx, domain_cy - scene_cy

def classify_as_parking(obj: dict[str, Any]) -> bool:
    tags = {k.lower(): str(v).lower() for k, v in obj.get("source_tags", {}).items()}
    klass = obj.get("class", "")
    name = tags.get("name", "")
    building = tags.get("building", "")
    parking = tags.get("parking", "")
    amenity = tags.get("amenity", "")

    if klass == "parking_garage":
        return True
    if any(word in name for word in ("garage", "parking", "car park")):
        return True
    if building in {"parking", "garage"}:
        return True
    if parking in {"multi-storey", "surface", "underground"}:
        return True
    if amenity == "parking":
        return True
    return False


def object_height_m(obj: dict[str, Any], klass: str) -> float:
    h = obj.get("height_m")
    if h is not None and h > 0:
        return float(h)

    levels = obj.get("building_levels")
    if levels is not None and isinstance(levels, int) and levels > 0:
        level_h = LEVEL_HEIGHT_M.get(klass, LEVEL_HEIGHT_M["building"])
        return levels * level_h

    if klass == "building":
        area = float(obj.get("area_m2", 0.0))
        if area < 500.0:
            return 6.0
        if area < 2000.0:
            return 8.0
        return 12.0

    return HEIGHTS_M[klass]


def should_preserve_shape(obj: dict[str, Any], klass: str) -> bool:
    if klass in {"terminal", "hangar", "parking_garage", "building"}:
        return True
    return False


def rectangle_merge(
    cells: set[tuple[int, int]],
    max_rect_x: int = MAX_RECT_CELLS_X,
    max_rect_y: int = MAX_RECT_CELLS_Y,
) -> list[tuple[int, int, int, int]]:
    rects: list[tuple[int, int, int, int]] = []
    remaining = set(cells)

    while remaining:
        x0, y0 = min(remaining, key=lambda p: (p[1], p[0]))

        width = 1
        while (x0 + width, y0) in remaining and width < max_rect_x:
            width += 1

        height = 1
        while height < max_rect_y:
            y = y0 + height
            row_ok = all((x, y) in remaining for x in range(x0, x0 + width))
            if not row_ok:
                break
            height += 1

        for y in range(y0, y0 + height):
            for x in range(x0, x0 + width):
                remaining.remove((x, y))

        rects.append((x0, y0, x0 + width, y0 + height))

    return rects


def cell_is_filled(footprint, cell_poly: Polygon, min_fill_fraction: float) -> bool:
    inter = footprint.intersection(cell_poly)
    if inter.is_empty:
        return False
    if footprint.contains(cell_poly.centroid):
        return True
    return inter.area >= min_fill_fraction * cell_poly.area


def footprint_to_cells(footprint, dx: float, nx: int, ny: int) -> set[tuple[int, int]]:
    if footprint.is_empty:
        return set()

    minx, miny, maxx, maxy = footprint.bounds
    ix0 = max(0, floor_index(minx, dx))
    iy0 = max(0, floor_index(miny, dx))
    ix1 = min(nx, ceil_index(maxx, dx))
    iy1 = min(ny, ceil_index(maxy, dx))

    filled: set[tuple[int, int]] = set()
    for iy in range(iy0, iy1):
        y0 = iy * dx
        y1 = (iy + 1) * dx
        for ix in range(ix0, ix1):
            x0 = ix * dx
            x1 = (ix + 1) * dx
            cell_poly = box(x0, y0, x1, y1)
            if cell_is_filled(footprint, cell_poly, MIN_FILL_FRACTION):
                filled.add((ix, iy))
    return filled


def apply_polygon_shrink(geom, dx: float):
    shrink = POLYGON_SHRINK_FACTOR * dx
    if shrink <= 0.0:
        return geom
    shrunk = geom.buffer(-shrink)
    if shrunk.is_empty:
        return geom
    return shrunk


def coarsen_cells(cells: set[tuple[int, int]], step_cells: int) -> set[tuple[int, int]]:
    if step_cells <= 1:
        return set(cells)
    return {(ix // step_cells, iy // step_cells) for ix, iy in cells}


def coarse_rects_to_lu(
    coarse_rects: list[tuple[int, int, int, int]],
    step_cells: int,
    nx: int,
    ny: int,
) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in coarse_rects:
        fx0 = max(0, min(nx, x0 * step_cells))
        fy0 = max(0, min(ny, y0 * step_cells))
        fx1 = max(0, min(nx, x1 * step_cells))
        fy1 = max(0, min(ny, y1 * step_cells))
        if fx1 > fx0 and fy1 > fy0:
            out.append((fx0, fy0, fx1, fy1))
    return out


def polygon_object_to_boxes(
    obj: dict[str, Any],
    klass: str,
    xoff: float,
    yoff: float,
    lx: float,
    ly: float,
    lz: float,
    dx: float,
    nx: int,
    ny: int,
    nz: int,
) -> list[BoxLU]:
    geom = shape(obj["geometry"])
    geom = affinity.translate(geom, xoff=xoff, yoff=yoff)
    geom = geom.intersection(box(0.0, 0.0, lx, ly))
    if geom.is_empty:
        return []

    geom = apply_polygon_shrink(geom, dx)
    if geom.is_empty:
        return []

    height_m = min(object_height_m(obj, klass), lz)
    z1_lu = max(0, min(nz, ceil_index(height_m, dx)))
    if z1_lu <= 0:
        return []

    cells = footprint_to_cells(geom, dx, nx, ny)
    if not cells:
        return []

    rects_xy = rectangle_merge(cells)

    boxes: list[BoxLU] = []
    for x0, y0, x1, y1 in rects_xy:
        boxes.append(BoxLU(obj["id"], klass, (x0, y0, 0), (x1, y1, z1_lu)))
    return boxes


def railway_object_to_stair_boxes(
    obj: dict[str, Any],
    klass: str,
    xoff: float,
    yoff: float,
    lx: float,
    ly: float,
    lz: float,
    dx: float,
    nx: int,
    ny: int,
    nz: int,
    step_cells: int = RAIL_STEP_CELLS,
) -> list[BoxLU]:
    geom = shape(obj["geometry"])
    geom = affinity.translate(geom, xoff=xoff, yoff=yoff)
    geom = geom.intersection(box(0.0, 0.0, lx, ly))
    if geom.is_empty:
        return []

    height_m = min(object_height_m(obj, klass), lz)
    z1_lu = max(0, min(nz, ceil_index(height_m, dx)))
    if z1_lu <= 0:
        return []

    fine_cells = footprint_to_cells(geom, dx, nx, ny)
    if not fine_cells:
        return []

    coarse_cells = coarsen_cells(fine_cells, step_cells)
    coarse_rects = rectangle_merge(
        coarse_cells,
        max_rect_x=max(2, MAX_RECT_CELLS_X // max(1, step_cells)),
        max_rect_y=max(2, MAX_RECT_CELLS_Y // max(1, step_cells)),
    )
    rects_xy = coarse_rects_to_lu(coarse_rects, step_cells, nx, ny)

    boxes: list[BoxLU] = []
    for x0, y0, x1, y1 in rects_xy:
        boxes.append(BoxLU(obj["id"], klass, (x0, y0, 0), (x1, y1, z1_lu)))
    return boxes


def control_tower_to_cylinders(
    obj: dict[str, Any],
    xoff: float,
    yoff: float,
    lx: float,
    ly: float,
    lz: float,
    dx: float,
    nx: int,
    ny: int,
    nz: int,
) -> list[CylinderLU]:
    cx, cy = obj["centroid_m"]
    cx_d = cx + xoff
    cy_d = cy + yoff

    if not (0.0 <= cx_d <= lx and 0.0 <= cy_d <= ly):
        return []

    total_h = min(HEIGHTS_M["control_tower"], lz)
    top_h = min(CONTROL_TOWER_TOP_HEIGHT_M, total_h)
    shaft_h = max(1.0, total_h - top_h)

    cx_lu = max(0, min(nx, round_index(cx_d, dx)))
    cy_lu = max(0, min(ny, round_index(cy_d, dx)))
    z0_lu = 0
    z1_shaft = max(0, min(nz, ceil_index(shaft_h, dx)))
    z1_top = max(0, min(nz, ceil_index(shaft_h + top_h, dx)))

    shaft_r = max(MIN_RADIUS_CELLS, ceil_div_length(effective_radius_m(CONTROL_TOWER_SHAFT_RADIUS_M, dx), dx))
    top_r = max(MIN_RADIUS_CELLS, ceil_div_length(effective_radius_m(CONTROL_TOWER_TOP_RADIUS_M, dx), dx))

    out: list[CylinderLU] = []
    if z1_shaft > z0_lu:
        out.append(CylinderLU(obj["id"], "control_tower_shaft", (cx_lu, cy_lu, z0_lu), (cx_lu, cy_lu, z1_shaft), shaft_r))
    if z1_top > z1_shaft:
        out.append(CylinderLU(obj["id"], "control_tower_top", (cx_lu, cy_lu, z1_shaft), (cx_lu, cy_lu, z1_top), top_r))
    return out


def radio_tower_to_cylinders(
    obj: dict[str, Any],
    xoff: float,
    yoff: float,
    lx: float,
    ly: float,
    lz: float,
    dx: float,
    nx: int,
    ny: int,
    nz: int,
) -> list[CylinderLU]:
    cx, cy = obj["centroid_m"]
    cx_d = cx + xoff
    cy_d = cy + yoff

    if not (0.0 <= cx_d <= lx and 0.0 <= cy_d <= ly):
        return []

    cx_lu = max(0, min(nx, round_index(cx_d, dx)))
    cy_lu = max(0, min(ny, round_index(cy_d, dx)))
    z1_lu = max(0, min(nz, ceil_index(min(HEIGHTS_M["radio_tower"], lz), dx)))
    if z1_lu <= 0:
        return []

    radius_lu = max(MIN_RADIUS_CELLS, ceil_div_length(effective_radius_m(RADIO_TOWER_RADIUS_M, dx), dx))
    return [CylinderLU(obj["id"], "radio_tower", (cx_lu, cy_lu, 0), (cx_lu, cy_lu, z1_lu), radius_lu)]


def generate_geometry(
    scene: dict[str, Any],
    lx: float,
    ly: float,
    lz: float,
    dx: float,
    placement: str,
) -> tuple[list[BoxLU], list[CylinderLU], tuple[float, float], tuple[int, int, int]]:
    nx = ceil_div_length(lx, dx)
    ny = ceil_div_length(ly, dx)
    nz = ceil_div_length(lz, dx)

    xoff, yoff = centered_offset(scene, lx, ly) if placement == "centered" else (0.0, 0.0)

    boxes: list[BoxLU] = []
    cylinders: list[CylinderLU] = []

    for obj in scene.get("objects", []):
        if not obj.get("extrude", False):
            continue

        klass = obj.get("class", "")
        if classify_as_parking(obj):
            klass = "parking_garage"

        if klass not in EXTRUDABLE_CLASSES:
            continue

        if should_preserve_shape(obj, klass):
            boxes.extend(polygon_object_to_boxes(obj, klass, xoff, yoff, lx, ly, lz, dx, nx, ny, nz))
        elif klass in STAIR_STEP_CLASSES:
            boxes.extend(railway_object_to_stair_boxes(obj, klass, xoff, yoff, lx, ly, lz, dx, nx, ny, nz))
        elif klass == "control_tower":
            cylinders.extend(control_tower_to_cylinders(obj, xoff, yoff, lx, ly, lz, dx, nx, ny, nz))
        elif klass == "radio_tower":
            cylinders.extend(radio_tower_to_cylinders(obj, xoff, yoff, lx, ly, lz, dx, nx, ny, nz))

    return boxes, cylinders, (xoff, yoff), (nx, ny, nz)


def write_box_body(lines: list[str], box_obj: BoxLU) -> None:
    x0, y0, z0 = box_obj.min_lu
    x1, y1, z1 = box_obj.max_lu
    lines.extend([
        "Body",
        "{",
        "    shape  Box;",
        f"    min    < {x0}, {y0}, {z0} >;",
        f"    max    < {x1}, {y1}, {z1} >;",
        f"    // source_id: {box_obj.source_id}, class: {box_obj.klass}",
        "    flag NoSlip Flag;",
        "}",
        "",
    ])


def write_cylinder_body(lines: list[str], cyl: CylinderLU) -> None:
    x0, y0, z0 = cyl.min_lu
    x1, y1, z1 = cyl.max_lu
    lines.extend([
        "Body",
        "{",
        "    shape  Cylinder;",
        f"    min    < {x0}, {y0}, {z0} >;",
        f"    max    < {x1}, {y1}, {z1} >;",
        f"    radius {cyl.radius_lu};",
        f"    // source_id: {cyl.source_id}, class: {cyl.klass}",
        "    flag NoSlip Flag;",
        "}",
        "",
    ])


def write_prm(boxes_lu: Iterable[BoxLU], cylinders_lu: Iterable[CylinderLU], out_path: Path) -> None:
    lines: list[str] = [
        "// Generated by scene-to-geometry.py",
        "// Final geometry is written in lattice units (LU).",
        "// x,y = horizontal plane ; z = height.",
        "",
    ]
    for b in boxes_lu:
        write_box_body(lines, b)
    for c in cylinders_lu:
        write_cylinder_body(lines, c)

    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate waLBerla Body objects from scene_2d.json")
    parser.add_argument("scene_json", type=Path, help="Path to scene_2d.json")
    parser.add_argument("--out", type=Path, default=Path("walberla_objects.prmfrag"), help="Output PRM fragment path")
    parser.add_argument("--lx", type=float, required=True, help="Domain size in x [m]")
    parser.add_argument("--ly", type=float, required=True, help="Domain size in y [m]")
    parser.add_argument("--lz", type=float, required=True, help="Domain size in z [m]")
    parser.add_argument("--dx", type=float, required=True, help="Grid spacing [m]")
    parser.add_argument("--placement", choices=["centered", "origin"], default="centered", help="Place scene centered in domain or with origin at (0,0)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.dx <= 0.0:
        raise ValueError("dx must be > 0")
    if args.lx <= 0.0 or args.ly <= 0.0 or args.lz <= 0.0:
        raise ValueError("Domain lengths must be > 0")

    scene = load_scene(args.scene_json)

    boxes_lu, cylinders_lu, (xoff, yoff), (nx, ny, nz) = generate_geometry(
        scene=scene,
        lx=args.lx,
        ly=args.ly,
        lz=args.lz,
        dx=args.dx,
        placement=args.placement,
    )

    write_prm(boxes_lu, cylinders_lu, args.out)

    print(f"Domain [m]       : {args.lx} x {args.ly} x {args.lz}")
    print(f"dx [m]           : {args.dx}")
    print(f"Grid [cells]     : {nx} x {ny} x {nz}")
    print(f"Placement [m]    : ({xoff:.3f}, {yoff:.3f})")
    print(f"Boxes written    : {len(boxes_lu)}")
    print(f"Cylinders written: {len(cylinders_lu)}")
    print(f"Total bodies     : {len(boxes_lu) + len(cylinders_lu)}")
    print(f"Output           : {args.out}")


if __name__ == "__main__":
    main()