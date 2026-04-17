#!/usr/bin/env python3
"""
Generate waLBerla Body objects from scene_2d.json.

Workflow
--------
1. Read object footprints in physical meters.
2. Ask for domain size and dx in meters.
3. Place scene inside the domain.
4. Convert final geometry to lattice units (LU).
5. Write waLBerla-style Body blocks.

Output style
------------
Body
{
    shape  Box;
    min    < x0, y0, z0 >;
    max    < x1, y1, z1 >;
    NoSlip {}
}

Body
{
    shape  Cylinder;
    min    < cx, cy, z0 >;
    max    < cx, cy, z1 >;
    radius r;
    NoSlip {}
}

Notes
-----
- Boxes use min=floor, max=ceil so geometry is not shrunk.
- Cylinders are vertical in +z direction.
- Cylinder radii are inflated to at least MIN_RADIUS_CELLS.
- Final output is in lattice units only.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# ============================================================
# Physical templates
# ============================================================

HEIGHTS_M = {
    "terminal": 22.0,
    "hangar": 14.0,
    "building": 8.0,
    "parking_garage": 16.0,
    "control_tower": 105.0,
    "radio_tower": 40.0,
    "railway": 8.0,
}

CONTROL_TOWER_SHAFT_RADIUS_M = 5.0
CONTROL_TOWER_TOP_RADIUS_M = 10.0
CONTROL_TOWER_TOP_HEIGHT_M = 8.0
RADIO_TOWER_RADIUS_M = 1.5

MIN_RADIUS_CELLS = 2

EXTRUDABLE_CLASSES = {
    "terminal",
    "hangar",
    "building",
    "parking_garage",
    "control_tower",
    "radio_tower",
    "railway",
}


# ============================================================
# Data classes
# ============================================================

@dataclass
class BoxPrimitiveM:
    source_id: Any
    klass: str
    xmin_m: float
    ymin_m: float
    zmin_m: float
    xmax_m: float
    ymax_m: float
    zmax_m: float


@dataclass
class CylinderPrimitiveM:
    source_id: Any
    klass: str
    cx_m: float
    cy_m: float
    z0_m: float
    radius_m: float
    height_m: float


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


# ============================================================
# Utility functions
# ============================================================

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


def clamp_xy_to_domain(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    lx: float,
    ly: float,
) -> tuple[float, float, float, float] | None:
    xmin_c = max(0.0, xmin)
    ymin_c = max(0.0, ymin)
    xmax_c = min(lx, xmax)
    ymax_c = min(ly, ymax)

    if xmax_c <= xmin_c or ymax_c <= ymin_c:
        return None

    return xmin_c, ymin_c, xmax_c, ymax_c


def effective_radius_m(radius_m: float, dx: float) -> float:
    return max(radius_m, MIN_RADIUS_CELLS * dx)


def classify_as_parking(obj: dict[str, Any]) -> bool:
    tags = {k.lower(): str(v).lower() for k, v in obj.get("source_tags", {}).items()}
    name = tags.get("name", "")
    klass = obj.get("class", "")

    if klass != "building":
        return False

    parking_words = ("garage", "parking", "car park")
    return any(word in name for word in parking_words)


def centered_offset(scene: dict[str, Any], lx: float, ly: float) -> tuple[float, float]:
    sxmin, symin, sxmax, symax = scene["scene_bounds_m"]
    sw = sxmax - sxmin
    sh = symax - symin
    xoff = max(0.0, 0.5 * (lx - sw))
    yoff = max(0.0, 0.5 * (ly - sh))
    return xoff, yoff


# ============================================================
# Primitive creation in meters
# ============================================================

def make_box_from_bbox(obj: dict[str, Any], height_m: float, klass: str) -> BoxPrimitiveM:
    xmin, ymin, xmax, ymax = obj["bbox_m"]
    return BoxPrimitiveM(
        source_id=obj["id"],
        klass=klass,
        xmin_m=xmin,
        ymin_m=ymin,
        zmin_m=0.0,
        xmax_m=xmax,
        ymax_m=ymax,
        zmax_m=height_m,
    )


def make_control_tower(obj: dict[str, Any], dx: float) -> list[CylinderPrimitiveM]:
    cx, cy = obj["centroid_m"]

    total_h = HEIGHTS_M["control_tower"]
    top_h = CONTROL_TOWER_TOP_HEIGHT_M
    shaft_h = max(1.0, total_h - top_h)

    shaft_r = effective_radius_m(CONTROL_TOWER_SHAFT_RADIUS_M, dx)
    top_r = effective_radius_m(CONTROL_TOWER_TOP_RADIUS_M, dx)

    return [
        CylinderPrimitiveM(
            source_id=obj["id"],
            klass="control_tower_shaft",
            cx_m=cx,
            cy_m=cy,
            z0_m=0.0,
            radius_m=shaft_r,
            height_m=shaft_h,
        ),
        CylinderPrimitiveM(
            source_id=obj["id"],
            klass="control_tower_top",
            cx_m=cx,
            cy_m=cy,
            z0_m=shaft_h,
            radius_m=top_r,
            height_m=top_h,
        ),
    ]


def make_radio_tower(obj: dict[str, Any], dx: float) -> list[CylinderPrimitiveM]:
    cx, cy = obj["centroid_m"]
    return [
        CylinderPrimitiveM(
            source_id=obj["id"],
            klass="radio_tower",
            cx_m=cx,
            cy_m=cy,
            z0_m=0.0,
            radius_m=effective_radius_m(RADIO_TOWER_RADIUS_M, dx),
            height_m=HEIGHTS_M["radio_tower"],
        )
    ]


def make_primitives(scene: dict[str, Any], dx: float) -> tuple[list[BoxPrimitiveM], list[CylinderPrimitiveM]]:
    boxes: list[BoxPrimitiveM] = []
    cylinders: list[CylinderPrimitiveM] = []

    for obj in scene.get("objects", []):
        if not obj.get("extrude", False):
            continue

        klass = obj.get("class", "")
        if classify_as_parking(obj):
            klass = "parking_garage"

        if klass not in EXTRUDABLE_CLASSES:
            continue

        if klass in {"terminal", "hangar", "building", "parking_garage", "railway"}:
            boxes.append(make_box_from_bbox(obj, HEIGHTS_M[klass], klass))
        elif klass == "control_tower":
            cylinders.extend(make_control_tower(obj, dx))
        elif klass == "radio_tower":
            cylinders.extend(make_radio_tower(obj, dx))

    return boxes, cylinders


# ============================================================
# Mapping from meters to LU
# ============================================================

def map_boxes_to_lu(
    boxes_m: list[BoxPrimitiveM],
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
    out: list[BoxLU] = []

    for b in boxes_m:
        clipped = clamp_xy_to_domain(
            b.xmin_m + xoff,
            b.ymin_m + yoff,
            b.xmax_m + xoff,
            b.ymax_m + yoff,
            lx,
            ly,
        )
        if clipped is None:
            continue

        xmin_d, ymin_d, xmax_d, ymax_d = clipped
        zmin_d = max(0.0, b.zmin_m)
        zmax_d = min(lz, b.zmax_m)

        if zmax_d <= zmin_d:
            continue

        min_lu = (
            max(0, min(nx, floor_index(xmin_d, dx))),
            max(0, min(ny, floor_index(ymin_d, dx))),
            max(0, min(nz, floor_index(zmin_d, dx))),
        )
        max_lu = (
            max(0, min(nx, ceil_index(xmax_d, dx))),
            max(0, min(ny, ceil_index(ymax_d, dx))),
            max(0, min(nz, ceil_index(zmax_d, dx))),
        )

        if (
            max_lu[0] <= min_lu[0]
            or max_lu[1] <= min_lu[1]
            or max_lu[2] <= min_lu[2]
        ):
            continue

        out.append(BoxLU(
            source_id=b.source_id,
            klass=b.klass,
            min_lu=min_lu,
            max_lu=max_lu,
        ))

    return out


def map_cylinders_to_lu(
    cylinders_m: list[CylinderPrimitiveM],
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
    out: list[CylinderLU] = []

    for c in cylinders_m:
        cx_d = c.cx_m + xoff
        cy_d = c.cy_m + yoff
        z0_d = c.z0_m
        z1_d = min(lz, c.z0_m + c.height_m)

        if z1_d <= z0_d:
            continue

        if not (0.0 <= cx_d <= lx and 0.0 <= cy_d <= ly):
            continue

        cx_lu = max(0, min(nx, round_index(cx_d, dx)))
        cy_lu = max(0, min(ny, round_index(cy_d, dx)))
        z0_lu = max(0, min(nz, round_index(z0_d, dx)))
        z1_lu = max(0, min(nz, ceil_index(z1_d, dx)))

        if z1_lu <= z0_lu:
            continue

        radius_lu = max(MIN_RADIUS_CELLS, ceil_div_length(c.radius_m, dx))

        out.append(CylinderLU(
            source_id=c.source_id,
            klass=c.klass,
            min_lu=(cx_lu, cy_lu, z0_lu),
            max_lu=(cx_lu, cy_lu, z1_lu),
            radius_lu=radius_lu,
        ))

    return out


# ============================================================
# PRM writing
# ============================================================

def write_box_body(lines: list[str], box: BoxLU) -> None:
    x0, y0, z0 = box.min_lu
    x1, y1, z1 = box.max_lu

    lines.extend([
        "Body",
        "{",
        "    shape  Box;",
        f"    min    < {x0}, {y0}, {z0} >;",
        f"    max    < {x1}, {y1}, {z1} >;",
        f"    // source_id: {box.source_id}, class: {box.klass}",
        "    NoSlip {}",
        "}",
        "",
    ])


def write_cylinder_body(lines: list[str], cyl: CylinderLU) -> None:
    x0, y0, z0 = cyl.min_lu
    x1, y1, z1 = cyl.max_lu
    r = cyl.radius_lu

    lines.extend([
        "Body",
        "{",
        "    shape  Cylinder;",
        f"    min    < {x0}, {y0}, {z0} >;",
        f"    max    < {x1}, {y1}, {z1} >;",
        f"    radius {r};",
        f"    // source_id: {cyl.source_id}, class: {cyl.klass}",
        "    NoSlip {}",
        "}",
        "",
    ])


def write_prm(boxes_lu: list[BoxLU], cylinders_lu: list[CylinderLU], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("// Generated by scene_to_walberla_objects.py")
    lines.append("// Final geometry is written in lattice units (LU).")
    lines.append("")

    for box in boxes_lu:
        write_box_body(lines, box)

    for cyl in cylinders_lu:
        write_cylinder_body(lines, cyl)

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate waLBerla Body objects from scene_2d.json"
    )
    parser.add_argument("scene_json", type=Path, help="Path to scene_2d.json")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("walberla_objects.prmfrag"),
        help="Output PRM fragment path",
    )
    parser.add_argument("--lx", type=float, required=True, help="Domain size in x [m]")
    parser.add_argument("--ly", type=float, required=True, help="Domain size in y [m]")
    parser.add_argument("--lz", type=float, required=True, help="Domain size in z [m]")
    parser.add_argument("--dx", type=float, required=True, help="Grid spacing [m]")
    parser.add_argument(
        "--placement",
        choices=["centered", "origin"],
        default="centered",
        help="Place scene centered in domain or with origin at (0,0)",
    )
    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()

    if args.dx <= 0.0:
        raise ValueError("dx must be > 0")
    if args.lx <= 0.0 or args.ly <= 0.0 or args.lz <= 0.0:
        raise ValueError("Domain lengths must be > 0")

    scene = load_scene(args.scene_json)

    nx = ceil_div_length(args.lx, args.dx)
    ny = ceil_div_length(args.ly, args.dx)
    nz = ceil_div_length(args.lz, args.dx)

    boxes_m, cylinders_m = make_primitives(scene, args.dx)

    if args.placement == "centered":
        xoff, yoff = centered_offset(scene, args.lx, args.ly)
    else:
        xoff, yoff = 0.0, 0.0

    boxes_lu = map_boxes_to_lu(
        boxes_m=boxes_m,
        xoff=xoff,
        yoff=yoff,
        lx=args.lx,
        ly=args.ly,
        lz=args.lz,
        dx=args.dx,
        nx=nx,
        ny=ny,
        nz=nz,
    )

    cylinders_lu = map_cylinders_to_lu(
        cylinders_m=cylinders_m,
        xoff=xoff,
        yoff=yoff,
        lx=args.lx,
        ly=args.ly,
        lz=args.lz,
        dx=args.dx,
        nx=nx,
        ny=ny,
        nz=nz,
    )

    write_prm(boxes_lu, cylinders_lu, args.out)

    print(f"Domain [m]      : {args.lx} x {args.ly} x {args.lz}")
    print(f"dx [m]          : {args.dx}")
    print(f"Grid [cells]    : {nx} x {ny} x {nz}")
    print(f"Placement [m]   : ({xoff:.3f}, {yoff:.3f})")
    print(f"Boxes written   : {len(boxes_lu)}")
    print(f"Cylinders written: {len(cylinders_lu)}")
    print(f"Output          : {args.out}")


if __name__ == "__main__":
    main()