#!/usr/bin/env python3
"""
preview_prm_geometry.py

Read a waLBerla-style prm fragment containing Body { ... } objects and export
a 3D preview mesh for ParaView.

Supported shapes:
- Box
- Cylinder  (assumed vertical if min.x=max.x and min.y=max.y, which matches your workflow)

Examples
--------
# Preview in lattice units
python3 preview_prm_geometry.py walberla_objects.prmfrag --out airport_preview.vtp

# Preview scaled to meters
python3 preview_prm_geometry.py walberla_objects.prmfrag --out airport_preview.vtp --dx 5.0
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pyvista as pv


@dataclass
class Body:
    shape: str
    min_pt: tuple[float, float, float]
    max_pt: tuple[float, float, float]
    radius: Optional[float] = None
    class_name: str = "unknown"
    source_id: str = "unknown"


BODY_RE = re.compile(r"Body\s*\{(.*?)\}", re.DOTALL)
SHAPE_RE = re.compile(r"shape\s+([A-Za-z]+)\s*;")
MIN_RE = re.compile(r"min\s*<\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^>]+)\s*>\s*;")
MAX_RE = re.compile(r"max\s*<\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^>]+)\s*>\s*;")
RADIUS_RE = re.compile(r"radius\s+([^\s;]+)\s*;")
COMMENT_RE = re.compile(r"//\s*source_id:\s*([^,]+),\s*class:\s*([^\n\r]+)")


def parse_float_triplet(match: re.Match) -> tuple[float, float, float]:
    return (float(match.group(1)), float(match.group(2)), float(match.group(3)))


def parse_bodies(text: str) -> List[Body]:
    bodies: List[Body] = []

    for block_match in BODY_RE.finditer(text):
        block = block_match.group(1)

        shape_match = SHAPE_RE.search(block)
        min_match = MIN_RE.search(block)
        max_match = MAX_RE.search(block)

        if not shape_match or not min_match or not max_match:
            continue

        shape = shape_match.group(1).strip()
        min_pt = parse_float_triplet(min_match)
        max_pt = parse_float_triplet(max_match)

        radius = None
        radius_match = RADIUS_RE.search(block)
        if radius_match:
            radius = float(radius_match.group(1))

        source_id = "unknown"
        class_name = "unknown"
        comment_match = COMMENT_RE.search(block)
        if comment_match:
            source_id = comment_match.group(1).strip()
            class_name = comment_match.group(2).strip()

        bodies.append(
            Body(
                shape=shape,
                min_pt=min_pt,
                max_pt=max_pt,
                radius=radius,
                class_name=class_name,
                source_id=source_id,
            )
        )

    return bodies


def scale_point(pt: tuple[float, float, float], dx: float) -> tuple[float, float, float]:
    return (pt[0] * dx, pt[1] * dx, pt[2] * dx)


def build_box_mesh(min_pt: tuple[float, float, float], max_pt: tuple[float, float, float]) -> pv.PolyData:
    x0, y0, z0 = min_pt
    x1, y1, z1 = max_pt
    center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0)
    lengths = (x1 - x0, y1 - y0, z1 - z0)
    return pv.Box(bounds=(x0, x1, y0, y1, z0, z1)).extract_surface()


def build_cylinder_mesh(
    min_pt: tuple[float, float, float],
    max_pt: tuple[float, float, float],
    radius: float,
    resolution: int = 48,
) -> pv.PolyData:
    x0, y0, z0 = min_pt
    x1, y1, z1 = max_pt

    direction = (x1 - x0, y1 - y0, z1 - z0)
    height = math.sqrt(direction[0] ** 2 + direction[1] ** 2 + direction[2] ** 2)
    if height <= 0.0:
        raise ValueError("Cylinder has zero length axis")

    center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0)

    cyl = pv.Cylinder(
        center=center,
        direction=direction,
        radius=radius,
        height=height,
        resolution=resolution,
        capping=True,
    )
    return cyl.extract_surface()


def bodies_to_mesh(bodies: List[Body], dx: Optional[float]) -> pv.PolyData:
    meshes = []
    body_type = []
    class_name = []
    source_id = []

    for b in bodies:
        min_pt = b.min_pt
        max_pt = b.max_pt
        radius = b.radius

        if dx is not None:
            min_pt = scale_point(min_pt, dx)
            max_pt = scale_point(max_pt, dx)
            if radius is not None:
                radius = radius * dx

        try:
            if b.shape.lower() == "box":
                mesh = build_box_mesh(min_pt, max_pt)
                mesh["body_type"] = ["box"] * mesh.n_cells
            elif b.shape.lower() == "cylinder":
                if radius is None:
                    continue
                mesh = build_cylinder_mesh(min_pt, max_pt, radius)
                mesh["body_type"] = ["cylinder"] * mesh.n_cells
            else:
                continue
        except Exception as exc:
            print(f"Warning: skipped {b.shape} source_id={b.source_id} class={b.class_name}: {exc}")
            continue

        mesh["class_name"] = [b.class_name] * mesh.n_cells
        mesh["source_id"] = [str(b.source_id)] * mesh.n_cells
        meshes.append(mesh)

    if not meshes:
        raise RuntimeError("No valid meshes were created from the prm fragment")

    combined = meshes[0]
    for mesh in meshes[1:]:
        combined = combined.merge(mesh)

    return combined.extract_surface()


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview waLBerla prm geometry in ParaView")
    parser.add_argument("prmfrag", type=Path, help="Path to walberla_objects.prmfrag")
    parser.add_argument("--out", type=Path, default=Path("airport_preview.vtp"), help="Output VTK PolyData file")
    parser.add_argument(
        "--dx",
        type=float,
        default=None,
        help="Optional scaling from LU to meters. If omitted, preview stays in LU.",
    )
    args = parser.parse_args()

    text = args.prmfrag.read_text(encoding="utf-8")
    bodies = parse_bodies(text)

    print(f"Parsed bodies: {len(bodies)}")
    print(f"Units: {'meters' if args.dx is not None else 'lattice units'}")

    mesh = bodies_to_mesh(bodies, args.dx)
    mesh.save(args.out)

    bounds = mesh.bounds
    print(f"Saved preview: {args.out}")
    print(f"Mesh cells: {mesh.n_cells}")
    print(f"Mesh points: {mesh.n_points}")
    print(
        "Bounds: "
        f"x=[{bounds[0]:.3f}, {bounds[1]:.3f}] "
        f"y=[{bounds[2]:.3f}, {bounds[3]:.3f}] "
        f"z=[{bounds[4]:.3f}, {bounds[5]:.3f}]"
    )


if __name__ == "__main__":
    main()