Scene → waLBerla Geometry (3D Conversion)
=========================================

Overview:
---------
This script converts scene_2d.json into 3D geometry objects
that can be used directly in waLBerla simulations.

Workflow:
---------
1. Copy scene_2d.json into this folder
2. Run script:

   python scene-to-geometry.py scene_2d.json \
       --lx <X_length_m> \
       --ly <Y_length_m> \
       --lz <Z_height_m> \
       --dx <grid_spacing_m>

Output:
-------
- walberla_objects.prmfrag

This file contains Body objects in lattice units (LU).

--------------------------------------------------

Required Parameters:
-------------------

--lx   Domain length in x (meters)
--ly   Domain length in y (meters)
--lz   Domain height (meters)
--dx   Grid spacing (meters per cell)

Example:
--------
--lx 1000 --ly 1400 --lz 500 --dx 5

--------------------------------------------------

How Grid is Computed:
--------------------

nx = lx / dx
ny = ly / dx
nz = lz / dx

Example:
    lx = 1000, dx = 5 → nx = 200

All geometry is converted into these lattice coordinates.

--------------------------------------------------

What the Script Does:
--------------------

1. Loads scene_2d.json (meters)

2. Places geometry inside domain:
   - optionally centers scene

3. Converts objects by class:

--------------------------------------------------

A. Polygon-preserving objects
   - terminal
   - hangar
   - parking_garage

   Process:
   - polygon → grid cells
   - merge into rectangles

   Result:
   - preserves concavity (e.g. parking garage cutouts)

--------------------------------------------------

B. Bounding-box objects
   - building (generic)

   Process:
   - 1 object → 1 box

--------------------------------------------------

C. Railway (stair-step approximation)

   Process:
   - rasterize to grid
   - coarsen cells
   - merge rectangles

   Controlled by:
       RAIL_STEP_CELLS

   Lower value:
       smoother rail
       more objects

   Higher value:
       rougher rail
       fewer objects

--------------------------------------------------

D. Cylinders
   - control_tower
   - radio_tower

--------------------------------------------------

Height Assignment:
------------------

Defined in:
    HEIGHTS_M

Example:
    railway: 3–4 m recommended

--------------------------------------------------

Output Format:
--------------

Each object becomes:

Box:
    min <x,y,z>
    max <x,y,z>

Cylinder:
    min <x,y,z>
    max <x,y,z>
    radius r

--------------------------------------------------

Important Notes:
----------------

- Geometry is in lattice units (LU)
- Resolution depends on dx
- Complexity depends on:
    - number of objects
    - railway step size
    - polygon detail

--------------------------------------------------

Goal:
-----
Produce simulation-ready geometry that:
- preserves key structures
- is computationally manageable
- matches real-world layout
