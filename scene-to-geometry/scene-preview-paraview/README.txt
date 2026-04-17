Geometry Preview (ParaView Visualization)
=========================================

Overview:
---------
This script visualizes the generated waLBerla geometry
before running a simulation.

Workflow:
---------
1. Copy walberla_objects.prmfrag into this folder

2. Run:

   python preview_prm_geometry.py walberla_objects.prmfrag \
       --out airport_preview.vtp \
       --dx <optional>

3. Open airport_preview.vtp in ParaView

--------------------------------------------------

Input:
------
- walberla_objects.prmfrag

--------------------------------------------------

Output:
-------
- airport_preview.vtp (VTK file)

--------------------------------------------------

Optional Parameter:
------------------

--dx

If provided:
    converts lattice units → meters

If not:
    remains in lattice units

--------------------------------------------------

What the Script Does:
--------------------

1. Parses PRM fragment
   - reads Body blocks

2. Extracts:
   - shape (Box / Cylinder)
   - min/max coordinates
   - radius
   - class metadata

3. Converts to 3D geometry:
   - Box → cuboid
   - Cylinder → vertical cylinder

4. Combines all objects into one mesh

5. Exports VTK file

--------------------------------------------------

Visualization (ParaView):
------------------------

Open airport_preview.vtp

Check:
- object placement
- railway shape
- parking garage cutouts
- scale and proportions
- domain coverage

--------------------------------------------------

Why This Step Matters:
---------------------

Prevents:
- bad geometry entering simulation
- wrong scaling
- missing objects
- excessive object count

--------------------------------------------------

Limitations:
------------

- boxes are axis-aligned
- curved geometry appears stair-stepped
- resolution depends on dx

--------------------------------------------------

Goal:
-----
Ensure geometry is correct before using in waLBerla.
