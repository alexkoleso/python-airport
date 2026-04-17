OSM → Scene (2D Simplification)
==============================

Overview:
---------
This script converts a real-world OpenStreetMap (.osm) file into a simplified
2D scene representation for airport geometry modeling.

Workflow:
---------
1. Place map.osm inside the python-airport folder
2. Activate virtual environment:
       source venv-airport/bin/activate
3. Run script:
       python osm-to-simplified.py map.osm

Outputs (in scene_out/):
-----------------------
- scene_2d.json   → structured geometry data (meters)
- preview.png     → visual preview of extracted objects

Coordinate System:
------------------
- Input OSM uses global coordinates (lat/lon)
- Script converts to LOCAL Cartesian coordinates:
    → origin = lower-left corner of cropped region
    → axes:
        x = horizontal
        y = vertical (planar, NOT height)
- Units: meters

This simplifies downstream geometry handling and avoids geospatial complexity.

--------------------------------------------------

Key Parameters to Adjust:
------------------------

1. Crop Region (MOST IMPORTANT)
   Controls how much of the map is included.

   If too large:
       → too many objects (hundreds+)
   If too small:
       → missing important structures

   Adjust when:
       - too many buildings appear
       - key airport features missing

--------------------------------------------------

2. Railway Width
   DEFAULT_RAILWAY_WIDTH_M

   Controls thickness of railway footprint in 2D.

   Example:
       DEFAULT_RAILWAY_WIDTH_M = 4.0

   Effects:
       larger → thick / unrealistic rail
       smaller → thinner / more realistic

--------------------------------------------------

3. Geometry Simplification
   simplify tolerance

   Controls how detailed shapes are.

   lower value:
       → more detail
       → more complex geometry

   higher value:
       → smoother shapes
       → fewer objects

--------------------------------------------------

4. Area Filtering
   minimum polygon area

   Removes small objects.

   Increase if:
       → too many tiny buildings

   Decrease if:
       → missing small structures

--------------------------------------------------

What the Script Does:
--------------------

1. Reads OSM data
2. Filters relevant features:
   - buildings
   - railway
   - aeroway
   - landuse, water, etc.

3. Converts line features → polygons (buffering)

4. Classifies objects:
   - terminal
   - hangar
   - parking_garage
   - control_tower
   - radio_tower
   - building (generic)
   - railway

5. Converts all geometry into:
   - polygons (footprints)
   - bounding boxes
   - centroids

6. Exports scene_2d.json

--------------------------------------------------

When to Adjust Parameters:
--------------------------

Adjust cropping:
    → when preview shows too many or too few objects

Adjust railway width:
    → when rail looks too thick/thin

Adjust simplification:
    → when shapes look too jagged or too simplified

Adjust area threshold:
    → when too many small buildings exist

--------------------------------------------------

Goal:
-----
Produce a clean, simplified 2D scene with:
- correct layout
- manageable number of objects
- realistic proportions

This file is the INPUT for the next stage.
