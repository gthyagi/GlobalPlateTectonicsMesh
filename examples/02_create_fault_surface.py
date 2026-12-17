"""Create a small Sumatra interface from a continuous part of the depth grid."""

import argparse
from pathlib import Path

import numpy as np
import underworld3 as uw

from slab2_xyz import read_depth_xyz

EARTH_RADIUS_KM = 6371.0

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("xyz")
samples = read_depth_xyz(parser.parse_args().xyz)
lon, lat, _ = samples.T
patch = samples[(lon >= 99) & (lon <= 100) & (lat >= -2) & (lat <= -1)]
if len(patch) < 3:
    parser.error("Expected Sumatra samples within 99–100°E and 2–1°S")

# Equal axes give a sphere. Match the unit outer radius of the regional mesh.
lon, lat, depth = patch.T
xyz_km = uw.coordinates.geographic_to_cartesian(
    lon, lat, depth, a=EARTH_RADIUS_KM, b=EARTH_RADIUS_KM
)
points = np.column_stack(xyz_km) / EARTH_RADIUS_KM
surface = uw.meshing.FaultSurface("Sumatra", points)
surface.triangulate()

Path("output").mkdir(exist_ok=True)
surface.to_vtk("output/sumatra.vtk")
print(f"{surface.n_points} points, {surface.n_triangles} triangles")
