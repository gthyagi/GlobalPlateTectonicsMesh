"""Create a small Sumatra interface from a continuous part of the depth grid."""

import argparse
from pathlib import Path

from gptmesh.slab2 import read_depth_xyz
from gptmesh.surfaces import fault_surface

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("xyz")
samples = read_depth_xyz(parser.parse_args().xyz)
lon, lat, _ = samples.T
patch = samples[(lon >= 99) & (lon <= 100) & (lat >= -2) & (lat <= -1)]
if len(patch) < 3:
    parser.error("Expected Sumatra samples within 99–100°E and 2–1°S")
surface = fault_surface("Sumatra", patch)
Path("output").mkdir(exist_ok=True)
surface.to_vtk("output/sumatra.vtk")
print(f"{surface.n_points} points, {surface.n_triangles} triangles")
