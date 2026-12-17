"""Report the depth range in a Slab2 XYZ file."""

import argparse

from gptmesh.slab2 import read_depth_xyz

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("xyz")
samples = read_depth_xyz(parser.parse_args().xyz)
depth = samples[:, 2]
print(f"{len(samples)} samples, depth {depth.min():.2f} to {depth.max():.2f} km")
