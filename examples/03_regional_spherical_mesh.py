"""Generate the regional background mesh independently of the slab surface."""

from pathlib import Path

import underworld3 as uw

from gptmesh.coordinates import EARTH_RADIUS_KM

Path("output").mkdir(exist_ok=True)
mesh = uw.meshing.RegionalSphericalBox(
    SWcorner=[98, -3],
    NEcorner=[101, 0],
    radiusOuter=1.0,
    radiusInner=1 - 150 / EARTH_RADIUS_KM,
    numElementsLon=12,
    numElementsLat=12,
    numElementsDepth=6,
    simplex=True,
    filename="output/regional.msh",
)
start, end = mesh.dm.getHeightStratum(0)
print(f"{end - start} regional mesh cells")
