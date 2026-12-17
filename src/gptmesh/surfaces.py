"""Construct UW3 surfaces from local geological samples."""

import underworld3 as uw

from .coordinates import unit_xyz


def fault_surface(name, samples):
    """Triangulate a small continuous patch. Holes and concave rims are not preserved."""
    surface = uw.meshing.FaultSurface(name, unit_xyz(samples))
    surface.triangulate()
    return surface
