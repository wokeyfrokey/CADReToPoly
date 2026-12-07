"""
Geometry-Agnostic CAD Face Analysis & Strategy Ranking Layer.

Separates CAD geometry/topology inspection from meshing algorithms:
  - `FaceDescriptor`: normalized internal representation of any B-Rep face
    (surface class, radii, UV bounds, periodicity, singularities, feature size,
    boundary edge counts, seam presence, inner wires, parity, scale tolerance).
  - `analyze_ocp_face`: extracts a `FaceDescriptor` from an OpenCASCADE face.
  - `rank_meshing_strategies`: pure-Python strategy selector that evaluates
    `FaceDescriptor` and returns a prioritized list of `(strategy_name, rationale)`
    candidates with controlled recovery fallbacks.
"""

import math
from dataclasses import dataclass, field


@dataclass
class FaceDescriptor:
    """Normalized geometric + topological descriptor for a single CAD face."""
    cad_idx: int
    category: str                  # 'FLAT', 'FILLET', 'CURVED'
    surface_type: str              # 'Plane', 'Cylinder', 'Cone', 'Sphere', 'Torus', 'BSplineSurface', ...
    radius_mm: float = 0.0         # Cylinder/Sphere radius or Torus minor radius
    major_radius_mm: float = 0.0   # Torus major radius
    u_min: float = 0.0
    u_max: float = 0.0
    v_min: float = 0.0
    v_max: float = 0.0
    is_u_periodic: bool = False
    is_v_periodic: bool = False
    has_singularity: bool = False  # Sphere/Cone pole or degenerated boundary edge
    has_seam: bool = False         # Periodic seam edge present in outer wire
    outer_edge_count: int = 0
    outer_edge_verts: list = field(default_factory=list)
    total_outer_verts: int = 0
    inner_wire_count: int = 0
    feature_size_mm: float = 1.0   # Approximate 3D diagonal of face boundary
    model_diag_mm: float = 100.0   # Model bounding diagonal for scale-aware tolerances
    is_even_perimeter: bool = True
    opposite_edges_match: bool = False
    is_tiny_feature: bool = False


def analyze_ocp_face(cad_idx, face, category, outer_runs, inner_runs, model_diag_mm=100.0):
    """
    Inspects an OCCT `TopoDS_Face` and its sampled wires to produce a normalized
    `FaceDescriptor` used by strategy selection, recovery, validation, and CSV reporting.
    """
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRep import BRep_Tool
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    from OCP.GeomAbs import (
        GeomAbs_Cylinder,
        GeomAbs_Cone,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )

    _to_edge = getattr(TopoDS, "Edge", None) or TopoDS.Edge_s

    surf = BRepAdaptor_Surface(face, True)
    stype = surf.GetType()
    stype_name = str(stype).split(".")[-1].replace("GeomAbs_", "")

    rad_mm = 0.0
    maj_rad_mm = 0.0
    if stype == GeomAbs_Cylinder:
        rad_mm = float(surf.Cylinder().Radius())
    elif stype == GeomAbs_Torus:
        rad_mm = float(surf.Torus().MinorRadius())
        maj_rad_mm = float(surf.Torus().MajorRadius())
    elif stype == GeomAbs_Sphere:
        rad_mm = float(surf.Sphere().Radius())
    elif stype == GeomAbs_Cone:
        rad_mm = float(surf.Cone().RefRadius())

    u_min, u_max = float(surf.FirstUParameter()), float(surf.LastUParameter())
    v_min, v_max = float(surf.FirstVParameter()), float(surf.LastVParameter())
    is_u_per = bool(surf.IsUPeriodic())
    is_v_per = bool(surf.IsVPeriodic())

    # Detect degenerated edges (singularities / poles) on the raw B-Rep face
    has_degen = False
    exp_e = TopExp_Explorer(face, TopAbs_EDGE)
    while exp_e.More():
        e = _to_edge(exp_e.Current())
        if BRep_Tool.Degenerated_s(e):
            has_degen = True
            break
        exp_e.Next()

    has_singularity = has_degen or (stype in (GeomAbs_Sphere, GeomAbs_Cone))

    # Detect periodic seam edge in 4-edge, 3-edge (pole+seam), or 2-edge (2-pole+seam) outer wire
    has_seam = False
    if len(outer_runs) == 4:
        e0, e1, e2, e3 = outer_runs[0][0], outer_runs[1][0], outer_runs[2][0], outer_runs[3][0]
        if e0.IsSame(e2) or e1.IsSame(e3):
            has_seam = True
    elif len(outer_runs) == 3:
        e0, e1, e2 = outer_runs[0][0], outer_runs[1][0], outer_runs[2][0]
        if e0.IsSame(e1) or e1.IsSame(e2) or e0.IsSame(e2):
            has_seam = True
    elif len(outer_runs) == 2:
        e0, e1 = outer_runs[0][0], outer_runs[1][0]
        if e0.IsSame(e1):
            has_seam = True

    edge_lens = [len(v) for _, v in outer_runs]
    total_outer_edges = sum(max(0, l - 1) for l in edge_lens)
    opp_match = (
        len(edge_lens) == 4
        and edge_lens[0] == edge_lens[2]
        and edge_lens[1] == edge_lens[3]
    )

    # Estimate 3D feature size from boundary vertices (converted back to STEP mm if scaled)
    xs, ys, zs = [], [], []
    for _e, verts in outer_runs:
        for v in verts:
            xs.append(v.co.x)
            ys.append(v.co.y)
            zs.append(v.co.z)
    if xs:
        # Note: BMVert coords are in scaled Blender units; normalize via UV/3D span
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        dz = max(zs) - min(zs)
        feat_blender = math.sqrt(dx * dx + dy * dy + dz * dz)
    else:
        feat_blender = 0.0

    # Keep feature_size_mm in mm (approximate from surface UV or radius if available)
    if rad_mm > 0.0:
        feat_mm = max(rad_mm, feat_blender * 1000.0)
    else:
        feat_mm = max(1e-3, feat_blender * 1000.0)

    is_tiny = (feat_mm < max(0.05, 0.002 * max(model_diag_mm, 1.0)))

    return FaceDescriptor(
        cad_idx=cad_idx,
        category=category,
        surface_type=stype_name,
        radius_mm=round(rad_mm, 4),
        major_radius_mm=round(maj_rad_mm, 4),
        u_min=u_min,
        u_max=u_max,
        v_min=v_min,
        v_max=v_max,
        is_u_periodic=is_u_per,
        is_v_periodic=is_v_per,
        has_singularity=has_singularity,
        has_seam=has_seam,
        outer_edge_count=len(outer_runs),
        outer_edge_verts=edge_lens,
        total_outer_verts=total_outer_edges,
        inner_wire_count=len(inner_runs),
        feature_size_mm=round(feat_mm, 4),
        model_diag_mm=round(model_diag_mm, 4),
        is_even_perimeter=(total_outer_edges % 2 == 0),
        opposite_edges_match=opp_match,
        is_tiny_feature=is_tiny,
    )


def rank_meshing_strategies(desc, params=None):
    """
    Geometry-agnostic strategy selector. Evaluates `FaceDescriptor` and returns
    an ordered list of `(strategy_name, rationale)` pairs representing the
    preferred meshing strategy followed by deterministic recovery alternatives.

    Hierarchy:
      1. Planar faces -> 'flat_planar'
      2. Periodic seamed 4-edge faces -> 'seamed_periodic' -> 'adaptive_uv_projected' -> 'trimmed_fallback'
      3. Periodic 2-loop tubes/fillet rings -> 'two_loop_periodic' -> 'adaptive_uv_projected' -> 'trimmed_fallback'
      4. Untrimmed 4+-edge curved faces -> 'quad_grid' -> 'adaptive_uv_projected' -> 'trimmed_fallback'
      5. Untrimmed 3-edge curved corners -> 'corner_3way' -> 'adaptive_uv_projected' -> 'trimmed_fallback'
      6. Untrimmed 1- or 2-edge domes/spheres/caps -> 'dome_quad_grid' (if even) -> 'adaptive_uv_projected' -> 'trimmed_fallback'
      7. Complex / multi-hole / trimmed curved faces -> 'adaptive_uv_projected' -> 'trimmed_fallback'
    """
    if desc.category == "FLAT" or desc.surface_type == "Plane":
        return [("flat_planar", "planar_surface")]

    strategies = []

    if desc.inner_wire_count == 0:
        if desc.has_seam and desc.outer_edge_count == 4:
            strategies.append(("seamed_periodic", "periodic_4edge_seam_band"))
        elif desc.outer_edge_count >= 4:
            rat = "matched_4edge_quad_grid" if desc.opposite_edges_match else "multi_edge_chain_quad_grid"
            strategies.append(("quad_grid", rat))
        elif desc.outer_edge_count == 3:
            if desc.has_seam:
                strategies.append(("dome_quad_grid", "3edge_pole_seam_dome_coons_proj"))
            else:
                strategies.append(("corner_3way", "3edge_curved_corner"))
        elif desc.outer_edge_count in (1, 2):
            if desc.has_seam and desc.outer_edge_count == 2:
                strategies.append(("bipolar_periodic", "periodic_2pole_seam_sphere"))
            elif desc.is_even_perimeter and desc.total_outer_verts >= 4:
                strategies.append(("dome_quad_grid", f"{desc.outer_edge_count}edge_even_dome_coons_proj"))
    elif desc.inner_wire_count == 1:
        if desc.is_u_periodic or desc.is_v_periodic or desc.surface_type in ("Cylinder", "Cone", "Torus", "Sphere"):
            strategies.append(("two_loop_periodic", "periodic_2wire_ring_loft"))

    # Tier 4 Recovery: Adaptive UV-domain tessellation with exact CAD surface projection
    # (generates interior CAD surface points so curved faces NEVER flatten into chords!)
    strategies.append(("adaptive_uv_projected", "uv_interior_grid_cad_projected"))

    # Tier 7 Last-Resort Controlled Fallback
    strategies.append(("trimmed_fallback", "boundary_only_uv_fallback"))

    return strategies
