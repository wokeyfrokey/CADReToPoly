import csv
import datetime
import math
import os
import bpy
import bmesh
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_WIRE, TopAbs_REVERSED
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopLoc import TopLoc_Location
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepGProp import BRepGProp_Face
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.GeomAbs import (
    GeomAbs_Line,
    GeomAbs_Circle,
    GeomAbs_Ellipse,
    GeomAbs_Cylinder,
    GeomAbs_Torus,
    GeomAbs_Sphere,
)
from OCP.gp import gp_Pnt, gp_Vec

from .classifier import classify_shape_with_map, _edge_midpoint_key
from . import analysis
from . import edge_registry
from . import refinement
from . import topology
from . import validation

# OCCT 8.0 turned TopoDS into a namespace (TopoDS.Wire / TopoDS.Edge);
# fall back to OCCT 7.x static methods if needed.
_to_wire = getattr(TopoDS, "Wire", None) or TopoDS.Wire_s
_to_edge = getattr(TopoDS, "Edge", None) or TopoDS.Edge_s

# In-memory cache of the most recently imported STEP shape (never mutated)
_SHAPE_CACHE = {
    "shape": None,
    "filepath": "",
    "preview_object_name": "",
    "retopo_object_name": "",
    "last_stats": None,
    "classified_cache": None,
}


def set_cached_shape(shape, filepath, preview_object_name="", retopo_object_name=""):
    _SHAPE_CACHE["shape"] = shape
    _SHAPE_CACHE["filepath"] = filepath
    _SHAPE_CACHE["preview_object_name"] = preview_object_name
    _SHAPE_CACHE["retopo_object_name"] = retopo_object_name
    _SHAPE_CACHE["classified_cache"] = None


def get_cached_shape():
    return _SHAPE_CACHE["shape"]


def get_cached_filepath():
    return _SHAPE_CACHE["filepath"]


def get_preview_object_name():
    return _SHAPE_CACHE["preview_object_name"]


def set_preview_object_name(name):
    _SHAPE_CACHE["preview_object_name"] = name


def get_retopo_object_name():
    return _SHAPE_CACHE["retopo_object_name"]


def set_retopo_object_name(name):
    _SHAPE_CACHE["retopo_object_name"] = name


def get_last_stats():
    return _SHAPE_CACHE["last_stats"]


def write_debug_csv(out_path, step_filepath, params, stats):
    """
    Writes a structured per-face diagnostic CSV to `out_path` containing global
    settings, summary stats, and per-B-Rep-face surface types, edge counts,
    mesher paths, and polygon counts.
    """
    with open(out_path, "w", newline="", encoding="utf-8") as f_handle:
        writer = csv.writer(f_handle)
        writer.writerow(["# CADReToPoly Debug Report"])
        writer.writerow(["timestamp", datetime.datetime.now().isoformat(timespec="seconds")])
        writer.writerow(["step_file", step_filepath])
        writer.writerow([])

        writer.writerow(["# Settings"])
        for k, v in params.items():
            writer.writerow([k, v])
        writer.writerow([])

        writer.writerow(["# Summary"])
        for k in (
            "cad_flat", "cad_fillet", "cad_curved",
            "verts", "quads", "tris", "ngons", "non_manifold",
            "model_status", "actual_open_edges", "expected_open_edges",
            "unexpected_open_edges", "inconsistent_winding_edges",
            "connected_components",
            "val_ok", "val_recovered", "val_degraded", "val_failed",
        ):
            writer.writerow([k, stats.get(k, 0)])
        path_counts = stats.get("path_counts", {})
        for pk, pv in path_counts.items():
            writer.writerow([f"path_{pk}", pv])
        writer.writerow([])

        writer.writerow(["# Per-CAD-Face Breakdown"])
        writer.writerow([
            "cad_face_idx",
            "category",
            "surface_type",
            "radius_mm",
            "major_radius_mm",
            "outer_edge_count",
            "outer_edge_verts",
            "inner_wire_count",
            "selected_algorithm",
            "selection_rationale",
            "recovery_attempts",
            "topo_strategy",
            "max_surface_dev_mm",
            "avg_surface_dev_mm",
            "max_normal_dev_deg",
            "worst_aspect",
            "min_angle_deg",
            "min_scaled_jacobian",
            "validation_status",
            "failure_reason",
            "out_quads",
            "out_tris",
            "out_ngons",
        ])
        for rec in stats.get("face_reports", []):
            writer.writerow([
                rec["cad_face_idx"],
                rec["category"],
                rec["surface_type"],
                rec["radius_mm"],
                rec["major_radius_mm"],
                rec["outer_edge_count"],
                rec["outer_edge_verts"],
                rec["inner_wire_count"],
                rec["mesher_path"],
                rec.get("selection_rationale", ""),
                rec.get("recovery_attempts", ""),
                rec.get("topo_strategy", ""),
                rec.get("max_surface_dev_mm", ""),
                rec.get("avg_surface_dev_mm", ""),
                rec.get("max_normal_dev_deg", ""),
                rec.get("worst_aspect", ""),
                rec.get("min_angle_deg", ""),
                rec.get("min_scaled_jacobian", ""),
                rec.get("validation_status", ""),
                rec.get("failure_reason", ""),
                rec["out_quads"],
                rec["out_tris"],
                rec["out_ngons"],
            ])

    print(f"[CADReToPoly] Debug CSV written: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Helpers: analytic normals & vertex deduplication
# ---------------------------------------------------------------------------

def _surface_normal(gprop_face, u, v):
    """Returns outward unit Vector normal of an OCCT face at (u, v), or None."""
    try:
        p = gp_Pnt()
        n = gp_Vec()
        gprop_face.Normal(u, v, p, n)
        mag = n.Magnitude()
        if mag > 1e-9:
            return Vector((n.X() / mag, n.Y() / mag, n.Z() / mag))
    except Exception:
        pass
    return None


def _compute_conditioned_target_normal(
    verts_tuple,
    vert_normals,
    cad_idx,
    gprop=None,
    scale=0.001,
    sas=None,
    fallback_normal=None,
    min_mean_resultant=0.25,
):
    """
    Computes a wrap-free, well-conditioned outward unit target normal for a
    polygon on a curved CAD face.

    1. Averages valid unit corner normals from `vert_normals[(cad_idx, v)]`.
       Because it operates on 3D unit normals rather than periodic UVs, it is
       immune to 0/2pi UV wrap jumps on periodic seams.
    2. Conditioning check: computes mean resultant length R = ||sum(n_i)|| / k.
       If k >= 1 and R >= `min_mean_resultant` (default 0.25), returns the
       normalized average.
    3. Documented fallback for ill-conditioned cases (near-cancelling corner
       normals on coarse/high-curvature quads, saddles, or sphere poles where
       BRepGProp_Face.Normal returns zero):
         a) Projects the 3D polygon centroid (in CAD mm units) onto the CAD
            surface via `ShapeAnalysis_Surface.ValueOfUV` and evaluates
            `BRepGProp_Face.Normal` (which automatically honors OCCT
            `face.Orientation()`, including `TopAbs_REVERSED`).
         b) If the centroid itself is at a singularity or `sas`/`gprop` is
            unavailable, falls back to `fallback_normal` or the first valid
            corner normal.
    """
    valid_normals = []
    acc = Vector((0.0, 0.0, 0.0))
    for v in verts_tuple:
        nv = vert_normals.get((cad_idx, v))
        if nv is not None and nv.length_squared > 0.25:
            u_nv = nv.normalized()
            valid_normals.append(u_nv)
            acc += u_nv

    k = len(valid_normals)
    if k > 0:
        mean_resultant = acc.length / k
        if mean_resultant >= min_mean_resultant:
            return acc.normalized()

    # Fallback (a): 3D centroid projection onto CAD surface (periodic-seam-safe & orientation-safe)
    if gprop is not None and sas is not None and len(verts_tuple) >= 3:
        try:
            inv_s = (1.0 / scale) if scale > 1e-9 else 1000.0
            cx = sum(v.co.x for v in verts_tuple) / len(verts_tuple) * inv_s
            cy = sum(v.co.y for v in verts_tuple) / len(verts_tuple) * inv_s
            cz = sum(v.co.z for v in verts_tuple) / len(verts_tuple) * inv_s
            uv = sas.ValueOfUV(gp_Pnt(cx, cy, cz), 1e-3)
            cn = _surface_normal(gprop, uv.X(), uv.Y())
            if cn is not None:
                return cn
        except Exception:
            pass

    # Fallback (b): caller-supplied fallback or best available unit corner normal
    if fallback_normal is not None and fallback_normal.length_squared > 0.25:
        return fallback_normal.normalized()
    if valid_normals:
        return valid_normals[0]
    return None


def _get_or_create_vert(bm, vert_map, pnt, scale):
    """Returns a shared BMVert for a 3D gp_Pnt (quantized in STEP units)."""
    key = (round(pnt.X(), 4), round(pnt.Y(), 4), round(pnt.Z(), 4))
    v = vert_map.get(key)
    if v is None:
        v = bm.verts.new((pnt.X() * scale, pnt.Y() * scale, pnt.Z() * scale))
        vert_map[key] = v
    return v


# ---------------------------------------------------------------------------
# Stage 1: Edge-First Curve Sampler
# ---------------------------------------------------------------------------

def _is_fillet_cross_section_arc(edge, curve, adj_faces_with_cat):
    """
    Returns (True, fillet_radius) if `edge` is a cross-section arc of an
    adjacent FILLET face (as opposed to a longitudinal sweep circle).
    Full 360° circles are never fillet cross-sections.
    """
    if curve.GetType() != GeomAbs_Circle:
        return False, 0.0

    span = abs(curve.LastParameter() - curve.FirstParameter())
    if span >= (2.0 * math.pi - 1e-3):
        return False, 0.0

    circle = curve.Circle()
    edge_r = circle.Radius()
    edge_axis = circle.Axis().Direction()

    for face, cat in adj_faces_with_cat:
        if cat != "FILLET":
            continue
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()
        if stype == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            cyl_axis = cyl.Axis().Direction()
            # Cross-section arc of a cylindrical fillet is coaxial with the cylinder
            if abs(edge_axis.Dot(cyl_axis)) > 0.85 and abs(edge_r - cyl.Radius()) <= max(0.05 * edge_r, 0.05):
                return True, edge_r
        elif stype == GeomAbs_Torus:
            tor = surf.Torus()
            tor_axis = tor.Axis().Direction()
            # On a torus, sweep circles are coaxial with tor_axis (dot ~ 1);
            # cross-section fillet arcs are perpendicular to tor_axis (dot ~ 0)!
            if abs(edge_axis.Dot(tor_axis)) < 0.25 and abs(edge_r - tor.MinorRadius()) <= max(0.05 * tor.MinorRadius(), 0.05):
                return True, edge_r
        elif stype == GeomAbs_Sphere:
            r_sph = surf.Sphere().Radius()
            if abs(edge_r - r_sph) <= max(0.05 * r_sph, 0.05):
                return True, edge_r
        else:
            # B-Spline fillet: treat short-radius arcs as fillet cross-sections
            return True, edge_r

    return False, 0.0


def _estimate_spline_turn_angle(curve, u0, u1, probes=12):
    """Estimates total turning angle (radians) along a general spline curve."""
    tangents = []
    for i in range(probes + 1):
        u = u0 + (u1 - u0) * (i / probes)
        try:
            p = gp_Pnt()
            d1 = gp_Vec()
            curve.D1(u, p, d1)
            mag = d1.Magnitude()
            if mag > 1e-9:
                tangents.append(Vector((d1.X() / mag, d1.Y() / mag, d1.Z() / mag)))
        except Exception:
            pass

    if len(tangents) < 2:
        return math.pi * 0.5

    total = 0.0
    for i in range(len(tangents) - 1):
        dot = max(-1.0, min(1.0, tangents[i].dot(tangents[i + 1])))
        total += math.acos(dot)
    return total


def _compute_edge_segments(edge, adj_faces_with_cat, params):
    """Determines how many segments to sample along a B-Rep edge."""
    curve = BRepAdaptor_Curve(edge)
    ctype = curve.GetType()
    u0 = curve.FirstParameter()
    u1 = curve.LastParameter()
    span = abs(u1 - u0)

    if ctype == GeomAbs_Line:
        return 1

    fillet_segments = max(1, int(params["fillet_segments"]))
    fillet_proportional = bool(params["fillet_proportional"])
    fillet_max_radius = max(0.1, float(params["fillet_max_radius"]))
    curve_resolution = max(4, int(params["curve_resolution"]))

    if ctype == GeomAbs_Circle:
        is_fillet_arc, radius = _is_fillet_cross_section_arc(edge, curve, adj_faces_with_cat)
        if is_fillet_arc:
            # Angular factor relative to a standard 90-degree fillet
            angle_factor = span / (math.pi * 0.5)
            if fillet_proportional:
                # Scale smoothly with fillet radius relative to max radius
                # Small fillets get fewer segments, larger fillets get more
                rad_ratio = min(radius / fillet_max_radius, 1.5)
                rad_factor = 0.5 + 0.75 * math.sqrt(max(rad_ratio, 0.01))
                segs = round(fillet_segments * angle_factor * rad_factor)
            else:
                segs = round(fillet_segments * angle_factor)
            return max(1, min(segs, 64))
        else:
            # Non-fillet circle (holes, bosses, curved walls)
            segs = round(curve_resolution * (span / (2.0 * math.pi)))
            min_segs = 4 if span >= (2.0 * math.pi - 1e-3) else 2
            return max(min_segs, min(segs, 256))

    if ctype == GeomAbs_Ellipse:
        segs = round(curve_resolution * (span / (2.0 * math.pi)))
        min_segs = 4 if span >= (2.0 * math.pi - 1e-3) else 2
        return max(min_segs, min(segs, 256))

    # General splines / Bezier / offset curves: proportional to turning angle,
    # refined adaptively if chordal sag exceeds user `surface_dev_tolerance`
    turn = _estimate_spline_turn_angle(curve, u0, u1)
    segs = max(2, min(round(curve_resolution * (turn / (2.0 * math.pi))), 128))
    dev_tol = max(0.05, float(params.get("surface_dev_tolerance", 0.5)))
    for _ in range(4):
        max_sag = 0.0
        for i in range(segs):
            ua = u0 + (u1 - u0) * (i / segs)
            ub = u0 + (u1 - u0) * ((i + 1) / segs)
            um = 0.5 * (ua + ub)
            try:
                pa = curve.Value(ua)
                pb = curve.Value(ub)
                pm = curve.Value(um)
                mx = 0.5 * (pa.X() + pb.X())
                my = 0.5 * (pa.Y() + pb.Y())
                mz = 0.5 * (pa.Z() + pb.Z())
                sag = math.sqrt((pm.X() - mx) ** 2 + (pm.Y() - my) ** 2 + (pm.Z() - mz) ** 2)
                if sag > max_sag:
                    max_sag = sag
            except Exception:
                break
        if max_sag <= dev_tol or segs >= 128:
            break
        factor = max(1.5, min(4.0, math.sqrt(max_sag / dev_tol) * 1.15))
        segs = min(128, max(segs + 1, int(math.ceil(segs * factor))))
    return segs


def _sample_all_edges(bm, vert_map, classified, edge_face_buckets, params):
    """
    Two-pass watertight edge sampler:
      1. Compute initial segment count for every unique B-Rep edge.
      2. Globally synchronize opposite edge counts across all 4-sided FILLET/CURVED
         patches (Union-Find) so quad-strip chains never mismatch (e.g. 24 vs 23).
      3. Sample vertices once per edge into the shared lookup table.
    """
    scale = params["scale_factor"]

    def _face_cat(face):
        for f, cat in classified:
            if f.IsSame(face):
                return cat
        return "CURVED"

    # Register all valid unique edges into the canonical GlobalEdgeRegistry
    registry = edge_registry.GlobalEdgeRegistry()
    edge_records = []  # list of [key, edge, n_segs, is_line] (kept in sync with registry.records)

    for key, entries in edge_face_buckets.items():
        for edge, adj_faces in entries:
            if BRep_Tool.Degenerated_s(edge):
                registry.degenerated_count += 1
                continue
            try:
                curve = BRepAdaptor_Curve(edge)
                _ = curve.FirstParameter()
                _ = curve.LastParameter()
            except Exception:
                continue

            adj_with_cat = [(f, _face_cat(f)) for f in adj_faces]
            n_segs = _compute_edge_segments(edge, adj_with_cat, params)
            is_line = (curve.GetType() == GeomAbs_Line)

            registry.register_edge(key, edge, adj_faces, n_segs, is_line)
            edge_records.append([key, edge, n_segs, is_line])

    def _find_edge_id(edge):
        return registry.find_edge_id(edge, _edge_midpoint_key)

    # Pass 2: Global opposite-edge synchronization on curved/fillet patches +
    # geometry-aware, scoped outer-loop balancing on holed flat faces.
    n_edges = len(edge_records)
    parent = list(range(n_edges))

    def _uf_find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _uf_union(a, b):
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            parent[rb] = ra

    def _line_dir_and_len(eid):
        c = BRepAdaptor_Curve(edge_records[eid][1])
        p0 = c.Value(c.FirstParameter())
        p1 = c.Value(c.LastParameter())
        v = Vector((p1.X() - p0.X(), p1.Y() - p0.Y(), p1.Z() - p0.Z()))
        length = v.length
        return (v / length if length > 1e-9 else Vector((0.0, 0.0, 0.0))), length

    def _edges_are_prism_compatible(eid_a, eid_b):
        """True if two straight opposite edges are nearly parallel and comparable in length."""
        if not (edge_records[eid_a][3] and edge_records[eid_b][3]):
            return False
        da, la = _line_dir_and_len(eid_a)
        db, lb = _line_dir_and_len(eid_b)
        if la < 1e-6 or lb < 1e-6:
            return False
        if abs(da.dot(db)) < 0.85:
            return False
        if max(la, lb) / min(la, lb) > 2.5:
            return False
        return True

    balance_flat_loops = (
        bool(params.get("balance_flat_loops", True))
        and params.get("flat_face_mode") in ("TOPOLOGY_QUAD", "PLANAR_QUAD")
    )

    # Collect per-face wire info first so we can run scoped BFS propagation
    flat_4sided_pairs = []   # list of (eid_a, eid_b) eligible prism-wall opposite pairs
    seed_balanced_eids = set()

    for face, category in classified:
        outer_wire = BRepTools.OuterWire_s(face)
        inner_wires = []
        exp_w = TopExp_Explorer(face, TopAbs_WIRE)
        while exp_w.More():
            w = _to_wire(exp_w.Current())
            if not w.IsSame(outer_wire):
                inner_wires.append(w)
            exp_w.Next()

        def _wire_edges_and_eids(wire):
            res = []
            wexp = BRepTools_WireExplorer(wire, face)
            while wexp.More():
                e = _to_edge(wexp.Current())
                if not BRep_Tool.Degenerated_s(e):
                    eid = _find_edge_id(e)
                    if eid >= 0:
                        res.append((e, eid))
                wexp.Next()
            return res

        outer_pairs = _wire_edges_and_eids(outer_wire)
        outer_eids = [eid for _, eid in outer_pairs]

        if category != "FLAT":
            if not inner_wires and len(outer_eids) == 4:
                if outer_eids[0] != outer_eids[2]:
                    _uf_union(outer_eids[0], outer_eids[2])
                if outer_eids[1] != outer_eids[3]:
                    _uf_union(outer_eids[1], outer_eids[3])
        elif balance_flat_loops:
            # Record geometrically compatible (parallel & similar-length) opposite pairs
            # on 4-sided flat faces for scoped BFS propagation below
            if len(outer_eids) == 4:
                if outer_eids[0] != outer_eids[2] and _edges_are_prism_compatible(outer_eids[0], outer_eids[2]):
                    flat_4sided_pairs.append((outer_eids[0], outer_eids[2]))
                if outer_eids[1] != outer_eids[3] and _edges_are_prism_compatible(outer_eids[1], outer_eids[3]):
                    flat_4sided_pairs.append((outer_eids[1], outer_eids[3]))

            # Geometry-aware outer subdivision planning for ANY M-sided flat face with holes
            if inner_wires and outer_pairs:
                # Sample outer edge 2D endpoints and inner hole 2D vertices on the plane
                outer_edges_2d = []
                outer_is_line = []
                existing_segs = []
                for e, eid in outer_pairs:
                    c2d = BRepAdaptor_Curve2d(e, face)
                    u0, u1 = c2d.FirstParameter(), c2d.LastParameter()
                    if e.Orientation() == TopAbs_REVERSED:
                        u0, u1 = u1, u0
                    p0, p1 = c2d.Value(u0), c2d.Value(u1)
                    outer_edges_2d.append(((p0.X(), p0.Y()), (p1.X(), p1.Y())))
                    outer_is_line.append(edge_records[eid][3])
                    existing_segs.append(edge_records[eid][2])

                holes_2d = []
                for iw in inner_wires:
                    h_pts = []
                    for he, heid in _wire_edges_and_eids(iw):
                        c2d = BRepAdaptor_Curve2d(he, face)
                        u0, u1 = c2d.FirstParameter(), c2d.LastParameter()
                        if he.Orientation() == TopAbs_REVERSED:
                            u0, u1 = u1, u0
                        ns = max(1, edge_records[heid][2])
                        for i in range(ns):
                            p2 = c2d.Value(u0 + (u1 - u0) * (i / ns))
                            h_pts.append((p2.X(), p2.Y()))
                    if len(h_pts) >= 3:
                        holes_2d.append(h_pts)

                if holes_2d:
                    targets = topology.plan_outer_edge_subdivisions_2d(
                        outer_edges_2d,
                        holes_2d,
                        outer_is_line,
                        existing_segs,
                        max_subdiv_per_edge=6,
                    )
                    for eid, tgt in zip(outer_eids, targets):
                        if tgt > edge_records[eid][2]:
                            edge_records[eid][2] = tgt
                            seed_balanced_eids.add(eid)

    # Scoped BFS propagation (max 2 hops: holed face -> prism side walls -> opposite base)
    # Prevents subdivisions from leaking across unrelated features on large assemblies.
    if balance_flat_loops and seed_balanced_eids and flat_4sided_pairs:
        adj_opp = {}
        for a, b in flat_4sided_pairs:
            adj_opp.setdefault(a, []).append(b)
            adj_opp.setdefault(b, []).append(a)

        frontier = set(seed_balanced_eids)
        visited = set(seed_balanced_eids)
        for _hop in range(2):
            next_frontier = set()
            for eid in frontier:
                for opp in adj_opp.get(eid, ()):
                    _uf_union(eid, opp)
                    if opp not in visited:
                        visited.add(opp)
                        next_frontier.add(opp)
            frontier = next_frontier
            if not frontier:
                break

    # Compute unified max segment count per equivalence class
    group_max = {}
    for eid in range(n_edges):
        root = _uf_find(eid)
        segs = edge_records[eid][2]
        if root not in group_max or segs > group_max[root]:
            group_max[root] = segs

    for eid in range(n_edges):
        unified = group_max[_uf_find(eid)]
        edge_records[eid][2] = unified
        registry.records[eid].n_segs = unified

    # Pass 3: Sample vertices once per unique edge via GlobalEdgeRegistry
    registry.finalize_sampling(bm, vert_map, scale, _get_or_create_vert)
    return registry


def _lookup_edge_verts(edge, sampled_buckets):
    """Returns the sampled BMVert list oriented to match `edge.Orientation()`."""
    key = _edge_midpoint_key(edge)
    if key is None or key not in sampled_buckets:
        return None
    for existing_edge, verts in sampled_buckets[key]:
        if existing_edge.IsSame(edge):
            if edge.Orientation() == TopAbs_REVERSED:
                return list(reversed(verts))
            return list(verts)
    return None


def _sample_edge_uvs(edge, face, count):
    """Samples `count` 2D (u, v) points along `edge` on `face`, respecting orientation."""
    c2d = BRepAdaptor_Curve2d(edge, face)
    u0 = c2d.FirstParameter()
    u1 = c2d.LastParameter()
    if edge.Orientation() == TopAbs_REVERSED:
        u0, u1 = u1, u0

    uvs = []
    denom = max(1, count - 1)
    for i in range(count):
        t = u0 + (u1 - u0) * (i / denom)
        p2 = c2d.Value(t)
        uvs.append((p2.X(), p2.Y()))
    return uvs


# ---------------------------------------------------------------------------
# Wire Extraction
# ---------------------------------------------------------------------------

def _extract_face_wires(face, sampled_buckets):
    """
    Returns (outer_wire_edges, inner_wires_edges) where each wire is a list of
    (edge, [BMVert, ...]) in connected traversal order (degenerated edges skipped).
    """
    outer_wire = BRepTools.OuterWire_s(face)

    def _walk_wire(wire):
        edge_runs = []
        wexp = BRepTools_WireExplorer(wire, face)
        while wexp.More():
            edge = _to_edge(wexp.Current())
            if not BRep_Tool.Degenerated_s(edge):
                verts = _lookup_edge_verts(edge, sampled_buckets)
                if verts and len(verts) >= 2:
                    # Enforce head-to-tail continuity along the wire
                    if edge_runs:
                        prev_end = edge_runs[-1][1][-1]
                        if verts[0] != prev_end and verts[-1] == prev_end:
                            verts = list(reversed(verts))
                    edge_runs.append((edge, verts))
            wexp.Next()

        # Ensure first two edges meet head-to-tail, then propagate head-to-tail across remaining runs
        if len(edge_runs) >= 2:
            e0, v0 = edge_runs[0]
            e1, v1 = edge_runs[1]
            if v0[-1] != v1[0]:
                if v0[0] == v1[0]:
                    edge_runs[0] = (e0, list(reversed(v0)))
                elif v0[0] == v1[-1]:
                    edge_runs[0] = (e0, list(reversed(v0)))
                    edge_runs[1] = (e1, list(reversed(v1)))
                elif v0[-1] == v1[-1]:
                    edge_runs[1] = (e1, list(reversed(v1)))
            for idx in range(2, len(edge_runs)):
                ei, vi = edge_runs[idx]
                prev_end = edge_runs[idx - 1][1][-1]
                if vi[0] != prev_end and vi[-1] == prev_end:
                    edge_runs[idx] = (ei, list(reversed(vi)))

        return edge_runs

    outer_runs = _walk_wire(outer_wire)
    inner_runs = []

    exp_w = TopExp_Explorer(face, TopAbs_WIRE)
    while exp_w.More():
        w = _to_wire(exp_w.Current())
        if not w.IsSame(outer_wire):
            runs = _walk_wire(w)
            if runs:
                inner_runs.append(runs)
        exp_w.Next()

    return outer_runs, inner_runs


def _runs_to_loop(edge_runs):
    """Flattens a wire's edge runs into a closed ring of unique consecutive BMVerts."""
    loop = []
    for _edge, verts in edge_runs:
        for v in verts:
            if not loop or loop[-1] != v:
                loop.append(v)
    if len(loop) > 1 and loop[-1] == loop[0]:
        loop.pop()
    return loop


def _unwrap_uv_chain_to_ref(uvs, ref_uv, pu, pv):
    """Shifts a 2D UV list by integer multiples of `(pu, pv)` so `uvs[0]` meets `ref_uv` continuously."""
    if not uvs or (pu <= 0.0 and pv <= 0.0):
        return uvs
    du = round((ref_uv[0] - uvs[0][0]) / pu) * pu if pu > 0.0 else 0.0
    dv = round((ref_uv[1] - uvs[0][1]) / pv) * pv if pv > 0.0 else 0.0
    if abs(du) > 1e-9 or abs(dv) > 1e-9:
        return [(u + du, v + dv) for (u, v) in uvs]
    return uvs


def _runs_to_loop_with_uvs(edge_runs, face):
    """
    Flattens a wire's edge runs into parallel lists of (BMVert, (u, v)),
    continuously unwrapping periodic `0 / 2pi` UV jumps between consecutive
    edges on Cylinder/Cone/Sphere/Torus faces so 2D UV loops never fold!
    """
    surf = BRepAdaptor_Surface(face, True)
    pu = surf.UPeriod() if surf.IsUPeriodic() else 0.0
    pv = surf.VPeriod() if surf.IsVPeriodic() else 0.0

    verts_out = []
    uvs_out = []
    for edge, verts in edge_runs:
        uvs = _sample_edge_uvs_matching_verts(edge, face, verts)
        if uvs_out and (pu > 0.0 or pv > 0.0):
            uvs = _unwrap_uv_chain_to_ref(uvs, uvs_out[-1], pu, pv)
        for v, uv in zip(verts, uvs):
            if not verts_out or verts_out[-1] != v:
                verts_out.append(v)
                uvs_out.append(uv)
    if len(verts_out) > 1 and verts_out[-1] == verts_out[0]:
        verts_out.pop()
        uvs_out.pop()
    return verts_out, uvs_out


# ---------------------------------------------------------------------------
# Face Creation Helpers
# ---------------------------------------------------------------------------

def _make_bm_face(bm, verts, cat_slot, cad_idx, cad_idx_layer, target_normal=None):
    """Creates a bmesh face safely, assigns slot/layer, and aligns winding to target_normal."""
    if len(verts) < 3:
        return None
    # Reject faces with duplicate vertices
    if len(set(verts)) < len(verts):
        return None
    try:
        f = bm.faces.new(verts)
    except ValueError:
        return None

    f.material_index = cat_slot
    f[cad_idx_layer] = cad_idx

    if target_normal is not None:
        f.normal_update()
        if f.normal.dot(target_normal) < 0.0:
            f.normal_flip()

    return f


def _dissolve_coplanar_interior_edges(bm, faces, cad_idx=None, cad_idx_layer=None, plane_n=None):
    """
    Merges adjacent triangles belonging to the same flat face into minimal
    clean N-gons (e.g. a plate with 1 bolt hole becomes just 2 clean N-gons).
    Tracks newly merged faces via `cad_idx_layer` so dissolution continues past
    the first triangle pair instead of stopping at concave boomerang quads!
    """
    face_set = {f for f in faces if f.is_valid}
    if len(face_set) <= 1:
        return

    def _refresh_face_set():
        if cad_idx is not None and cad_idx_layer is not None:
            return {f for f in bm.faces if f.is_valid and f[cad_idx_layer] == cad_idx}
        return {f for f in face_set if f.is_valid}

    # Greedily dissolve safe interior edges until no more valid coplanar merges remain
    changed = True
    while changed:
        changed = False
        face_set = _refresh_face_set()
        if len(face_set) <= 1:
            break

        # Collect current interior edges shared strictly by two distinct faces of this CAD face
        interior_edges = []
        seen = set()
        for f in face_set:
            for e in f.edges:
                if e in seen:
                    continue
                seen.add(e)
                if len(e.link_faces) == 2 and e.link_faces[0] in face_set and e.link_faces[1] in face_set:
                    interior_edges.append(e)

        for e in interior_edges:
            if not e.is_valid or len(e.link_faces) != 2:
                continue
            f1, f2 = e.link_faces[0], e.link_faces[1]
            if f1 == f2 or f1 not in face_set or f2 not in face_set:
                continue
            shared_edges = [ed for ed in f1.edges if ed in f2.edges]
            if len(shared_edges) != 1:
                continue
            shared_verts = set(f1.verts).intersection(f2.verts)
            if len(shared_verts) != 2:
                continue
            try:
                v_probe = e.verts[0]
                bmesh.ops.dissolve_edges(bm, edges=[e], use_verts=False, use_face_split=False)
                # Ensure newly merged face is tracked and keeps outward CAD normal winding
                for nf in v_probe.link_faces:
                    if nf.is_valid and cad_idx is not None and cad_idx_layer is not None:
                        if nf[cad_idx_layer] == cad_idx:
                            face_set.add(nf)
                            if plane_n is not None:
                                nf.normal_update()
                                if nf.normal.dot(plane_n) < 0.0:
                                    nf.normal_flip()
                face_set = {f for f in face_set if f.is_valid}
                changed = True
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Stage 2: Structured Quad Strip & 3-Way Corner Generators
# ---------------------------------------------------------------------------

def _sample_edge_uvs_matching_verts(edge, face, verts):
    """Samples 2D (u, v) points along `edge` on `face`, aligned with `verts` direction."""
    count = len(verts)
    c2d = BRepAdaptor_Curve2d(edge, face)
    u0 = c2d.FirstParameter()
    u1 = c2d.LastParameter()

    # Align UV direction with `verts` using both endpoint proximity and initial tangent
    # (verts[0] -> verts[1] works for both open arcs and closed 360° circles!)
    surf = BRepAdaptor_Surface(face, True)
    denom = max(1, count - 1)
    step = (u1 - u0) / denom

    p2_0 = c2d.Value(u0)
    p2_1 = c2d.Value(u1)
    p2_step_fwd = c2d.Value(u0 + step)
    p2_step_rev = c2d.Value(u1 - step)

    p3_0 = surf.Value(p2_0.X(), p2_0.Y())
    p3_1 = surf.Value(p2_1.X(), p2_1.Y())
    p3_fwd = surf.Value(p2_step_fwd.X(), p2_step_fwd.Y())
    p3_rev = surf.Value(p2_step_rev.X(), p2_step_rev.Y())

    v0_co = verts[0].co
    v_last_co = verts[-1].co

    flip = False
    if (v_last_co - v0_co).length_squared > 1e-12:
        # Open edge: compare chord direction (v_last - v0) vs (p3_1 - p3_0)
        d_vert = (v_last_co - v0_co).normalized()
        d_surf = Vector((p3_1.X() - p3_0.X(), p3_1.Y() - p3_0.Y(), p3_1.Z() - p3_0.Z()))
        if d_surf.length_squared > 1e-12:
            if d_vert.dot(d_surf.normalized()) < 0.0:
                flip = True
    else:
        # Closed 360° edge: compare initial tangent (verts[1] - verts[0]) vs fwd/rev tangents
        d_vert = verts[1].co - verts[0].co
        if d_vert.length_squared > 1e-12:
            d_fwd = Vector((p3_fwd.X() - p3_0.X(), p3_fwd.Y() - p3_0.Y(), p3_fwd.Z() - p3_0.Z()))
            d_rev = Vector((p3_rev.X() - p3_1.X(), p3_rev.Y() - p3_1.Y(), p3_rev.Z() - p3_1.Z()))
            if d_fwd.length_squared > 1e-12 and d_rev.length_squared > 1e-12:
                if d_vert.normalized().dot(d_rev.normalized()) > d_vert.normalized().dot(d_fwd.normalized()):
                    flip = True
        elif edge.Orientation() == TopAbs_REVERSED:
            flip = True

    if flip:
        u0, u1 = u1, u0

    uvs = []
    for i in range(count):
        t = u0 + (u1 - u0) * (i / denom)
        p2 = c2d.Value(t)
        uvs.append((p2.X(), p2.Y()))
    return uvs


def _merge_smooth_chains(outer_runs, face):
    """
    Merges consecutive edges in a wire that meet smoothly (tangent corner > 150°)
    into logical sides: returns list of (verts_chain, uvs_chain).
    This turns 5- or 6-edge split fillets/cylinders back into clean 4-sided strips.
    """
    if len(outer_runs) <= 4:
        sides = []
        for edge, verts in outer_runs:
            uvs = _sample_edge_uvs_matching_verts(edge, face, verts)
            sides.append((list(verts), uvs))
        return sides

    # Compute tangent direction at start and end of each edge in 3D
    edge_data = []
    for edge, verts in outer_runs:
        uvs = _sample_edge_uvs_matching_verts(edge, face, verts)
        t_start = (verts[1].co - verts[0].co).normalized()
        t_end = (verts[-1].co - verts[-2].co).normalized()
        edge_data.append((list(verts), uvs, t_start, t_end))

    # Find sharp corners (where dot(t_end_prev, t_start_curr) < 0.85, i.e., > ~32° turn)
    n = len(edge_data)
    sharp_indices = []
    for i in range(n):
        prev_end_t = edge_data[(i - 1) % n][3]
        curr_start_t = edge_data[i][2]
        if prev_end_t.dot(curr_start_t) < 0.85:
            sharp_indices.append(i)

    if len(sharp_indices) != 4:
        return [(v, uv) for v, uv, _, _ in edge_data]

    surf = BRepAdaptor_Surface(face, True)
    pu = surf.UPeriod() if surf.IsUPeriodic() else 0.0
    pv = surf.VPeriod() if surf.IsVPeriodic() else 0.0

    sides = []
    for k in range(4):
        start_idx = sharp_indices[k]
        end_idx = sharp_indices[(k + 1) % 4]
        v_chain = []
        uv_chain = []
        idx = start_idx
        while True:
            vs, uvs, _, _ = edge_data[idx]
            if not v_chain:
                v_chain.extend(vs)
                uv_chain.extend(uvs)
            else:
                if pu > 0.0 or pv > 0.0:
                    uvs = _unwrap_uv_chain_to_ref(uvs, uv_chain[-1], pu, pv)
                v_chain.extend(vs[1:])
                uv_chain.extend(uvs[1:])
            idx = (idx + 1) % n
            if idx == end_idx:
                break
        sides.append((v_chain, uv_chain))
    return sides


def _mesh_seamed_periodic_band(
    bm, vert_map, face, surf, gprop, outer_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, scale
):
    """
    Handles 360° seamed periodic surfaces (Cylinders, Cones, Torus fillets)
    where OpenCASCADE stores a single 4-edge wire:
      [ring_a, seam_fwd, ring_b, seam_rev]  (two opposite edges are IsSame).
    Avoids Coons UV 0/2pi seam jumps and guarantees zero-twist 100% pure quads.
    """
    if len(outer_runs) != 4:
        return False

    (e0, v0), (e1, v1), (e2, v2), (e3, v3) = outer_runs

    if e1.IsSame(e3):
        ring_a_e, ring_a_v = e0, v0
        seam_e, seam_v = e1, v1
        ring_b_e, ring_b_v = e2, v2
    elif e0.IsSame(e2):
        ring_a_e, ring_a_v = e1, v1
        seam_e, seam_v = e2, v2
        ring_b_e, ring_b_v = e3, v3
    else:
        return False

    # Sample 2D UVs along each edge aligned with vertex order
    uv_a_full = _sample_edge_uvs_matching_verts(ring_a_e, face, ring_a_v)
    uv_b_full = _sample_edge_uvs_matching_verts(ring_b_e, face, ring_b_v)
    uv_s = _sample_edge_uvs_matching_verts(seam_e, face, seam_v)

    # Strip closing duplicate vertex from closed rings
    if len(ring_a_v) > 3 and ring_a_v[0] == ring_a_v[-1]:
        ring_a_v = ring_a_v[:-1]
        uv_a_full = uv_a_full[:-1]
    if len(ring_b_v) > 3 and ring_b_v[0] == ring_b_v[-1]:
        ring_b_v = ring_b_v[:-1]
        uv_b_full = uv_b_full[:-1]

    na = len(ring_a_v)
    nb = len(ring_b_v)
    ns = len(seam_v)
    if na < 3 or nb < 3 or ns < 2:
        return False

    # Ensure seam_v starts at ring_a and ends at ring_b
    if seam_v[0] != ring_a_v[0] and seam_v[-1] == ring_a_v[0]:
        seam_v = list(reversed(seam_v))
        uv_s = list(reversed(uv_s))

    # Align ring_a so index 0 is seam_v[0]
    if seam_v[0] in ring_a_v:
        idx0 = ring_a_v.index(seam_v[0])
        ring_a_v = ring_a_v[idx0:] + ring_a_v[:idx0]
        uv_a_full = uv_a_full[idx0:] + uv_a_full[:idx0]

    # Align ring_b so index 0 is seam_v[-1]
    if seam_v[-1] in ring_b_v:
        idx1 = ring_b_v.index(seam_v[-1])
        ring_b_v = ring_b_v[idx1:] + ring_b_v[:idx1]
        uv_b_full = uv_b_full[idx1:] + uv_b_full[:idx1]

    # Guarantee same 3D winding direction (prevents 360° bowtie twist!)
    tan_a = ring_a_v[1].co - ring_a_v[0].co
    tan_b_fwd = ring_b_v[1].co - ring_b_v[0].co
    tan_b_rev = ring_b_v[-1].co - ring_b_v[0].co
    if tan_a.dot(tan_b_rev) > tan_a.dot(tan_b_fwd):
        # Reverse ring_b while keeping index 0 anchored at seam_v[-1]
        ring_b_v = [ring_b_v[0]] + list(reversed(ring_b_v[1:]))
        uv_b_full = [uv_b_full[0]] + list(reversed(uv_b_full[1:]))

    # Identify periodic ring axis vs profile (seam) axis
    du_a = max(uv[0] for uv in uv_a_full) - min(uv[0] for uv in uv_a_full)
    dv_a = max(uv[1] for uv in uv_a_full) - min(uv[1] for uv in uv_a_full)
    ring_axis = 0 if du_a >= dv_a else 1
    prof_axis = 1 - ring_axis

    # Record boundary normals
    for v, uv in zip(ring_a_v, uv_a_full):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n
    for v, uv in zip(ring_b_v, uv_b_full):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n
    for v, uv in zip(seam_v, uv_s):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n

    # Build intermediate rings using exact seam_v[r] at i=0 and surface evaluation for i=1..na-1
    rings_v = [ring_a_v]
    rings_uv = [uv_a_full]

    for r in range(1, ns - 1):
        p_val = uv_s[r][prof_axis]
        ring_v = [seam_v[r]]
        ring_uv = [uv_s[r]]
        for i in range(1, na):
            r_val = uv_a_full[i][ring_axis]
            uv = (r_val, p_val) if ring_axis == 0 else (p_val, r_val)
            v = _get_or_create_vert(bm, vert_map, surf.Value(uv[0], uv[1]), scale)
            n = _surface_normal(gprop, uv[0], uv[1])
            if n is not None:
                vert_normals[(cad_idx, v)] = n
            ring_v.append(v)
            ring_uv.append(uv)
        rings_v.append(ring_v)
        rings_uv.append(ring_uv)

    rings_v.append(ring_b_v)
    rings_uv.append(uv_b_full)

    # Conditioned wrap-free target normal with 3D centroid projection fallback
    try:
        sas = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
    except Exception:
        sas = None

    def _avg_corner_normal(verts_tuple):
        return _compute_conditioned_target_normal(
            verts_tuple, vert_normals, cad_idx, gprop=gprop, scale=scale, sas=sas
        )

    # Stitch all pure quad bands around 360°
    for r in range(len(rings_v) - 1):
        ra_v, ra_uv = rings_v[r], rings_uv[r]
        rb_v, rb_uv = rings_v[r + 1], rings_uv[r + 1]
        if len(ra_v) == len(rb_v):
            n_ring = len(ra_v)
            for i in range(n_ring):
                i_next = (i + 1) % n_ring
                q = (ra_v[i], ra_v[i_next], rb_v[i_next], rb_v[i])
                _make_bm_face(bm, q, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal(q))
        else:
            ia, ib = 0, 0
            la, lb = len(ra_v), len(rb_v)
            while ia < la or ib < lb:
                ia_next = (ia + 1) % la
                ib_next = (ib + 1) % lb
                if ia < la and ib < lb:
                    ta = (ia + 1) / la
                    tb = (ib + 1) / lb
                    if abs(ta - tb) < 0.35:
                        q = (ra_v[ia], ra_v[ia_next], rb_v[ib_next], rb_v[ib])
                        _make_bm_face(bm, q, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal(q))
                        ia += 1
                        ib += 1
                    elif ta < tb:
                        tri = (ra_v[ia], ra_v[ia_next], rb_v[ib % lb])
                        _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal(tri))
                        ia += 1
                    else:
                        tri = (ra_v[ia % la], rb_v[ib_next], rb_v[ib])
                        _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal(tri))
                        ib += 1
                elif ia < la:
                    tri = (ra_v[ia], ra_v[ia_next], rb_v[0])
                    _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal(tri))
                    ia += 1
                else:
                    tri = (ra_v[0], rb_v[ib_next], rb_v[ib])
                    _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal(tri))
                    ib += 1

    return True


def _mesh_bipolar_periodic(
    bm, vert_map, face, surf, gprop, outer_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, scale, params
):
    """
    Handles closed 360-degree periodic surfaces with 2 degenerated poles and
    1 periodic seam edge traversed twice (e.g. full OCCT Sphere):
      outer_runs = [(seam, verts_fwd), (seam, verts_rev)] where e0.IsSame(e1).
    Reuses the exact canonical seam vertices (including both poles) and stitches
    pure quad rings across intermediate latitudes with watertight triangle fans
    at the two poles.
    """
    if len(outer_runs) != 2:
        return False
    (e0, v0), (e1, _v1) = outer_runs
    if not e0.IsSame(e1):
        return False

    seam_v = list(v0)
    ns = len(seam_v)
    if ns < 3:
        return False

    uv_s = _sample_edge_uvs_matching_verts(e0, face, seam_v)
    # Identify periodic azimuth axis vs meridian (seam) axis
    if surf.IsUPeriodic() and not surf.IsVPeriodic():
        ring_axis, prof_axis = 0, 1
        r_min, r_max = surf.FirstUParameter(), surf.LastUParameter()
    elif surf.IsVPeriodic() and not surf.IsUPeriodic():
        ring_axis, prof_axis = 1, 0
        r_min, r_max = surf.FirstVParameter(), surf.LastVParameter()
    else:
        du_s = max(uv[0] for uv in uv_s) - min(uv[0] for uv in uv_s)
        dv_s = max(uv[1] for uv in uv_s) - min(uv[1] for uv in uv_s)
        ring_axis = 1 if du_s >= dv_s else 0
        prof_axis = 1 - ring_axis
        r_min, r_max = (
            (surf.FirstUParameter(), surf.LastUParameter())
            if ring_axis == 0
            else (surf.FirstVParameter(), surf.LastVParameter())
        )

    r_span = r_max - r_min
    if abs(r_span) < 1e-6:
        return False

    n_ring = max(8, int(params.get("curve_resolution", 24)))
    r0 = uv_s[0][ring_axis]

    for v, uv in zip(seam_v, uv_s):
        nv = _surface_normal(gprop, uv[0], uv[1])
        if nv is not None:
            vert_normals[(cad_idx, v)] = nv

    try:
        sas = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
    except Exception:
        sas = None

    # Build intermediate latitude rings (r = 1 .. ns - 2) reusing seam_v[r] at i = 0
    pole_start = seam_v[0]
    pole_end = seam_v[-1]
    lat_rings = []
    for r in range(1, ns - 1):
        p_val = uv_s[r][prof_axis]
        ring_v = [seam_v[r]]
        for i in range(1, n_ring):
            r_val = r0 + r_span * (i / n_ring)
            uv = (r_val, p_val) if ring_axis == 0 else (p_val, r_val)
            bv = _get_or_create_vert(bm, vert_map, surf.Value(uv[0], uv[1]), scale)
            nv = _surface_normal(gprop, uv[0], uv[1])
            if nv is not None:
                vert_normals[(cad_idx, bv)] = nv
            ring_v.append(bv)
        lat_rings.append(ring_v)

    def _tn(verts_tuple):
        return _compute_conditioned_target_normal(
            verts_tuple, vert_normals, cad_idx, gprop=gprop, scale=scale, sas=sas
        )

    # South pole triangle fan
    first_ring = lat_rings[0]
    for i in range(n_ring):
        i_next = (i + 1) % n_ring
        tri = (pole_start, first_ring[i_next], first_ring[i])
        _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _tn(tri))

    # Intermediate pure quad bands
    for r in range(len(lat_rings) - 1):
        ra = lat_rings[r]
        rb = lat_rings[r + 1]
        for i in range(n_ring):
            i_next = (i + 1) % n_ring
            q = (ra[i], ra[i_next], rb[i_next], rb[i])
            _make_bm_face(bm, q, cat_slot, cad_idx, cad_idx_layer, _tn(q))

    # North pole triangle fan
    last_ring = lat_rings[-1]
    for i in range(n_ring):
        i_next = (i + 1) % n_ring
        tri = (last_ring[i], last_ring[i_next], pole_end)
        _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _tn(tri))

    return True


def _mesh_quad_grid(
    bm, vert_map, face, surf, gprop, outer_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, scale
):
    """
    Generates a structured (cols x rows) quad grid for a 4-sided untrimmed
    curved/fillet face using Coons UV interpolation on `BRepAdaptor_Surface`.
    Also handles split-edge 4-sided strips and slightly unequal opposite sides.
    Returns True if handled, False to fall back.
    """
    sides = _merge_smooth_chains(outer_runs, face)
    if len(sides) != 4:
        return False

    (v0, uv0), (v1, uv1), (v2, uv2), (v3, uv3) = sides

    # Orient opposite sides:
    # bottom = v0 (0..c0-1), top = reversed(v2) (0..c2-1)
    # right  = v1 (0..r1-1), left = reversed(v3) (0..r3-1)
    bottom_v, uv_b = v0, uv0
    top_v, uv_t = list(reversed(v2)), list(reversed(uv2))
    right_v, uv_r = v1, uv1
    left_v, uv_l = list(reversed(v3)), list(reversed(uv3))

    # Unwrap periodic UV sheets (e.g. Torus/Cylinder crossing 0 / 2pi) so all 4
    # boundary UV curves meet continuously at the 4 corners before Coons interpolation
    def _shift_uv_chain(chain, target_uv, pu, pv):
        du = 0.0
        dv = 0.0
        if pu > 0.0:
            du = round((target_uv[0] - chain[0][0]) / pu) * pu
        if pv > 0.0:
            dv = round((target_uv[1] - chain[0][1]) / pv) * pv
        if abs(du) > 1e-9 or abs(dv) > 1e-9:
            return [(u + du, v + dv) for (u, v) in chain]
        return chain

    pu = surf.UPeriod() if surf.IsUPeriodic() else 0.0
    pv = surf.VPeriod() if surf.IsVPeriodic() else 0.0
    if pu > 0.0 or pv > 0.0:
        uv_l = _shift_uv_chain(uv_l, uv_b[0], pu, pv)
        uv_r = _shift_uv_chain(uv_r, uv_b[-1], pu, pv)
        uv_t = _shift_uv_chain(uv_t, uv_l[-1], pu, pv)

    # Case 1: Exact matching opposite counts -> pure structured quad grid!
    if len(bottom_v) == len(top_v) and len(right_v) == len(left_v):
        cols = len(bottom_v)
        rows = len(right_v)
        if cols < 2 or rows < 2:
            return False

        c00, c10 = uv_b[0], uv_b[-1]
        c01, c11 = uv_t[0], uv_t[-1]

        grid = [[None] * cols for _ in range(rows)]
        grid_uv = [[None] * cols for _ in range(rows)]

        for j in range(rows):
            t = j / (rows - 1)
            for i in range(cols):
                s = i / (cols - 1)

                if j == 0:
                    v, uv = bottom_v[i], uv_b[i]
                elif j == rows - 1:
                    v, uv = top_v[i], uv_t[i]
                elif i == 0:
                    v, uv = left_v[j], uv_l[j]
                elif i == cols - 1:
                    v, uv = right_v[j], uv_r[j]
                else:
                    u_val = (
                        (1.0 - t) * uv_b[i][0] + t * uv_t[i][0]
                        + (1.0 - s) * uv_l[j][0] + s * uv_r[j][0]
                        - (
                            (1.0 - s) * (1.0 - t) * c00[0]
                            + s * (1.0 - t) * c10[0]
                            + (1.0 - s) * t * c01[0]
                            + s * t * c11[0]
                        )
                    )
                    v_val = (
                        (1.0 - t) * uv_b[i][1] + t * uv_t[i][1]
                        + (1.0 - s) * uv_l[j][1] + s * uv_r[j][1]
                        - (
                            (1.0 - s) * (1.0 - t) * c00[1]
                            + s * (1.0 - t) * c10[1]
                            + (1.0 - s) * t * c01[1]
                            + s * t * c11[1]
                        )
                    )
                    uv = (u_val, v_val)
                    v = _get_or_create_vert(bm, vert_map, surf.Value(u_val, v_val), scale)

                grid[j][i] = v
                grid_uv[j][i] = uv

                n = _surface_normal(gprop, uv[0], uv[1])
                if n is not None:
                    vert_normals[(cad_idx, v)] = n

        for j in range(rows - 1):
            for i in range(cols - 1):
                q_verts = (grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])
                mid_u = 0.25 * (
                    grid_uv[j][i][0] + grid_uv[j][i + 1][0]
                    + grid_uv[j + 1][i + 1][0] + grid_uv[j + 1][i][0]
                )
                mid_v = 0.25 * (
                    grid_uv[j][i][1] + grid_uv[j][i + 1][1]
                    + grid_uv[j + 1][i + 1][1] + grid_uv[j + 1][i][1]
                )
                target_n = _surface_normal(gprop, mid_u, mid_v)
                _make_bm_face(bm, q_verts, cat_slot, cad_idx, cad_idx_layer, target_n)

        return True

    # Case 2: Single-strip ribbon with unequal opposite counts (e.g. tapered fillet or split straight side)
    if len(right_v) == 2 and len(left_v) == 2:
        strip_a, uv_a = bottom_v, uv_b
        strip_b, uv_b2 = top_v, uv_t
    elif len(bottom_v) == 2 and len(top_v) == 2:
        strip_a, uv_a = left_v, uv_l
        strip_b, uv_b2 = right_v, uv_r
    else:
        return False

    for v, uv in zip(strip_a, uv_a):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n
    for v, uv in zip(strip_b, uv_b2):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n

    # Zip the two strips cleanly into quads + minimal transition tris
    ia, ib = 0, 0
    na, nb = len(strip_a) - 1, len(strip_b) - 1
    while ia < na or ib < nb:
        if ia < na and ib < nb:
            ta_next = (ia + 1) / na
            tb_next = (ib + 1) / nb
            if abs(ta_next - tb_next) < 0.35:
                q = (strip_a[ia], strip_a[ia + 1], strip_b[ib + 1], strip_b[ib])
                mu = 0.25 * (uv_a[ia][0] + uv_a[ia + 1][0] + uv_b2[ib + 1][0] + uv_b2[ib][0])
                mv = 0.25 * (uv_a[ia][1] + uv_a[ia + 1][1] + uv_b2[ib + 1][1] + uv_b2[ib][1])
                _make_bm_face(bm, q, cat_slot, cad_idx, cad_idx_layer, _surface_normal(gprop, mu, mv))
                ia += 1
                ib += 1
            elif ta_next < tb_next:
                tri = (strip_a[ia], strip_a[ia + 1], strip_b[ib])
                mu = (uv_a[ia][0] + uv_a[ia + 1][0] + uv_b2[ib][0]) / 3.0
                mv = (uv_a[ia][1] + uv_a[ia + 1][1] + uv_b2[ib][1]) / 3.0
                _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _surface_normal(gprop, mu, mv))
                ia += 1
            else:
                tri = (strip_a[ia], strip_b[ib + 1], strip_b[ib])
                mu = (uv_a[ia][0] + uv_b2[ib + 1][0] + uv_b2[ib][0]) / 3.0
                mv = (uv_a[ia][1] + uv_b2[ib + 1][1] + uv_b2[ib][1]) / 3.0
                _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _surface_normal(gprop, mu, mv))
                ib += 1
        elif ia < na:
            tri = (strip_a[ia], strip_a[ia + 1], strip_b[ib])
            mu = (uv_a[ia][0] + uv_a[ia + 1][0] + uv_b2[ib][0]) / 3.0
            mv = (uv_a[ia][1] + uv_a[ia + 1][1] + uv_b2[ib][1]) / 3.0
            _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _surface_normal(gprop, mu, mv))
            ia += 1
        else:
            tri = (strip_a[ia], strip_b[ib + 1], strip_b[ib])
            mu = (uv_a[ia][0] + uv_b2[ib + 1][0] + uv_b2[ib][0]) / 3.0
            mv = (uv_a[ia][1] + uv_b2[ib + 1][1] + uv_b2[ib][1]) / 3.0
            _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _surface_normal(gprop, mu, mv))
            ib += 1

    return True


def _mesh_dome_quad_grid(
    bm, vert_map, face, surf, gprop, outer_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, scale, pillow_rings=0
):
    """
    Quad-Sphere / Coons-Projected Dome Mesher for 1-edge or 2-edge curved
    surfaces (e.g. Spheres, hemispheres, cockpit canopies, B-Spline domes,
    Torus caps) where standard 4-edge quad grids do not apply.

    Splits the closed N-vertex boundary ring into 4 balanced rails (s0, s1, s0, s1),
    evaluates a lifted 3D Coons patch, and projects every interior vertex onto
    the exact mathematical CAD surface (analytic radial projection for Spheres,
    ShapeAnalysis_Surface for general NURBS/Tori) — zero UV pole singularities,
    100% pure quads, 100% watertight to boundary edges!
    """
    if len(outer_runs) == 3:
        # 3-edge pole+seam dome (e.g. OCCT 360° hemisphere: [equator, seam_up, seam_down]):
        # isolate the single non-seam closed boundary ring!
        e0, e1, e2 = outer_runs[0][0], outer_runs[1][0], outer_runs[2][0]
        if e1.IsSame(e2):
            ring_runs = [outer_runs[0]]
        elif e0.IsSame(e2):
            ring_runs = [outer_runs[1]]
        elif e0.IsSame(e1):
            ring_runs = [outer_runs[2]]
        else:
            return False
    elif len(outer_runs) in (1, 2):
        ring_runs = outer_runs
    else:
        return False

    ring_v, ring_uv = _runs_to_loop_with_uvs(ring_runs, face)
    n = len(ring_v)
    if n < 4 or (n % 2 != 0):
        return False

    # Choose balanced 4-side split: 2*(s0 + s1) == n, with s0 >= s1 >= 1
    s1 = max(1, n // 4)
    s0 = (n // 2) - s1
    if s0 < 1 or s1 < 1:
        return False

    # For 2-edge domes (e.g. 6|6), rotate ring so the 2 sharp corners sit
    # symmetrically at the midpoints of the Right and Left rails!
    if len(ring_runs) == 2:
        rot = (-(s0 + s1 // 2)) % n
        ring_v = ring_v[rot:] + ring_v[:rot]
        ring_uv = ring_uv[rot:] + ring_uv[:rot]

    # Record exact analytic normals on all boundary vertices
    for v, uv in zip(ring_v, ring_uv):
        nv = _surface_normal(gprop, uv[0], uv[1])
        if nv is not None:
            vert_normals[(cad_idx, v)] = nv

    # Optional concentric O-grid pillow rings stepping smoothly toward the apex
    # along the exact CAD surface (keeps 100% pure quads, valence-4 boundary flow,
    # zero radial fans, and dramatically reduces chordal sag on large domes!)
    inv_scale = (1.0 / scale) if scale > 1e-9 else 1000.0
    u_min_s, u_max_s = surf.FirstUParameter(), surf.LastUParameter()
    v_min_s, v_max_s = surf.FirstVParameter(), surf.LastVParameter()
    u_mid = 0.5 * (u_min_s + u_max_s)
    v_mid = 0.5 * (v_min_s + v_max_s)

    # Initial rough chord center for apex lift calculation
    b_p_init = [ring_v[i].co * inv_scale for i in range(n)]
    p_chord = sum(b_p_init, Vector((0.0, 0.0, 0.0))) / n
    stype = surf.GetType()
    is_sphere = (stype == GeomAbs_Sphere)

    if is_sphere:
        sph = surf.Sphere()
        sph_c_gp = sph.Location()
        sph_c = Vector((sph_c_gp.X(), sph_c_gp.Y(), sph_c_gp.Z()))
        sph_r = sph.Radius()
        dir_sum = Vector((0.0, 0.0, 0.0))
        for k in range(4):
            uk = u_min_s + (u_max_s - u_min_s) * ((k + 0.5) / 4.0)
            pk_gp = surf.Value(uk, v_mid)
            dir_sum += (Vector((pk_gp.X(), pk_gp.Y(), pk_gp.Z())) - sph_c)
        if dir_sum.length > 1e-6:
            apex_dir = dir_sum.normalized()
        else:
            p_mid_gp = surf.Value(u_mid, v_mid)
            apex_dir = (Vector((p_mid_gp.X(), p_mid_gp.Y(), p_mid_gp.Z())) - sph_c).normalized()
        p_mid = sph_c + apex_dir * sph_r
        mid_normal = _surface_normal(gprop, u_mid, v_mid)
        p_mid_gp = surf.Value(u_mid, v_mid)
        rad_mid = (Vector((p_mid_gp.X(), p_mid_gp.Y(), p_mid_gp.Z())) - sph_c).normalized()
        normal_sign = -1.0 if (mid_normal is not None and rad_mid.dot(mid_normal) < 0.0) else 1.0
        sas = None
    else:
        p_mid_gp = surf.Value(u_mid, v_mid)
        p_mid = Vector((p_mid_gp.X(), p_mid_gp.Y(), p_mid_gp.Z()))
        mid_normal = _surface_normal(gprop, u_mid, v_mid)
        sph_c = None
        sph_r = 0.0
        normal_sign = 1.0
        try:
            sas = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
        except Exception:
            sas = None

    def _project_point_to_dome(p_est):
        if is_sphere:
            d = p_est - sph_c
            if d.length < 1e-6:
                d = (p_mid - sph_c)
                if d.length < 1e-6:
                    d = Vector((0.0, 0.0, 1.0))
            d.normalize()
            p_proj = sph_c + d * sph_r
            bv = _get_or_create_vert(bm, vert_map, gp_Pnt(p_proj.x, p_proj.y, p_proj.z), scale)
            nv = d * normal_sign
        elif sas is not None:
            uv_gp = sas.ValueOfUV(gp_Pnt(p_est.x, p_est.y, p_est.z), 1e-4)
            p_surf = surf.Value(uv_gp.X(), uv_gp.Y())
            bv = _get_or_create_vert(bm, vert_map, p_surf, scale)
            nv = _surface_normal(gprop, uv_gp.X(), uv_gp.Y()) or mid_normal
        else:
            bv = _get_or_create_vert(bm, vert_map, gp_Pnt(p_est.x, p_est.y, p_est.z), scale)
            nv = mid_normal
        if nv is not None:
            vert_normals[(cad_idx, bv)] = nv
        return bv, nv

    active_ring_v = list(ring_v)
    k_pillow = max(0, int(pillow_rings))
    if k_pillow > 0:
        # Step inward cleanly toward apex using progressive cosine easing so
        # concentric O-grid rings transition smoothly into the inner s0 x s1 cap
        max_frac = min(0.62, 0.16 * k_pillow + 0.14)
        ring_fracs = refinement.progressive_ring_fractions(k_pillow, max_frac=max_frac, mode="cosine")
        outer_pts_3d = [v.co * inv_scale for v in ring_v]
        prev_ring = active_ring_v
        for frac in ring_fracs:
            next_ring = []
            for p_b in outer_pts_3d:
                if is_sphere:
                    # Spherical linear interpolation (slerp) along exact great circle to apex
                    v_b = (p_b - sph_c).normalized()
                    v_a = (p_mid - sph_c).normalized()
                    dot_ba = max(-1.0, min(1.0, v_b.dot(v_a)))
                    omega = math.acos(dot_ba)
                    if omega > 1e-4:
                        sin_o = math.sin(omega)
                        d_dir = (
                            v_b * (math.sin((1.0 - frac) * omega) / sin_o)
                            + v_a * (math.sin(frac * omega) / sin_o)
                        )
                        p_est = sph_c + d_dir * sph_r
                    else:
                        p_est = p_b.lerp(p_mid, frac)
                else:
                    p_est = p_b.lerp(p_mid, frac)
                bv, _nv = _project_point_to_dome(p_est)
                next_ring.append(bv)
            # Stitch pure quad ring between prev_ring and next_ring
            for i in range(n):
                i_next = (i + 1) % n
                q_ring = (prev_ring[i], prev_ring[i_next], next_ring[i_next], next_ring[i])
                tn_r = _compute_conditioned_target_normal(
                    q_ring, vert_normals, cad_idx, gprop=gprop, scale=scale, sas=sas, fallback_normal=mid_normal
                )
                _make_bm_face(bm, q_ring, cat_slot, cad_idx, cad_idx_layer, tn_r)
            prev_ring = next_ring
        active_ring_v = prev_ring

    # Slice the 4 boundary rails of the inner cap (sharing the 4 corners)
    bottom_v = [active_ring_v[i] for i in range(s0 + 1)]
    right_v = [active_ring_v[(s0 + j) % n] for j in range(s1 + 1)]
    top_v = [active_ring_v[(2 * s0 + s1 - i) % n] for i in range(s0 + 1)]
    left_v = [active_ring_v[(n - j) % n] for j in range(s1 + 1)]

    b_p = [v.co * inv_scale for v in bottom_v]
    r_p = [v.co * inv_scale for v in right_v]
    t_p = [v.co * inv_scale for v in top_v]
    l_p = [v.co * inv_scale for v in left_v]
    c00, c10, c01, c11 = b_p[0], b_p[-1], t_p[0], t_p[-1]
    p_cap_chord = 0.25 * (c00 + c10 + c01 + c11)
    apex_lift = p_mid - p_cap_chord

    cols = s0 + 1
    rows = s1 + 1
    grid = [[None] * cols for _ in range(rows)]
    grid_n = [[None] * cols for _ in range(rows)]

    for j in range(rows):
        t = j / s1
        for i in range(cols):
            s = i / s0
            if j == 0:
                v = bottom_v[i]
                n_vec = vert_normals.get((cad_idx, v), mid_normal)
            elif j == rows - 1:
                v = top_v[i]
                n_vec = vert_normals.get((cad_idx, v), mid_normal)
            elif i == 0:
                v = left_v[j]
                n_vec = vert_normals.get((cad_idx, v), mid_normal)
            elif i == cols - 1:
                v = right_v[j]
                n_vec = vert_normals.get((cad_idx, v), mid_normal)
            else:
                # 3D bilinear Coons patch + smooth dome lift
                p_coons = (
                    b_p[i] * (1.0 - t) + t_p[i] * t
                    + l_p[j] * (1.0 - s) + r_p[j] * s
                    - (
                        c00 * ((1.0 - s) * (1.0 - t))
                        + c10 * (s * (1.0 - t))
                        + c01 * ((1.0 - s) * t)
                        + c11 * (s * t)
                    )
                )
                lift = math.sin(math.pi * s) * math.sin(math.pi * t)
                p_est = p_coons + apex_lift * lift

                if is_sphere:
                    d = p_est - sph_c
                    if d.length < 1e-6:
                        d = apex_lift if apex_lift.length > 1e-6 else Vector((0.0, 0.0, 1.0))
                    d.normalize()
                    p_proj = sph_c + d * sph_r
                    v = _get_or_create_vert(bm, vert_map, gp_Pnt(p_proj.x, p_proj.y, p_proj.z), scale)
                    n_vec = d * normal_sign
                elif sas is not None:
                    uv_gp = sas.ValueOfUV(gp_Pnt(p_est.x, p_est.y, p_est.z), 1e-4)
                    p_surf = surf.Value(uv_gp.X(), uv_gp.Y())
                    v = _get_or_create_vert(bm, vert_map, p_surf, scale)
                    n_vec = _surface_normal(gprop, uv_gp.X(), uv_gp.Y()) or mid_normal
                else:
                    v = _get_or_create_vert(bm, vert_map, gp_Pnt(p_est.x, p_est.y, p_est.z), scale)
                    n_vec = mid_normal

                if n_vec is not None:
                    vert_normals[(cad_idx, v)] = n_vec

            grid[j][i] = v
            grid_n[j][i] = n_vec

    # Stitch pure quads across the dome using conditioned target normals
    for j in range(s1):
        for i in range(s0):
            q_verts = (grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])
            target_n = _compute_conditioned_target_normal(
                q_verts,
                vert_normals,
                cad_idx,
                gprop=gprop,
                scale=scale,
                sas=sas,
                fallback_normal=mid_normal,
            )
            _make_bm_face(bm, q_verts, cat_slot, cad_idx, cad_idx_layer, target_n)

    return True


def _mesh_3way_corner(
    bm, vert_map, face, surf, gprop, outer_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, scale
):
    """
    Handles 3-sided fillet corners (e.g. spherical/toroidal corners where 3 fillets meet).
    When each edge has 3 vertices (2 segments), builds 3 pure quads meeting at a center vertex.
    Otherwise builds a smooth barycentric UV grid.
    """
    if len(outer_runs) != 3:
        return False

    (e0, v0), (e1, v1), (e2, v2) = outer_runs
    if not (len(v0) == len(v1) == len(v2)):
        return False

    k = len(v0)
    uv0 = _sample_edge_uvs(e0, face, k)
    uv1 = _sample_edge_uvs(e1, face, k)
    uv2 = _sample_edge_uvs(e2, face, k)

    # Record boundary normals
    for v_list, uv_list in ((v0, uv0), (v1, uv1), (v2, uv2)):
        for v, uv in zip(v_list, uv_list):
            n = _surface_normal(gprop, uv[0], uv[1])
            if n is not None:
                vert_normals[(cad_idx, v)] = n

    # Special case: 2 segments per edge -> 3 pure quads around center!
    if k == 3:
        cu = (uv0[1][0] + uv1[1][0] + uv2[1][0]) / 3.0
        cv = (uv0[1][1] + uv1[1][1] + uv2[1][1]) / 3.0
        center_v = _get_or_create_vert(bm, vert_map, surf.Value(cu, cv), scale)
        cn = _surface_normal(gprop, cu, cv)
        if cn is not None:
            vert_normals[(cad_idx, center_v)] = cn

        quads = [
            (v0[0], v0[1], center_v, v2[1]),
            (v0[1], v0[2], v1[1], center_v),
            (v1[1], v1[2], v2[1], center_v),
        ]
        for q in quads:
            _make_bm_face(bm, q, cat_slot, cad_idx, cad_idx_layer, cn)
        return True

    if k == 2:
        cu = (uv0[0][0] + uv1[0][0] + uv2[0][0]) / 3.0
        cv = (uv0[0][1] + uv1[0][1] + uv2[0][1]) / 3.0
        cn = _surface_normal(gprop, cu, cv)
        _make_bm_face(bm, (v0[0], v1[0], v2[0]), cat_slot, cad_idx, cad_idx_layer, cn)
        return True

    # General k >= 4: barycentric triangular UV grid
    # Corners: A = v0[0], B = v1[0], C = v2[0]
    n_steps = k - 1
    uvA, uvB, uvC = uv0[0], uv1[0], uv2[0]
    tri_grid = {}

    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            m = n_steps - i - j
            if j == 0:
                v = v0[i]
                uv = uv0[i]
            elif m == 0:
                v = v1[j]
                uv = uv1[j]
            elif i == 0:
                v = v2[n_steps - j]
                uv = uv2[n_steps - j]
            else:
                wa = m / n_steps
                wb = i / n_steps
                wc = j / n_steps
                uv = (
                    wa * uvA[0] + wb * uvB[0] + wc * uvC[0],
                    wa * uvA[1] + wb * uvB[1] + wc * uvC[1],
                )
                v = _get_or_create_vert(bm, vert_map, surf.Value(uv[0], uv[1]), scale)
                n = _surface_normal(gprop, uv[0], uv[1])
                if n is not None:
                    vert_normals[(cad_idx, v)] = n
            tri_grid[(i, j)] = (v, uv)

    for i in range(n_steps):
        for j in range(n_steps - i):
            v00, uv00 = tri_grid[(i, j)]
            v10, uv10 = tri_grid[(i + 1, j)]
            v01, uv01 = tri_grid[(i, j + 1)]
            tn = _surface_normal(
                gprop,
                (uv00[0] + uv10[0] + uv01[0]) / 3.0,
                (uv00[1] + uv10[1] + uv01[1]) / 3.0,
            )
            _make_bm_face(bm, (v00, v10, v01), cat_slot, cad_idx, cad_idx_layer, tn)

            if i + j < n_steps - 1:
                v11, uv11 = tri_grid[(i + 1, j + 1)]
                tn2 = _surface_normal(
                    gprop,
                    (uv10[0] + uv11[0] + uv01[0]) / 3.0,
                    (uv10[1] + uv11[1] + uv01[1]) / 3.0,
                )
                _make_bm_face(bm, (v10, v11, v01), cat_slot, cad_idx, cad_idx_layer, tn2)

    return True


def _point_to_segment_dist_2d(p, a, b):
    """Returns shortest 2D Euclidean distance from point `p` to segment `a-b`."""
    ab = b - a
    len_sq = ab.length_squared
    if len_sq < 1e-12:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / len_sq))
    proj = a + ab * t
    return (p - proj).length


def _signed_area_2d(pts):
    """Returns signed area of a 2D polygon (>0 for CCW, <0 for CW)."""
    area = 0.0
    n = len(pts)
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        area += p0.x * p1.y - p1.x * p0.y
    return 0.5 * area


def _compute_outward_offset_loop_2d(hole_pts, offset_dist):
    """
    Offsets a 2D hole loop outward (into the surrounding flat face) by `offset_dist`
    with miter clamping so sharp corners never spike.
    """
    n = len(hole_pts)
    ccw = _signed_area_2d(hole_pts) > 0.0

    edge_normals = []
    for i in range(n):
        d = hole_pts[(i + 1) % n] - hole_pts[i]
        if d.length > 1e-9:
            d = d.normalized()
        # Outward from hole: right normal for CCW, left normal for CW
        en = Vector((d.y, -d.x)) if ccw else Vector((-d.y, d.x))
        edge_normals.append(en)

    out_pts = []
    for i in range(n):
        n_prev = edge_normals[(i - 1) % n]
        n_curr = edge_normals[i]
        bisector = n_prev + n_curr
        if bisector.length < 1e-6:
            offset_vec = n_curr * offset_dist
        else:
            bisector.normalize()
            cos_half = max(0.35, bisector.dot(n_curr))
            miter_len = min(offset_dist / cos_half, offset_dist * 1.5)
            offset_vec = bisector * miter_len
        out_pts.append(hole_pts[i] + offset_vec)
    return out_pts


def _mesh_periodic_ring(
    bm, vert_map, face, surf, gprop, outer_runs, inner_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, category, params
):
    """
    Handles 360-degree periodic tubes & fillet rings (Cylinders, Cones, Tori,
    revolved fillets) that OpenCASCADE represents as 2 separate closed loops
    (1 outer wire + 1 inner wire, no seam edge).
    Generates 100% pure quad rings around 360° with exact analytic CAD normals.
    """
    if len(inner_runs) != 1:
        return False

    loop_a_v, loop_a_uv = _runs_to_loop_with_uvs(outer_runs, face)
    loop_b_v, loop_b_uv = _runs_to_loop_with_uvs(inner_runs[0], face)

    na = len(loop_a_v)
    nb = len(loop_b_v)
    if na < 3 or nb < 3:
        return False

    # Identify which UV axis is periodic (the ring) vs profile (across the fillet/cylinder)
    u_vals_a = [uv[0] for uv in loop_a_uv]
    v_vals_a = [uv[1] for uv in loop_a_uv]
    u_span_a = max(u_vals_a) - min(u_vals_a)
    v_span_a = max(v_vals_a) - min(v_vals_a)

    if u_span_a >= v_span_a:
        ring_axis = 0  # u = around circle, v = along cylinder/fillet profile
    else:
        ring_axis = 1  # v = around circle, u = along profile

    prof_axis = 1 - ring_axis

    prof_a = sum(uv[prof_axis] for uv in loop_a_uv) / na
    prof_b = sum(uv[prof_axis] for uv in loop_b_uv) / nb

    # On periodic profile surfaces (e.g. Torus), clamp into face's exact UV bounds
    # so a 90° concave fillet never wraps the 270° long way around the torus!
    if prof_axis == 1 and surf.IsVPeriodic():
        v_min, v_max = surf.FirstVParameter(), surf.LastVParameter()
        period = surf.VPeriod()
        while prof_a < v_min - 1e-4:
            prof_a += period
        while prof_a > v_max + 1e-4:
            prof_a -= period
        while prof_b < v_min - 1e-4:
            prof_b += period
        while prof_b > v_max + 1e-4:
            prof_b -= period
    elif prof_axis == 0 and surf.IsUPeriodic():
        u_min, u_max = surf.FirstUParameter(), surf.LastUParameter()
        period = surf.UPeriod()
        while prof_a < u_min - 1e-4:
            prof_a += period
        while prof_a > u_max + 1e-4:
            prof_a -= period
        while prof_b < u_min - 1e-4:
            prof_b += period
        while prof_b > u_max + 1e-4:
            prof_b -= period

    prof_span = abs(prof_b - prof_a)
    if prof_span < 1e-6:
        return False

    # Ensure loop_b winds in the same 3D direction as loop_a
    # Compare tangent at start of loop_a against nearest segment in loop_b
    def _nearest_idx(target_co, verts):
        best_i = 0
        best_d = (verts[0].co - target_co).length_squared
        for idx in range(1, len(verts)):
            d = (verts[idx].co - target_co).length_squared
            if d < best_d:
                best_d = d
                best_i = idx
        return best_i

    b_start = _nearest_idx(loop_a_v[0].co, loop_b_v)
    tan_a = (loop_a_v[1].co - loop_a_v[0].co)
    tan_b_fwd = (loop_b_v[(b_start + 1) % nb].co - loop_b_v[b_start].co)
    tan_b_rev = (loop_b_v[(b_start - 1) % nb].co - loop_b_v[b_start].co)

    if tan_a.dot(tan_b_rev) > tan_a.dot(tan_b_fwd):
        loop_b_v = list(reversed(loop_b_v))
        loop_b_uv = list(reversed(loop_b_uv))
        b_start = _nearest_idx(loop_a_v[0].co, loop_b_v)

    # Circularly rotate loop_b so index 0 aligns with loop_a[0] (zero twist)
    loop_b_v = loop_b_v[b_start:] + loop_b_v[:b_start]
    loop_b_uv = loop_b_uv[b_start:] + loop_b_uv[:b_start]

    # Determine profile segment count (1 for straight cylinder/cone, fillet_segments for torus fillet)
    stype = surf.GetType()
    if stype in (GeomAbs_Cylinder,):
        n_prof = 1
    elif stype == GeomAbs_Torus:
        fillet_segments = max(1, int(params["fillet_segments"]))
        fillet_proportional = bool(params["fillet_proportional"])
        fillet_max_radius = max(0.1, float(params["fillet_max_radius"]))
        angle_factor = prof_span / (math.pi * 0.5)
        if category == "FILLET":
            if fillet_proportional:
                r = surf.Torus().MinorRadius()
                rad_ratio = min(r / fillet_max_radius, 1.5)
                rad_factor = 0.5 + 0.75 * math.sqrt(max(rad_ratio, 0.01))
                n_prof = max(1, round(fillet_segments * angle_factor * rad_factor))
            else:
                n_prof = max(1, round(fillet_segments * angle_factor))
        else:
            curve_res = max(4, int(params["curve_resolution"]))
            n_prof = max(2, round(curve_res * (prof_span / (2.0 * math.pi))))
    else:
        fillet_segments = max(1, int(params["fillet_segments"]))
        n_prof = fillet_segments if category == "FILLET" else max(2, fillet_segments)

    scale = params["scale_factor"]

    # Record boundary normals
    for v, uv in zip(loop_a_v, loop_a_uv):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n
    for v, uv in zip(loop_b_v, loop_b_uv):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n

    # Build intermediate profile rings
    rings_v = [loop_a_v]
    rings_uv = [loop_a_uv]

    for r in range(1, n_prof):
        frac = r / n_prof
        p_val = prof_a + (prof_b - prof_a) * frac
        ring_v = []
        ring_uv = []
        for i in range(na):
            r_val = loop_a_uv[i][ring_axis]
            uv = (r_val, p_val) if ring_axis == 0 else (p_val, r_val)
            v = _get_or_create_vert(bm, vert_map, surf.Value(uv[0], uv[1]), scale)
            n = _surface_normal(gprop, uv[0], uv[1])
            if n is not None:
                vert_normals[(cad_idx, v)] = n
            ring_v.append(v)
            ring_uv.append(uv)
        rings_v.append(ring_v)
        rings_uv.append(ring_uv)

    rings_v.append(loop_b_v)
    rings_uv.append(loop_b_uv)

    # Conditioned wrap-free target normal with 3D centroid projection fallback
    try:
        sas = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
    except Exception:
        sas = None

    def _avg_corner_normal_ring(verts_tuple):
        return _compute_conditioned_target_normal(
            verts_tuple, vert_normals, cad_idx, gprop=gprop, scale=scale, sas=sas
        )

    # Stitch all pure quad bands between consecutive rings
    for r in range(len(rings_v) - 1):
        ra_v, ra_uv = rings_v[r], rings_uv[r]
        rb_v, rb_uv = rings_v[r + 1], rings_uv[r + 1]
        if len(ra_v) == len(rb_v):
            n_ring = len(ra_v)
            for i in range(n_ring):
                i_next = (i + 1) % n_ring
                q = (ra_v[i], ra_v[i_next], rb_v[i_next], rb_v[i])
                _make_bm_face(bm, q, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal_ring(q))
        else:
            # Unequal ring counts: zip cleanly with quads + minimal transition tris
            ia, ib = 0, 0
            la, lb = len(ra_v), len(rb_v)
            while ia < la or ib < lb:
                ia_next = (ia + 1) % la
                ib_next = (ib + 1) % lb
                if ia < la and ib < lb:
                    ta = (ia + 1) / la
                    tb = (ib + 1) / lb
                    if abs(ta - tb) < 0.35:
                        q = (ra_v[ia], ra_v[ia_next], rb_v[ib_next], rb_v[ib])
                        _make_bm_face(bm, q, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal_ring(q))
                        ia += 1
                        ib += 1
                    elif ta < tb:
                        tri = (ra_v[ia], ra_v[ia_next], rb_v[ib % lb])
                        _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal_ring(tri))
                        ia += 1
                    else:
                        tri = (ra_v[ia % la], rb_v[ib_next], rb_v[ib])
                        _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal_ring(tri))
                        ib += 1
                elif ia < la:
                    tri = (ra_v[ia], ra_v[ia_next], rb_v[0])
                    _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal_ring(tri))
                    ia += 1
                else:
                    tri = (ra_v[0], rb_v[ib_next], rb_v[ib])
                    _make_bm_face(bm, tri, cat_slot, cad_idx, cad_idx_layer, _avg_corner_normal_ring(tri))
                    ib += 1

    return True


# ---------------------------------------------------------------------------
# Stage 3: Flat & Trimmed Face Handler
# ---------------------------------------------------------------------------

def _emit_planar_patch_to_bmesh(
    bm, vert_map, surf, patch, pinned_vert_map, plane_n,
    cat_slot, cad_idx, cad_idx_layer, vert_normals, scale
):
    """
    Transfers a 2D `topology.PlanarPatch2D` onto the 3D OCCT plane `surf` and
    creates its bmesh faces, reusing exact shared `BMVert`s for pinned boundary
    indices so neighboring CAD faces remain 100% watertight.
    Returns (patch_bm_verts, created_bm_faces).
    """
    bm_verts = [None] * len(patch.points)
    for idx, (u, v) in enumerate(patch.points):
        if idx in pinned_vert_map:
            bv = pinned_vert_map[idx]
        else:
            pnt = surf.Value(u, v)
            bv = _get_or_create_vert(bm, vert_map, pnt, scale)
        bm_verts[idx] = bv
        if plane_n is not None:
            vert_normals[(cad_idx, bv)] = plane_n

    created = []
    for face_indices in patch.faces:
        f_verts = tuple(bm_verts[i] for i in face_indices)
        f = _make_bm_face(bm, f_verts, cat_slot, cad_idx, cad_idx_layer, plane_n)
        if f is not None:
            created.append(f)
    return bm_verts, created


def _mesh_flat_face(
    bm, vert_map, face, gprop, outer_runs, inner_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, params
):
    """
    Topology-aware planar face mesher:
      - Simple flat faces (no holes):
          * If `flat_face_mode == 'TOPOLOGY_QUAD'` and a 4-sided flat face has
            a dense curved extrusion on one side (e.g. 13|2|2|2), uses
            `topology.plan_dense_boundary_flat_patch` for T-junction-free
            quad step-downs + relaxation.
          * Otherwise clean N-gon, Planar Quads, or Planar Tris.
      - Flat faces WITH interior extrusions / holes (`inner_runs`):
          * Uses `topology.plan_interior_extrusion_patch` to build supporting
            boundary loops, symmetric 3-to-1 pole step-downs, and planar
            Laplacian relaxation.
          * If the reduced loop matches the outer boundary 1-to-1, bridges
            directly with 100% pure quads; otherwise fills the simplified outer
            annulus cleanly and dissolves/joins according to `flat_face_mode`.
    """
    flat_face_mode = params["flat_face_mode"]
    scale = params["scale_factor"]
    enable_stepdown = bool(params.get("enable_stepdown", True))
    relax_iters = int(params.get("relax_iterations", 8))

    outer_verts, outer_uvs = _runs_to_loop_with_uvs(outer_runs, face)
    if len(outer_verts) < 3:
        return

    # Constant plane normal from first outer UV
    plane_n = _surface_normal(gprop, outer_uvs[0][0], outer_uvs[0][1])

    # --- Case 1: Flat face WITHOUT inner holes ---
    if not inner_runs:
        # Check for a 4-sided subdivided planar quad grid (e.g. prism side walls / base
        # carrying balanced edge loops from a holed flat face: 4|2|4|2 or 4|3|4|3)
        if flat_face_mode in ("TOPOLOGY_QUAD", "PLANAR_QUAD") and len(outer_runs) == 4:
            (_e0, v0), (_e1, v1), (_e2, v2), (_e3, v3) = outer_runs
            if len(v0) == len(v2) and len(v1) == len(v3) and (len(v0) > 2 or len(v1) > 2):
                surf = BRepAdaptor_Surface(face, True)
                handled = _mesh_quad_grid(
                    bm, vert_map, face, surf, gprop, outer_runs, cat_slot,
                    cad_idx, cad_idx_layer, vert_normals, scale,
                )
                if handled:
                    return {
                        "topo_strategy": "planar_quad_grid",
                        "topo_attempted": "planar_quad_grid",
                        "topo_rejections": "",
                        "mean_quad_aspect": "",
                        "max_quad_aspect": "",
                        "poles_3_5_6p": "0/0/0",
                    }

        # Check for boundary-touching dense extrusion (e.g. 13|2|2|2) in Topology Quad mode
        if flat_face_mode == "TOPOLOGY_QUAD" and enable_stepdown and len(outer_runs) == 4:
            surf = BRepAdaptor_Surface(face, True)
            sides_v = []
            sides_uv = []
            for edge, verts in outer_runs:
                uvs = _sample_edge_uvs_matching_verts(edge, face, verts)
                sides_v.append(list(verts))
                sides_uv.append(uvs)

            patch = topology.plan_dense_boundary_flat_patch(sides_uv, relax_iters=relax_iters)
            if patch is not None:
                pinned_map = {}
                boundary_lookup = []
                for sv, suv in zip(sides_v, sides_uv):
                    for bv, uv in zip(sv, suv):
                        boundary_lookup.append((uv, bv))
                for pidx in patch.pinned:
                    pu, pv = patch.points[pidx]
                    best_bv = None
                    best_d = 1e9
                    for (bu, bv_u), bv in boundary_lookup:
                        d = (pu - bu) * (pu - bu) + (pv - bv_u) * (pv - bv_u)
                        if d < best_d:
                            best_d = d
                            best_bv = bv
                    if best_bv is not None and best_d < 1e-4:
                        pinned_map[pidx] = best_bv

                _emit_planar_patch_to_bmesh(
                    bm, vert_map, surf, patch, pinned_map, plane_n,
                    cat_slot, cad_idx, cad_idx_layer, vert_normals, scale,
                )
                q = topology.evaluate_patch_quality(patch)
                return {
                    "topo_strategy": "dense_boundary_pocket",
                    "topo_attempted": "dense_boundary_pocket",
                    "topo_rejections": "",
                    "mean_quad_aspect": q["mean_quad_aspect"],
                    "max_quad_aspect": q["max_quad_aspect"],
                    "poles_3_5_6p": f"{q['interior_poles']['3']}/{q['interior_poles']['5']}/{q['interior_poles']['6+']}",
                }

        # Multi-edge flat face without holes (e.g. 6-edge curved+straight base plate):
        # Use structured Quad-Core + narrow border paving instead of radial ear-clipping!
        if flat_face_mode in ("TOPOLOGY_QUAD", "PLANAR_QUAD") and len(outer_verts) > 4:
            surf = BRepAdaptor_Surface(face, True)
            outer_2d_tuples = [(u, v) for (u, v) in outer_uvs]
            qc_res = topology.build_quad_core_patch_2d(
                outer_2d_tuples,
                holes_pts=(),
                align_to_longest_edge=True,
                relax_iters=max(4, relax_iters),
                max_grid_cells=18,
            )
            if qc_res is not None:
                patch, o_idx, _ = qc_res
                pinned_map = {idx: bv for idx, bv in zip(o_idx, outer_verts)}
                _emit_planar_patch_to_bmesh(
                    bm, vert_map, surf, patch, pinned_map, plane_n,
                    cat_slot, cad_idx, cad_idx_layer, vert_normals, scale,
                )
                q = topology.evaluate_patch_quality(patch)
                return {
                    "topo_strategy": "planar_quad_core",
                    "topo_attempted": "planar_quad_core",
                    "topo_rejections": "",
                    "mean_quad_aspect": q["mean_quad_aspect"],
                    "max_quad_aspect": q["max_quad_aspect"],
                    "poles_3_5_6p": f"{q['interior_poles']['3']}/{q['interior_poles']['5']}/{q['interior_poles']['6+']}",
                }

        for v in outer_verts:
            if plane_n is not None:
                vert_normals[(cad_idx, v)] = plane_n

        f = _make_bm_face(bm, outer_verts, cat_slot, cad_idx, cad_idx_layer, plane_n)
        if f is None and len(outer_verts) >= 3:
            # Guard: if outer_verts has a pinch/duplicate vertex preventing direct N-gon
            # creation, tessellate in 2D UV space so this flat CAD face is NEVER dropped!
            poly_2d = [[Vector((u, v)) for (u, v) in outer_uvs]]
            tris_fb = tessellate_polygon(poly_2d)
            created_fb = []
            for i0, i1, i2 in tris_fb:
                tf = _make_bm_face(
                    bm, (outer_verts[i0], outer_verts[i1], outer_verts[i2]),
                    cat_slot, cad_idx, cad_idx_layer, plane_n,
                )
                if tf is not None:
                    created_fb.append(tf)
            if flat_face_mode == "NGON" and created_fb:
                _dissolve_coplanar_interior_edges(bm, created_fb, cad_idx, cad_idx_layer, plane_n)
            elif flat_face_mode in ("PLANAR_QUAD", "TOPOLOGY_QUAD") and created_fb:
                bmesh.ops.join_triangles(
                    bm, faces=created_fb, angle_face_threshold=0.05, angle_shape_threshold=0.7
                )
            return {}
        if f is not None and flat_face_mode in ("PLANAR_TRI", "PLANAR_QUAD", "TOPOLOGY_QUAD"):
            if len(outer_verts) > 4:
                res = bmesh.ops.triangulate(bm, faces=[f])
                if flat_face_mode in ("PLANAR_QUAD", "TOPOLOGY_QUAD") and res.get("faces"):
                    bmesh.ops.join_triangles(
                        bm,
                        faces=res["faces"],
                        angle_face_threshold=0.05,
                        angle_shape_threshold=0.7,
                    )
        return {}

    # --- Case 2: Flat face WITH interior extrusions / holes ---
    surf = BRepAdaptor_Surface(face, True)
    outer_2d_tuples = [(u, v) for (u, v) in outer_uvs]
    holes_verts = []
    holes_2d_tuples = []
    for hole_runs in inner_runs:
        h_verts, h_uvs = _runs_to_loop_with_uvs(hole_runs, face)
        if len(h_verts) >= 3:
            holes_verts.append(h_verts)
            holes_2d_tuples.append([(u, v) for (u, v) in h_uvs])

    use_collar = bool(params.get("hole_collar", True))
    req_collar_w = float(params.get("hole_collar_width", 2.0))
    collar_rings = max(1, int(params.get("hole_collar_rings", 1)))
    do_stepdown = enable_stepdown and (flat_face_mode in ("TOPOLOGY_QUAD", "PLANAR_QUAD"))

    if use_collar and req_collar_w > 0.01 and holes_2d_tuples and flat_face_mode in ("TOPOLOGY_QUAD", "PLANAR_QUAD"):
        plan_res = topology.select_and_build_planar_topology(
            outer_2d_tuples,
            holes_2d_tuples,
            collar_width=req_collar_w,
            collar_rings=collar_rings,
            enable_stepdown=do_stepdown,
            relax_iters=relax_iters,
        )
        patch = plan_res.patch
        outer_idx = plan_res.outer_idx
        active_inner_rings = plan_res.remaining_inner_rings
        fully_solved = plan_res.fully_solved
        q = plan_res.quality
        diag_info = {
            "topo_strategy": plan_res.strategy_selected,
            "topo_attempted": "|".join(plan_res.strategies_attempted),
            "topo_rejections": ";".join(f"{k}:{v}" for k, v in plan_res.rejection_reasons.items()),
            "mean_quad_aspect": q["mean_quad_aspect"],
            "max_quad_aspect": q["max_quad_aspect"],
            "poles_3_5_6p": f"{q['interior_poles']['3']}/{q['interior_poles']['5']}/{q['interior_poles']['6+']}",
        }

        pinned_map = {}
        for idx, bv in zip(outer_idx, outer_verts):
            pinned_map[idx] = bv
        cursor = len(outer_idx)
        for h_verts in holes_verts:
            for bv in h_verts:
                pinned_map[cursor] = bv
                cursor += 1

        patch_bm_verts, _ = _emit_planar_patch_to_bmesh(
            bm, vert_map, surf, patch, pinned_map, plane_n,
            cat_slot, cad_idx, cad_idx_layer, vert_normals, scale,
        )

        if fully_solved:
            return diag_info

        all_verts = [patch_bm_verts[i] for i in outer_idx]
        poly_loops_2d = [[Vector(patch.points[i]) for i in outer_idx]]
        for ring_idx in active_inner_rings:
            all_verts.extend(patch_bm_verts[i] for i in ring_idx)
            poly_loops_2d.append([Vector(patch.points[i]) for i in ring_idx])
    else:
        diag_info = {}
        all_verts = list(outer_verts)
        poly_loops_2d = [[Vector(p) for p in outer_2d_tuples]]
        for h_verts, h_2d in zip(holes_verts, holes_2d_tuples):
            all_verts.extend(h_verts)
            poly_loops_2d.append([Vector(p) for p in h_2d])

    for v in all_verts:
        if plane_n is not None:
            vert_normals[(cad_idx, v)] = plane_n

    tris = tessellate_polygon(poly_loops_2d)
    created_faces = []
    for i0, i1, i2 in tris:
        f = _make_bm_face(
            bm,
            (all_verts[i0], all_verts[i1], all_verts[i2]),
            cat_slot,
            cad_idx,
            cad_idx_layer,
            plane_n,
        )
        if f is not None:
            created_faces.append(f)

    if flat_face_mode == "NGON":
        _dissolve_coplanar_interior_edges(bm, created_faces, cad_idx, cad_idx_layer, plane_n)
    elif flat_face_mode in ("PLANAR_QUAD", "TOPOLOGY_QUAD") and created_faces:
        bmesh.ops.join_triangles(
            bm,
            faces=created_faces,
            angle_face_threshold=0.05,
            angle_shape_threshold=0.7,
        )
    return diag_info


def _mesh_adaptive_uv_projected(
    bm, vert_map, face, surf, gprop, outer_runs, inner_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, scale, params, density_scale=1.0
):
    """
    Tier 4 Recovery Strategy: Adaptive UV-Domain Tessellation with Exact CAD
    Surface Projection.

    Unlike boundary-only triangulation (which flattens curved domes/NURBS into
    chords), this strategy:
      1. Starts from exact shared boundary vertices in 2D UV space (watertight).
      2. Inserts an interior UV grid strictly inside the trimmed outer boundary
         and outside all inner holes (with boundary clearance guard).
      3. Evaluates every interior point on `BRepAdaptor_Surface` (exact 3D CAD
         surface + analytic normal).
      4. Splits containing triangles cleanly and pairs compatible triangles into
         quads via `topology.pair_triangles_to_quads_2d`.
    """
    outer_verts, outer_uvs = _runs_to_loop_with_uvs(outer_runs, face)
    if len(outer_verts) < 3:
        return False

    all_verts = list(outer_verts)
    all_uvs = [(u, v) for (u, v) in outer_uvs]
    outer_2d = list(all_uvs)
    holes_2d = []
    poly_loops_2d = [[Vector((u, v)) for (u, v) in outer_uvs]]

    pu = surf.UPeriod() if surf.IsUPeriodic() else 0.0
    pv = surf.VPeriod() if surf.IsVPeriodic() else 0.0
    outer_u_mid = 0.5 * (min(p[0] for p in outer_2d) + max(p[0] for p in outer_2d))
    outer_v_mid = 0.5 * (min(p[1] for p in outer_2d) + max(p[1] for p in outer_2d))

    for hole_runs in inner_runs:
        h_verts, h_uvs = _runs_to_loop_with_uvs(hole_runs, face)
        if len(h_verts) >= 3:
            h_tuples = [(u, v) for (u, v) in h_uvs]
            if pu > 0.0 or pv > 0.0:
                hc_u = sum(p[0] for p in h_tuples) / len(h_tuples)
                hc_v = sum(p[1] for p in h_tuples) / len(h_tuples)
                du_h = round((outer_u_mid - hc_u) / pu) * pu if pu > 0.0 else 0.0
                dv_h = round((outer_v_mid - hc_v) / pv) * pv if pv > 0.0 else 0.0
                if abs(du_h) > 1e-9 or abs(dv_h) > 1e-9:
                    h_tuples = [(u + du_h, v + dv_h) for (u, v) in h_tuples]
            all_verts.extend(h_verts)
            all_uvs.extend(h_tuples)
            holes_2d.append(h_tuples)
            poly_loops_2d.append([Vector((u, v)) for (u, v) in h_tuples])

    for v, uv in zip(all_verts, all_uvs):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n

    # Pre-check UV domain validity: reject collapsed, self-intersecting, or
    # periodic-seam-jumping UV loops (e.g. a hole crossing u=0/2pi where 2D UV
    # tessellation would bridge across the seam and create non-manifold artifacts)
    if abs(topology.signed_area_2d(outer_2d)) < 1e-8 or topology.loop_self_intersects_2d(outer_2d):
        return False

    pu = surf.UPeriod() if surf.IsUPeriodic() else 0.0
    pv = surf.VPeriod() if surf.IsVPeriodic() else 0.0
    if pu > 0.0 or pv > 0.0:
        for h_loop in holes_2d:
            nh = len(h_loop)
            for k in range(nh):
                a, b = h_loop[k], h_loop[(k + 1) % nh]
                if (pu > 0.0 and abs(a[0] - b[0]) > 0.5 * pu) or (pv > 0.0 and abs(a[1] - b[1]) > 0.5 * pv):
                    return False

    # Sample interior UV grid points via Structured Physical-Metric Quad-Core
    # (eliminates radial vertex fans, stretched diagonals, and irregular density!)
    us = [p[0] for p in outer_2d]
    vs = [p[1] for p in outer_2d]
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)
    du = u_max - u_min
    dv = v_max - v_min

    # Estimate physical 3D U-span and V-span along midlines
    len_u = len_v = 1.0
    if du > 1e-6 and dv > 1e-6:
        u_mid = 0.5 * (u_min + u_max)
        v_mid = 0.5 * (v_min + v_max)
        len_u = 0.0
        len_v = 0.0
        try:
            prev_u = surf.Value(u_min, v_mid)
            prev_v = surf.Value(u_mid, v_min)
            for k in range(1, 5):
                frac = k / 4.0
                cur_u = surf.Value(u_min + du * frac, v_mid)
                cur_v = surf.Value(u_mid, v_min + dv * frac)
                len_u += prev_u.Distance(cur_u)
                len_v += prev_v.Distance(cur_v)
                prev_u, prev_v = cur_u, cur_v
        except Exception:
            len_u = len_v = 1.0

    su = (len_u / du) if (du > 1e-6 and len_u > 1e-6) else 1.0
    sv = (len_v / dv) if (dv > 1e-6 and len_v > 1e-6) else 1.0

    try:
        sas = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
    except Exception:
        sas = None

    # Primary path: Structured Quad-Core + Narrow Border Paving in isotropic millimeter UV space
    if du > 1e-6 and dv > 1e-6 and len_u > 1e-4 and len_v > 1e-4:
        curve_res = max(6, int(params.get("curve_resolution", 16)))
        base_n = max(4, min(10, curve_res // 3))
        aspect_uv = max(0.25, min(4.0, len_u / len_v))
        scaled_n = base_n * max(1.0, float(density_scale))
        nu_tgt = max(3, min(20, int(round(scaled_n * math.sqrt(aspect_uv)))))
        nv_tgt = max(3, min(20, int(round(scaled_n / math.sqrt(aspect_uv)))))

        outer_metric = [(u * su, v * sv) for (u, v) in outer_2d]
        holes_metric = [[(u * su, v * sv) for (u, v) in h] for h in holes_2d]
        qc_res = topology.build_quad_core_patch_2d(
            outer_metric,
            holes_pts=holes_metric,
            cell_size_u=(len_u / nu_tgt),
            cell_size_v=(len_v / nv_tgt),
            align_to_longest_edge=False,
            relax_iters=6,
            max_grid_cells=22,
        )
        if qc_res is not None:
            patch, o_idx, h_idx_list = qc_res
            pinned_bm = {}
            for idx, bv in zip(o_idx, outer_verts):
                pinned_bm[idx] = bv
            h_cursor = len(outer_verts)
            for h_idx in h_idx_list:
                for idx in h_idx:
                    pinned_bm[idx] = all_verts[h_cursor]
                    h_cursor += 1

            patch_bm_verts = [None] * len(patch.points)
            patch_uvs = [None] * len(patch.points)
            for idx, (mx, my) in enumerate(patch.points):
                u_val = mx / su
                v_val = my / sv
                patch_uvs[idx] = (u_val, v_val)
                if idx in pinned_bm:
                    bv = pinned_bm[idx]
                else:
                    p3 = surf.Value(u_val, v_val)
                    bv = _get_or_create_vert(bm, vert_map, p3, scale)
                    nv = _surface_normal(gprop, u_val, v_val)
                    if nv is not None:
                        vert_normals[(cad_idx, bv)] = nv
                patch_bm_verts[idx] = bv

            created = 0
            for f_idx in patch.faces:
                f_verts = tuple(patch_bm_verts[i] for i in f_idx)
                mid_u = sum(patch_uvs[i][0] for i in f_idx) / len(f_idx)
                mid_v = sum(patch_uvs[i][1] for i in f_idx) / len(f_idx)
                tn = _surface_normal(gprop, mid_u, mid_v)
                if tn is None:
                    tn = _compute_conditioned_target_normal(
                        f_verts, vert_normals, cad_idx, gprop=gprop, scale=scale, sas=sas
                    )
                f_bm = _make_bm_face(bm, f_verts, cat_slot, cad_idx, cad_idx_layer, tn)
                if f_bm is not None:
                    created += 1
            if created > 0:
                return True

    # Fallback when domain is too narrow for an interior quad-core cell:
    # boundary-conforming UV triangulation + isotropic metric Delaunay flips
    tris = [tuple(t) for t in tessellate_polygon(poly_loops_2d)]
    if not tris:
        return False

    if du > 1e-6 and dv > 1e-6:
        curve_res = max(6, int(params.get("curve_resolution", 16)))
        base_n = max(3, min(8, curve_res // 3))
        # Estimate physical 3D U-span and V-span along midlines so narrow UV strips
        # allocate subdivisions proportionally to physical length rather than UV range.
        u_mid = 0.5 * (u_min + u_max)
        v_mid = 0.5 * (v_min + v_max)
        len_u = 0.0
        len_v = 0.0
        try:
            prev_u = surf.Value(u_min, v_mid)
            prev_v = surf.Value(u_mid, v_min)
            for k in range(1, 5):
                frac = k / 4.0
                cur_u = surf.Value(u_min + du * frac, v_mid)
                cur_v = surf.Value(u_mid, v_min + dv * frac)
                len_u += prev_u.Distance(cur_u)
                len_v += prev_v.Distance(cur_v)
                prev_u, prev_v = cur_u, cur_v
        except Exception:
            len_u = len_v = 1.0

        aspect_uv = (len_u / len_v) if (len_u > 1e-6 and len_v > 1e-6) else 1.0
        aspect_uv = max(0.25, min(4.0, aspect_uv))
        scaled_n = base_n * max(1.0, float(density_scale))
        nu = max(2, min(20, int(round(scaled_n * math.sqrt(aspect_uv)))))
        nv = max(2, min(20, int(round(scaled_n / math.sqrt(aspect_uv)))))
        min_uv_margin = 0.06 * min(du / nu, dv / nv)

        for iu in range(1, nu):
            u_val = u_min + du * (iu / nu)
            for iv in range(1, nv):
                v_val = v_min + dv * (iv / nv)
                pt2 = (u_val, v_val)

                # Must lie strictly inside outer_2d and outside all holes_2d
                if not topology.point_in_polygon_2d(pt2, outer_2d):
                    continue
                if any(topology.point_in_polygon_2d(pt2, h) for h in holes_2d):
                    continue

                # Keep safe clearance from boundary edges to avoid slivers
                near_b = False
                no = len(outer_2d)
                for k in range(no):
                    if topology.point_to_segment_dist_2d(pt2, outer_2d[k], outer_2d[(k + 1) % no]) < min_uv_margin:
                        near_b = True
                        break
                if near_b:
                    continue
                for h in holes_2d:
                    nh = len(h)
                    for k in range(nh):
                        if topology.point_to_segment_dist_2d(pt2, h[k], h[(k + 1) % nh]) < min_uv_margin:
                            near_b = True
                            break
                    if near_b:
                        break
                if near_b:
                    continue

                # Find containing triangle in UV space and split 1 -> 3
                hit_ti = -1
                for ti, (a, b, c) in enumerate(tris):
                    pa, pb, pc = all_uvs[a], all_uvs[b], all_uvs[c]
                    if topology._point_in_tri_2d(pt2, pa, pb, pc, eps=1e-7):
                        # Avoid splitting right on a triangle edge (tiny area)
                        a1 = abs(topology.tri_signed_area_2d(pa, pb, pt2))
                        a2 = abs(topology.tri_signed_area_2d(pb, pc, pt2))
                        a3 = abs(topology.tri_signed_area_2d(pc, pa, pt2))
                        if min(a1, a2, a3) > 1e-8 * max(du * dv, 1e-6):
                            hit_ti = ti
                            break

                if hit_ti >= 0:
                    a, b, c = tris.pop(hit_ti)
                    p3 = surf.Value(u_val, v_val)
                    bm_v = _get_or_create_vert(bm, vert_map, p3, scale)
                    n_vec = _surface_normal(gprop, u_val, v_val)
                    if n_vec is not None:
                        vert_normals[(cad_idx, bm_v)] = n_vec
                    new_idx = len(all_verts)
                    all_verts.append(bm_v)
                    all_uvs.append(pt2)
                    tris.append((a, b, new_idx))
                    tris.append((b, c, new_idx))
                    tris.append((c, a, new_idx))

    # Multi-pass boundary-preserving Delaunay edge-flip on interior UV edges to
    # eliminate long boundary-to-boundary chords and skinny slivers before quad pairing!
    boundary_edges = set()
    no_b = len(outer_verts)
    for k in range(no_b):
        a, b = k, (k + 1) % no_b
        boundary_edges.add((a, b) if a < b else (b, a))
    offset_b = no_b
    for h in holes_2d:
        nh = len(h)
        for k in range(nh):
            a, b = offset_b + k, offset_b + ((k + 1) % nh)
            boundary_edges.add((a, b) if a < b else (b, a))
        offset_b += nh

    # Physical 3D metric scaling factors (mm per UV unit) so Delaunay flipping and
    # quad pairing operate in isotropic millimeter space rather than raw (rad, mm) UVs!
    su = (len_u / du) if (du > 1e-6 and len_u > 1e-6) else 1.0
    sv = (len_v / dv) if (dv > 1e-6 and len_v > 1e-6) else 1.0
    metric_uvs = [(u * su, v * sv) for (u, v) in all_uvs]

    domain_area = max(du * dv, 1e-6)
    for _flip_pass in range(12):
        edge_map = {}
        for ti, (a, b, c) in enumerate(tris):
            for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                k = (u, v) if u < v else (v, u)
                edge_map.setdefault(k, []).append((ti, opp))

        flipped = set()
        any_flipped = False
        for (u, v), adj in list(edge_map.items()):
            if len(adj) != 2 or (u, v) in boundary_edges:
                continue
            (t1, o1), (t2, o2) = adj
            if t1 in flipped or t2 in flipped or o1 == o2:
                continue
            pu, pv, po1, po2 = all_uvs[u], all_uvs[v], all_uvs[o1], all_uvs[o2]

            # Case A: Eliminate zero-area collinear UV slivers produced by ear-clipping
            # along straight UV boundary sides (e.g. NURBS/Cylinder UV rectangle edges).
            # Flipping (u, v) -> (o1, o2) splits the long boundary chord cleanly!
            a1 = abs(topology.tri_signed_area_2d(pu, pv, po1))
            a2 = abs(topology.tri_signed_area_2d(pu, pv, po2))
            sliver_tol = 1e-7 * domain_area
            do_flip = False
            if (a1 < sliver_tol and a2 >= sliver_tol) or (a2 < sliver_tol and a1 >= sliver_tol):
                na1 = abs(topology.tri_signed_area_2d(po1, po2, pu))
                na2 = abs(topology.tri_signed_area_2d(po1, po2, pv))
                if na1 > sliver_tol and na2 > sliver_tol:
                    do_flip = True
            elif topology.quad_is_strictly_convex_2d(pu, po1, pv, po2):
                # Case B: Isotropic 3D-metric Delaunay shorter-diagonal flip
                mu, mv, mo1, mo2 = metric_uvs[u], metric_uvs[v], metric_uvs[o1], metric_uvs[o2]
                d_old = (mu[0] - mv[0]) ** 2 + (mu[1] - mv[1]) ** 2
                d_new = (mo1[0] - mo2[0]) ** 2 + (mo1[1] - mo2[1]) ** 2
                if d_new < 0.92 * d_old:
                    do_flip = True

            if do_flip:
                tris[t1] = (o1, o2, u)
                tris[t2] = (o2, o1, v)
                flipped.add(t1)
                flipped.add(t2)
                any_flipped = True
        if not any_flipped:
            break

    # Pair adjacent triangles into quality-scored quads in isotropic metric UV space
    paired_faces = topology.pair_triangles_to_quads_2d(metric_uvs, tris)

    try:
        sas = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
    except Exception:
        sas = None

    created = 0
    for f_idx in paired_faces:
        f_verts = tuple(all_verts[i] for i in f_idx)
        mid_u = sum(all_uvs[i][0] for i in f_idx) / len(f_idx)
        mid_v = sum(all_uvs[i][1] for i in f_idx) / len(f_idx)
        tn = _surface_normal(gprop, mid_u, mid_v)
        if tn is None:
            tn = _compute_conditioned_target_normal(
                f_verts, vert_normals, cad_idx, gprop=gprop, scale=scale, sas=sas
            )
        f_bm = _make_bm_face(
            bm,
            f_verts,
            cat_slot,
            cad_idx,
            cad_idx_layer,
            tn,
        )
        if f_bm is not None:
            created += 1

    return created > 0


def _mesh_trimmed_curved_face(
    bm, face, gprop, outer_runs, inner_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, scale=0.001
):
    """
    Watertight fallback for trimmed curved faces (e.g. curved walls with holes
    or irregular >4-sided NURBS patches): tessellates in unwrapped UV space using
    the exact shared boundary vertices, then joins compatible triangles into quads.
    """
    outer_verts, outer_uvs = _runs_to_loop_with_uvs(outer_runs, face)
    if len(outer_verts) < 3:
        return

    all_verts = list(outer_verts)
    all_uvs = list(outer_uvs)
    poly_loops_2d = [[Vector((u, v)) for (u, v) in outer_uvs]]

    surf = BRepAdaptor_Surface(face, True)
    pu = surf.UPeriod() if surf.IsUPeriodic() else 0.0
    pv = surf.VPeriod() if surf.IsVPeriodic() else 0.0
    outer_u_mid = 0.5 * (min(p[0] for p in outer_uvs) + max(p[0] for p in outer_uvs))
    outer_v_mid = 0.5 * (min(p[1] for p in outer_uvs) + max(p[1] for p in outer_uvs))

    for hole_runs in inner_runs:
        h_verts, h_uvs = _runs_to_loop_with_uvs(hole_runs, face)
        if len(h_verts) >= 3:
            if pu > 0.0 or pv > 0.0:
                hc_u = sum(p[0] for p in h_uvs) / len(h_uvs)
                hc_v = sum(p[1] for p in h_uvs) / len(h_uvs)
                du_h = round((outer_u_mid - hc_u) / pu) * pu if pu > 0.0 else 0.0
                dv_h = round((outer_v_mid - hc_v) / pv) * pv if pv > 0.0 else 0.0
                if abs(du_h) > 1e-9 or abs(dv_h) > 1e-9:
                    h_uvs = [(u + du_h, v + dv_h) for (u, v) in h_uvs]
            all_verts.extend(h_verts)
            all_uvs.extend(h_uvs)
            poly_loops_2d.append([Vector((u, v)) for (u, v) in h_uvs])

    for v, uv in zip(all_verts, all_uvs):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n

    try:
        sas = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
    except Exception:
        sas = None

    tris = tessellate_polygon(poly_loops_2d)
    created_faces = []
    for i0, i1, i2 in tris:
        tri_verts = (all_verts[i0], all_verts[i1], all_verts[i2])
        tn = _compute_conditioned_target_normal(
            tri_verts, vert_normals, cad_idx, gprop=gprop, scale=scale, sas=sas
        )
        if tn is None:
            mid_u = (all_uvs[i0][0] + all_uvs[i1][0] + all_uvs[i2][0]) / 3.0
            mid_v = (all_uvs[i0][1] + all_uvs[i1][1] + all_uvs[i2][1]) / 3.0
            tn = _surface_normal(gprop, mid_u, mid_v)
        f = _make_bm_face(
            bm,
            tri_verts,
            cat_slot,
            cad_idx,
            cad_idx_layer,
            tn,
        )
        if f is not None:
            created_faces.append(f)

    if created_faces:
        bmesh.ops.join_triangles(
            bm,
            faces=created_faces,
            angle_face_threshold=1.2,
            angle_shape_threshold=1.2,
        )


# ---------------------------------------------------------------------------
# Materials Helper
# ---------------------------------------------------------------------------

def get_or_create_materials(use_debug_colors=False):
    """Returns 3 materials (slots 0=FLAT, 1=FILLET, 2=CURVED)."""
    if use_debug_colors:
        specs = [
            ("CAD_FLAT_Blue", (0.15, 0.45, 0.9, 1.0)),
            ("CAD_FILLET_Red", (0.9, 0.2, 0.2, 1.0)),
            ("CAD_CURVED_Green", (0.2, 0.8, 0.3, 1.0)),
        ]
    else:
        specs = [
            ("CAD_Default_Flat", (0.72, 0.74, 0.78, 1.0)),
            ("CAD_Default_Fillet", (0.72, 0.74, 0.78, 1.0)),
            ("CAD_Default_Curved", (0.72, 0.74, 0.78, 1.0)),
        ]

    mats = []
    for name, color in specs:
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name=name)
            mat.diffuse_color = color
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = color
        mats.append(mat)
    return mats


def build_cad_preview_mesh(shape, mesh_data, params):
    """
    Builds a non-destructive raw CAD preview mesh using OpenCASCADE's built-in
    tessellation so the user can inspect the untouched STEP part and CAD face
    classification before clicking Confirm & Retopologize.
    """
    fillet_r = float(params["fillet_max_radius"])
    cc = _SHAPE_CACHE.get("classified_cache")
    if cc is not None and cc[0] is shape and abs(cc[1] - fillet_r) < 1e-4:
        classified, edge_face_buckets = cc[2], cc[3]
    else:
        classified, edge_face_buckets = classify_shape_with_map(
            shape, fillet_max_radius=fillet_r
        )
        _SHAPE_CACHE["classified_cache"] = (shape, fillet_r, classified, edge_face_buckets)

    BRepMesh_IncrementalMesh(shape, 0.1, False, 0.5, True)

    bm = bmesh.new()
    cat_to_slot = {"FLAT": 0, "FILLET": 1, "CURVED": 2}
    cad_counts = {"FLAT": 0, "FILLET": 0, "CURVED": 0}
    scale = params["scale_factor"]

    for face, category in classified:
        cad_counts[category] += 1
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue

        trsf = loc.Transformation()
        verts = []
        for i in range(1, tri.NbNodes() + 1):
            p = tri.Node(i).Transformed(trsf)
            verts.append(bm.verts.new((p.X() * scale, p.Y() * scale, p.Z() * scale)))

        is_rev = (face.Orientation() == TopAbs_REVERSED)
        slot = cat_to_slot[category]

        for i in range(1, tri.NbTriangles() + 1):
            n1, n2, n3 = tri.Triangle(i).Get()
            try:
                f_verts = (
                    (verts[n1 - 1], verts[n3 - 1], verts[n2 - 1])
                    if is_rev
                    else (verts[n1 - 1], verts[n2 - 1], verts[n3 - 1])
                )
                bm_face = bm.faces.new(f_verts)
                bm_face.material_index = slot
            except ValueError:
                pass

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    n_verts = len(bm.verts)
    n_quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    n_tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    n_ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    n_non_manifold = sum(1 for e in bm.edges if len(e.link_faces) != 2)

    mesh_data.clear_geometry()
    bm.to_mesh(mesh_data)
    bm.free()

    mesh_data.materials.clear()
    for mat in get_or_create_materials(use_debug_colors=params.get("show_debug_colors", False)):
        mesh_data.materials.append(mat)

    mesh_data.update()

    stats = {
        "cad_flat": cad_counts["FLAT"],
        "cad_fillet": cad_counts["FILLET"],
        "cad_curved": cad_counts["CURVED"],
        "verts": n_verts,
        "quads": n_quads,
        "tris": n_tris,
        "ngons": n_ngons,
        "non_manifold": n_non_manifold,
        "model_status": "PREVIEW",
        "actual_open_edges": 0,
        "expected_open_edges": 0,
        "unexpected_open_edges": 0,
        "inconsistent_winding_edges": 0,
        "connected_components": 0,
        "val_ok": 0,
        "val_recovered": 0,
        "val_degraded": 0,
        "val_failed": 0,
        "path_counts": {},
        "face_reports": [],
    }
    _SHAPE_CACHE["last_stats"] = stats
    return stats


# ---------------------------------------------------------------------------
# Main Public Entry Point
# ---------------------------------------------------------------------------

def build_retopo_mesh(shape, mesh_data, params):
    """
    Runs the full Math-to-Quad retopology pipeline on an OCCT `shape` and
    writes the result into Blender `mesh_data` (bpy.types.Mesh).

    Returns a stats dict with CAD face counts and resulting topology metrics.
    """
    fillet_r = float(params["fillet_max_radius"])
    cc = _SHAPE_CACHE.get("classified_cache")
    if cc is not None and cc[0] is shape and abs(cc[1] - fillet_r) < 1e-4:
        classified, edge_face_buckets = cc[2], cc[3]
    else:
        classified, edge_face_buckets = classify_shape_with_map(
            shape, fillet_max_radius=fillet_r
        )
        _SHAPE_CACHE["classified_cache"] = (shape, fillet_r, classified, edge_face_buckets)

    bm = bmesh.new()
    cad_idx_layer = bm.faces.layers.int.new("cad_face_idx")
    vert_map = {}
    vert_normals = {}

    # Stage 1: Sample all shared edges once via GlobalEdgeRegistry (watertight guarantee)
    registry = _sample_all_edges(bm, vert_map, classified, edge_face_buckets, params)
    sampled_buckets = registry.sampled_buckets

    cat_to_slot = {"FLAT": 0, "FILLET": 1, "CURVED": 2}
    cad_counts = {"FLAT": 0, "FILLET": 0, "CURVED": 0}
    path_counts = {
        "flat": 0,
        "seamed_periodic": 0,
        "bipolar_periodic": 0,
        "two_loop_periodic": 0,
        "quad_grid": 0,
        "dome_quad_grid": 0,
        "corner_3way": 0,
        "adaptive_uv_projected": 0,
        "trimmed_fallback": 0,
    }
    val_summary = {"OK": 0, "RECOVERED": 0, "DEGRADED": 0, "FAILED": 0}
    scale = params["scale_factor"]
    dev_tol_mm = float(params.get("surface_dev_tolerance", 0.5))
    face_reports = []

    # Estimate model bounding diagonal in mm for scale-aware validation
    bm.verts.ensure_lookup_table()
    if len(bm.verts) > 0:
        inv_s = (1.0 / scale) if scale > 1e-9 else 1000.0
        xs = [v.co.x * inv_s for v in bm.verts]
        ys = [v.co.y * inv_s for v in bm.verts]
        zs = [v.co.z * inv_s for v in bm.verts]
        model_diag_mm = math.sqrt(
            (max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2
        )
    else:
        model_diag_mm = 100.0

    # Stage 2 & 3: Geometry-Agnostic Analysis -> Strategy Selection -> Independent Validation & Recovery
    for cad_idx, (face, category) in enumerate(classified):
        cad_counts[category] += 1
        cat_slot = cat_to_slot[category]
        gprop = BRepGProp_Face(face)
        surf = BRepAdaptor_Surface(face, True)

        outer_runs, inner_runs = _extract_face_wires(face, sampled_buckets)
        desc = analysis.analyze_ocp_face(
            cad_idx, face, category, outer_runs, inner_runs, model_diag_mm=model_diag_mm
        )
        ranked = analysis.rank_meshing_strategies(desc, params)

        used_path = "skipped"
        used_rationale = ""
        recovery_log = []
        topo_diag = {}
        val_res = validation.FaceValidationResult(status="FAILED", failure_reason="empty_wire")

        if outer_runs:
            if category == "FLAT":
                before_faces = set(bm.faces)
                topo_diag = _mesh_flat_face(
                    bm, vert_map, face, gprop, outer_runs, inner_runs, cat_slot, cad_idx,
                    cad_idx_layer, vert_normals, params,
                ) or {}
                new_faces = [f for f in bm.faces if f.is_valid and f not in before_faces]
                used_path = "flat"
                used_rationale = ranked[0][1] if ranked else "planar_surface"
                path_counts["flat"] += 1
                val_res = validation.validate_bmesh_cad_face(
                    new_faces, face, desc, scale, dev_tol_mm, is_recovered=False
                )
            else:
                # Deterministic strategy execution + validation + rollback/recovery loop.
                # Always tracks the best-deviation candidate so a worse fallback never
                # replaces a geometrically superior earlier attempt!
                def _run_curved_strategy(sname, density_scale=1.0, pillow_rings=0):
                    if sname == "seamed_periodic":
                        return _mesh_seamed_periodic_band(
                            bm, vert_map, face, surf, gprop, outer_runs, cat_slot,
                            cad_idx, cad_idx_layer, vert_normals, scale,
                        )
                    if sname == "bipolar_periodic":
                        return _mesh_bipolar_periodic(
                            bm, vert_map, face, surf, gprop, outer_runs, cat_slot,
                            cad_idx, cad_idx_layer, vert_normals, scale, params,
                        )
                    if sname == "quad_grid":
                        return _mesh_quad_grid(
                            bm, vert_map, face, surf, gprop, outer_runs, cat_slot,
                            cad_idx, cad_idx_layer, vert_normals, scale,
                        )
                    if sname == "dome_quad_grid":
                        return _mesh_dome_quad_grid(
                            bm, vert_map, face, surf, gprop, outer_runs, cat_slot,
                            cad_idx, cad_idx_layer, vert_normals, scale,
                            pillow_rings=pillow_rings,
                        )
                    if sname == "corner_3way":
                        return _mesh_3way_corner(
                            bm, vert_map, face, surf, gprop, outer_runs, cat_slot,
                            cad_idx, cad_idx_layer, vert_normals, scale,
                        )
                    if sname == "two_loop_periodic":
                        return _mesh_periodic_ring(
                            bm, vert_map, face, surf, gprop, outer_runs, inner_runs,
                            cat_slot, cad_idx, cad_idx_layer, vert_normals, category, params,
                        )
                    if sname == "adaptive_uv_projected":
                        return _mesh_adaptive_uv_projected(
                            bm, vert_map, face, surf, gprop, outer_runs, inner_runs,
                            cat_slot, cad_idx, cad_idx_layer, vert_normals, scale, params,
                            density_scale=density_scale,
                        )
                    if sname == "trimmed_fallback":
                        _mesh_trimmed_curved_face(
                            bm, face, gprop, outer_runs, inner_runs, cat_slot,
                            cad_idx, cad_idx_layer, vert_normals, scale=scale,
                        )
                        return True
                    return False

                def _rollback_attempt(new_faces_list):
                    """Deletes faces, ghost wire edges, AND orphaned non-boundary
                    vertices from a rejected attempt without scanning/copying edges
                    or vertices on the happy path."""
                    if new_faces_list:
                        bmesh.ops.delete(bm, geom=new_faces_list, context='FACES_ONLY')
                    ghost_edges = [e for e in bm.edges if e.is_valid and len(e.link_faces) == 0]
                    for ge in ghost_edges:
                        if ge.is_valid:
                            bm.edges.remove(ge)
                    orphans = [
                        v for v in bm.verts
                        if v.is_valid
                        and v not in registry.boundary_verts
                        and len(v.link_faces) == 0
                    ]
                    if orphans:
                        orphan_set = set(orphans)
                        for k in [k for k, v in vert_map.items() if v in orphan_set]:
                            del vert_map[k]
                        for k in [k for k in list(vert_normals.keys()) if k[1] in orphan_set]:
                            del vert_normals[k]
                        bmesh.ops.delete(bm, geom=orphans, context='VERTS')

                STRUCTURED_QUAD_STRATS = (
                    "seamed_periodic",
                    "bipolar_periodic",
                    "two_loop_periodic",
                    "quad_grid",
                    "dome_quad_grid",
                )
                best_candidate = None  # (score_tuple, strat_name, rationale, val, d_scale, p_rings)
                accepted = False

                for attempt_idx, (strat_name, rationale) in enumerate(ranked):
                    # Error-driven adaptive refinement:
                    # - `dome_quad_grid`: add concentric O-grid pillow rings (0 -> 2 -> 4)
                    #   ONLY when coarse dome exceeds `dev_tol_mm` (keeps 100% pure quads!)
                    # - `adaptive_uv_projected`: refine structured quad-core density (1.0 -> 1.75 -> 2.5)
                    if strat_name == "dome_quad_grid":
                        refinement_passes = ((1.0, 0), (1.0, 2), (1.0, 4))
                    elif strat_name == "adaptive_uv_projected":
                        refinement_passes = ((1.0, 0), (1.75, 0), (2.5, 0))
                    else:
                        refinement_passes = ((1.0, 0),)

                    for pass_idx, (d_scale, p_rings) in enumerate(refinement_passes):
                        before_faces = set(bm.faces)
                        handled = _run_curved_strategy(
                            strat_name, density_scale=d_scale, pillow_rings=p_rings
                        )
                        new_faces = [f for f in bm.faces if f.is_valid and f not in before_faces]

                        if not handled or not new_faces:
                            _rollback_attempt(new_faces)
                            if pass_idx == 0:
                                recovery_log.append(f"{strat_name}:not_applicable")
                            break

                        val = validation.validate_bmesh_cad_face(
                            new_faces, face, desc, scale, dev_tol_mm,
                            is_recovered=(attempt_idx > 0 or pass_idx > 0),
                        )

                        # Never replace a geometrically accurate, inversion/intersection-free
                        # structured pure-quad grid with an unstructured tri/quad soup solely
                        # due to the CAD face's natural length-to-width aspect ratio.
                        topo_clean = (
                            val.intersecting_edges == 0
                            and val.t_junctions == 0
                            and val.duplicate_faces == 0
                            and val.inverted_quads == 0
                            and val.degenerate_faces == 0
                        )
                        structured_geom_ok = (
                            strat_name in STRUCTURED_QUAD_STRATS
                            and val.geom_ok
                            and topo_clean
                        )
                        # On large-radius structured cylinders/tori (e.g. R >= 100mm),
                        # boundary-edge chordal sag is fixed by `curve_resolution` and
                        # cannot be reduced by interior fallbacks; avoid wasted rollbacks.
                        structured_chord_bound = (
                            strat_name in ("seamed_periodic", "bipolar_periodic", "two_loop_periodic", "quad_grid")
                            and topo_clean
                            and val.max_normal_dev_deg <= 15.0
                            and desc.radius_mm > 0.0
                            and val.max_surface_dev_mm <= 0.012 * desc.radius_mm
                        )
                        # On large-radius pillowed domes (e.g. R=100mm sphere with 4 O-grid rings),
                        # accept clean 100%-pure-quad dome once within 1.5% of sphere radius
                        dome_chord_bound = (
                            strat_name == "dome_quad_grid"
                            and p_rings >= 4
                            and topo_clean
                            and val.max_normal_dev_deg <= 15.0
                            and desc.radius_mm > 0.0
                            and val.max_surface_dev_mm <= 0.015 * desc.radius_mm
                        )

                        if val.is_acceptable or structured_geom_ok or structured_chord_bound or dome_chord_bound:
                            used_path = strat_name
                            if pass_idx == 0:
                                used_rationale = rationale
                            elif p_rings > 0:
                                used_rationale = f"{rationale}_pillow{p_rings}"
                            else:
                                used_rationale = f"{rationale}_refined_x{d_scale}"
                            val_res = val
                            path_counts[strat_name] = path_counts.get(strat_name, 0) + 1
                            accepted = True
                            break

                        # Lower tuple is better: NEVER let an intersecting/inverted/T-junction
                        # candidate beat a clean, valid topology candidate!
                        cand_rank = (
                            val.intersecting_edges + val.t_junctions + val.duplicate_faces,
                            val.degenerate_faces + val.inverted_quads,
                            val.max_surface_dev_mm,
                            val.max_normal_dev_deg,
                        )
                        if best_candidate is None or cand_rank < best_candidate[0]:
                            if pass_idx == 0:
                                best_rat = rationale
                            elif p_rings > 0:
                                best_rat = f"{rationale}_pillow{p_rings}"
                            else:
                                best_rat = f"{rationale}_refined_x{d_scale}"
                            best_candidate = (cand_rank, strat_name, best_rat, val, d_scale, p_rings)

                        if pass_idx == 0:
                            tag = strat_name
                        elif p_rings > 0:
                            tag = f"{strat_name}[p{p_rings}]"
                        else:
                            tag = f"{strat_name}[x{d_scale}]"
                        recovery_log.append(f"{tag}:{val.status}({val.failure_reason})")
                        _rollback_attempt(new_faces)

                        # Only refine further if geometric error (not pure aspect/topo) caused failure
                        if val.geom_ok:
                            break

                    if accepted:
                        break

                if not accepted and best_candidate is not None:
                    _, best_strat, best_rat, best_val, best_d_scale, best_p_rings = best_candidate
                    _run_curved_strategy(best_strat, density_scale=best_d_scale, pillow_rings=best_p_rings)
                    used_path = best_strat
                    used_rationale = best_rat
                    val_res = best_val
                    path_counts[best_strat] = path_counts.get(best_strat, 0) + 1

        val_summary[val_res.status] = val_summary.get(val_res.status, 0) + 1
        if val_res.status in ("DEGRADED", "FAILED"):
            print(
                f"[CADReToPoly] Validation {val_res.status} face #{cad_idx} ({desc.surface_type}, "
                f"path={used_path}): {val_res.failure_reason}"
            )

        face_reports.append({
            "cad_face_idx": cad_idx,
            "category": category,
            "surface_type": desc.surface_type,
            "radius_mm": desc.radius_mm if desc.radius_mm > 0.0 else "",
            "major_radius_mm": desc.major_radius_mm if desc.major_radius_mm > 0.0 else "",
            "outer_edge_count": desc.outer_edge_count,
            "outer_edge_verts": "|".join(str(x) for x in desc.outer_edge_verts),
            "inner_wire_count": desc.inner_wire_count,
            "mesher_path": used_path,
            "selection_rationale": used_rationale,
            "recovery_attempts": ";".join(recovery_log),
            "topo_strategy": topo_diag.get("topo_strategy", ""),
            "max_surface_dev_mm": val_res.max_surface_dev_mm,
            "avg_surface_dev_mm": val_res.avg_surface_dev_mm,
            "max_normal_dev_deg": val_res.max_normal_dev_deg,
            "worst_aspect": val_res.worst_aspect,
            "min_angle_deg": val_res.min_angle_deg,
            "min_scaled_jacobian": val_res.min_scaled_jacobian,
            "validation_status": val_res.status,
            "failure_reason": val_res.failure_reason,
            "out_quads": 0,
            "out_tris": 0,
            "out_ngons": 0,
        })

    print(f"[CADReToPoly] Mesher paths: {path_counts} | Validation: {val_summary}")

    # Prune any unused loose wire edges and loose vertices (e.g. internal periodic seam
    # vertices intentionally bypassed by `dome_quad_grid` to avoid UV pole singularities)
    loose_edges = [e for e in bm.edges if e.is_valid and len(e.link_faces) == 0]
    if loose_edges:
        for le in loose_edges:
            if le.is_valid:
                bm.edges.remove(le)
    loose_verts = [v for v in bm.verts if v.is_valid and len(v.link_faces) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')

    # Stage 3b: Independent Model-Level Topology Integrity Validation
    model_val = validation.validate_model_integrity(
        bm,
        expected_open_mesh_edges=registry.expected_open_mesh_edges,
        scale=scale,
    )
    print(
        f"[CADReToPoly] Model Integrity: {model_val.model_status} | "
        f"open={model_val.actual_open_edges}/{model_val.expected_open_edges} "
        f"(unexpected={model_val.unexpected_open_edges}) | "
        f"non_man={model_val.non_manifold_edges} | "
        f"winding_flips={model_val.inconsistent_winding_edges} | "
        f"components={model_val.connected_components}"
    )

    # Compute topology stats (global + per-CAD-face) before freeing bmesh
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    for f in bm.faces:
        c_idx = f[cad_idx_layer]
        if 0 <= c_idx < len(face_reports):
            nv = len(f.verts)
            if nv == 4:
                face_reports[c_idx]["out_quads"] += 1
            elif nv == 3:
                face_reports[c_idx]["out_tris"] += 1
            elif nv > 4:
                face_reports[c_idx]["out_ngons"] += 1

    n_verts = len(bm.verts)
    n_quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    n_tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    n_ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    n_non_manifold = model_val.unexpected_open_edges + model_val.non_manifold_edges

    # Stage 4: Collect per-loop analytic CAD normals in exact bmesh loop order
    transfer_normals = bool(params.get("transfer_normals", True))
    loop_normals = []
    if transfer_normals:
        for f in bm.faces:
            f.normal_update()
            c_idx = f[cad_idx_layer]
            f_n = f.normal
            for loop in f.loops:
                n = vert_normals.get((c_idx, loop.vert), f_n)
                loop_normals.append((n.x, n.y, n.z))

    # Write bmesh into Blender Mesh
    mesh_data.clear_geometry()
    bm.to_mesh(mesh_data)
    bm.free()

    # Assign materials (slots 0=FLAT, 1=FILLET, 2=CURVED)
    mesh_data.materials.clear()
    for mat in get_or_create_materials(use_debug_colors=params.get("show_debug_colors", False)):
        mesh_data.materials.append(mat)

    # Apply analytic CAD custom split normals (Blender 4.2+ / 5.3 compatible)
    if transfer_normals and len(loop_normals) == len(mesh_data.loops) and len(mesh_data.polygons) > 0:
        mesh_data.polygons.foreach_set("use_smooth", [True] * len(mesh_data.polygons))
        mesh_data.normals_split_custom_set(loop_normals)
    elif len(mesh_data.polygons) > 0:
        mesh_data.polygons.foreach_set("use_smooth", [False] * len(mesh_data.polygons))

    mesh_data.update()

    stats = {
        "cad_flat": cad_counts["FLAT"],
        "cad_fillet": cad_counts["FILLET"],
        "cad_curved": cad_counts["CURVED"],
        "verts": n_verts,
        "quads": n_quads,
        "tris": n_tris,
        "ngons": n_ngons,
        "non_manifold": n_non_manifold,
        "model_status": model_val.model_status,
        "actual_open_edges": model_val.actual_open_edges,
        "expected_open_edges": model_val.expected_open_edges,
        "unexpected_open_edges": model_val.unexpected_open_edges,
        "inconsistent_winding_edges": model_val.inconsistent_winding_edges,
        "connected_components": model_val.connected_components,
        "val_ok": val_summary["OK"],
        "val_recovered": val_summary["RECOVERED"],
        "val_degraded": val_summary["DEGRADED"],
        "val_failed": val_summary["FAILED"],
        "path_counts": path_counts,
        "face_reports": face_reports,
    }
    _SHAPE_CACHE["last_stats"] = stats
    return stats
