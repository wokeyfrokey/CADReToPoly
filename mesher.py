import math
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
}


def set_cached_shape(shape, filepath, preview_object_name="", retopo_object_name=""):
    _SHAPE_CACHE["shape"] = shape
    _SHAPE_CACHE["filepath"] = filepath
    _SHAPE_CACHE["preview_object_name"] = preview_object_name
    _SHAPE_CACHE["retopo_object_name"] = retopo_object_name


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
    """
    if curve.GetType() != GeomAbs_Circle:
        return False, 0.0

    edge_r = curve.Circle().Radius()
    for face, cat in adj_faces_with_cat:
        if cat != "FILLET":
            continue
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()
        if stype == GeomAbs_Cylinder:
            if abs(edge_r - surf.Cylinder().Radius()) <= max(0.05 * edge_r, 0.05):
                return True, edge_r
        elif stype == GeomAbs_Torus:
            r_min = surf.Torus().MinorRadius()
            if abs(edge_r - r_min) <= max(0.05 * r_min, 0.05):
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

    # General splines / Bezier / offset curves: proportional to turning angle
    turn = _estimate_spline_turn_angle(curve, u0, u1)
    segs = round(curve_resolution * (turn / (2.0 * math.pi)))
    return max(2, min(segs, 128))


def _sample_all_edges(bm, vert_map, classified, edge_face_buckets, params):
    """
    Samples every unique B-Rep edge once in forward parameter order and returns
    a lookup structure: bucket_key -> list of (edge, [BMVert, ...]).
    """
    scale = params["scale_factor"]

    # Map each face (via list search per bucket) to its category
    def _face_cat(face):
        for f, cat in classified:
            if f.IsSame(face):
                return cat
        return "CURVED"

    sampled_buckets = {}

    for key, entries in edge_face_buckets.items():
        sampled_list = []
        for edge, adj_faces in entries:
            if BRep_Tool.Degenerated_s(edge):
                continue
            try:
                curve = BRepAdaptor_Curve(edge)
                u0 = curve.FirstParameter()
                u1 = curve.LastParameter()
            except Exception:
                continue

            adj_with_cat = [(f, _face_cat(f)) for f in adj_faces]
            n_segs = _compute_edge_segments(edge, adj_with_cat, params)

            verts = []
            for i in range(n_segs + 1):
                u = u0 + (u1 - u0) * (i / n_segs)
                pnt = curve.Value(u)
                verts.append(_get_or_create_vert(bm, vert_map, pnt, scale))

            sampled_list.append((edge, verts))
        if sampled_list:
            sampled_buckets[key] = sampled_list

    return sampled_buckets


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

        # Also check first edge orientation against second edge if needed
        if len(edge_runs) >= 2:
            e0, v0 = edge_runs[0]
            e1, v1 = edge_runs[1]
            if v0[-1] != v1[0] and v0[0] == v1[0]:
                edge_runs[0] = (e0, list(reversed(v0)))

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


def _runs_to_loop_with_uvs(edge_runs, face):
    """Flattens a wire's edge runs into parallel lists of (BMVert, (u, v))."""
    verts_out = []
    uvs_out = []
    for edge, verts in edge_runs:
        uvs = _sample_edge_uvs(edge, face, len(verts))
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


def _dissolve_coplanar_interior_edges(bm, faces):
    """
    Merges adjacent triangles belonging to the same flat face into minimal
    clean N-gons (e.g. a plate with 1 bolt hole becomes just 2 clean N-gons).
    """
    face_set = set(faces)
    if len(face_set) <= 1:
        return

    # Collect interior edges shared by two faces in this flat patch
    interior_edges = []
    seen = set()
    for f in list(face_set):
        if not f.is_valid:
            continue
        for e in f.edges:
            if e in seen:
                continue
            seen.add(e)
            if len(e.link_faces) == 2 and e.link_faces[0] in face_set and e.link_faces[1] in face_set:
                interior_edges.append(e)

    # Greedily dissolve interior edges as long as the merged face remains valid
    # (merging two faces that share >1 edge or create a hole-loop would fail or
    # create duplicate verts, so we check before dissolving).
    for e in interior_edges:
        if not e.is_valid or len(e.link_faces) != 2:
            continue
        f1, f2 = e.link_faces[0], e.link_faces[1]
        if f1 == f2 or f1 not in face_set or f2 not in face_set:
            continue
        # Only dissolve if f1 and f2 share EXACTLY this single edge
        # (if they share 2+ edges, dissolving would create a self-touching hole loop)
        shared_edges = [ed for ed in f1.edges if ed in f2.edges]
        if len(shared_edges) != 1:
            continue
        # Also verify f1 and f2 share only the 2 vertices of this edge
        shared_verts = set(f1.verts).intersection(f2.verts)
        if len(shared_verts) != 2:
            continue
        try:
            bmesh.ops.dissolve_edges(bm, edges=[e], use_verts=False, use_face_split=False)
            # Re-sync face_set with valid faces
            face_set = {f for f in face_set if f.is_valid}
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

    # Check whether u0 or u1 is closer in 3D to verts[0]
    surf = BRepAdaptor_Surface(face, True)
    p2_0 = c2d.Value(u0)
    p2_1 = c2d.Value(u1)
    p3_0 = surf.Value(p2_0.X(), p2_0.Y())
    p3_1 = surf.Value(p2_1.X(), p2_1.Y())

    v0_co = verts[0].co
    v_last_co = verts[-1].co
    # Compare relative alignment (scale-invariant using direction if endpoints differ)
    if v0_co != v_last_co:
        # Infer scale from ratio or just compare dot product of directions
        d_vert = v_last_co - v0_co
        d_surf = Vector((p3_1.X() - p3_0.X(), p3_1.Y() - p3_0.Y(), p3_1.Z() - p3_0.Z()))
        if d_vert.dot(d_surf) < 0.0:
            u0, u1 = u1, u0
    elif edge.Orientation() == TopAbs_REVERSED:
        u0, u1 = u1, u0

    uvs = []
    denom = max(1, count - 1)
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
                v_chain.extend(vs[1:])
                uv_chain.extend(uvs[1:])
            idx = (idx + 1) % n
            if idx == end_idx:
                break
        sides.append((v_chain, uv_chain))
    return sides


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


# ---------------------------------------------------------------------------
# Stage 3: Flat & Trimmed Face Handler
# ---------------------------------------------------------------------------

def _mesh_flat_face(
    bm, face, gprop, outer_runs, inner_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals, flat_face_mode
):
    """Meshes a planar face as clean N-gons (with minimal hole bridges) or planar quads/tris."""
    outer_verts, outer_uvs = _runs_to_loop_with_uvs(outer_runs, face)
    if len(outer_verts) < 3:
        return

    # Constant plane normal from midpoint of first outer UV
    plane_n = _surface_normal(gprop, outer_uvs[0][0], outer_uvs[0][1])

    if not inner_runs:
        for v in outer_verts:
            if plane_n is not None:
                vert_normals[(cad_idx, v)] = plane_n

        f = _make_bm_face(bm, outer_verts, cat_slot, cad_idx, cad_idx_layer, plane_n)
        if f is not None and flat_face_mode in ("PLANAR_TRI", "PLANAR_QUAD"):
            res = bmesh.ops.triangulate(bm, faces=[f])
            if flat_face_mode == "PLANAR_QUAD" and res.get("faces"):
                bmesh.ops.join_triangles(
                    bm,
                    faces=res["faces"],
                    angle_face_threshold=0.05,
                    angle_shape_threshold=0.7,
                )
        return

    # Planar face WITH inner holes: tessellate in 2D UV space, then optionally
    # dissolve interior edges into minimal clean N-gons or join into quads.
    all_verts = list(outer_verts)
    poly_loops_2d = [[Vector((u, v)) for (u, v) in outer_uvs]]

    for hole_runs in inner_runs:
        h_verts, h_uvs = _runs_to_loop_with_uvs(hole_runs, face)
        if len(h_verts) >= 3:
            all_verts.extend(h_verts)
            poly_loops_2d.append([Vector((u, v)) for (u, v) in h_uvs])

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
        _dissolve_coplanar_interior_edges(bm, created_faces)
    elif flat_face_mode == "PLANAR_QUAD" and created_faces:
        bmesh.ops.join_triangles(
            bm,
            faces=created_faces,
            angle_face_threshold=0.05,
            angle_shape_threshold=0.7,
        )


def _mesh_trimmed_curved_face(
    bm, face, gprop, outer_runs, inner_runs, cat_slot, cad_idx,
    cad_idx_layer, vert_normals
):
    """
    Watertight fallback for trimmed curved faces (e.g. curved walls with holes
    or irregular >4-sided NURBS patches): tessellates in UV space using the
    exact shared boundary vertices, then joins compatible triangles into quads.
    """
    outer_verts, outer_uvs = _runs_to_loop_with_uvs(outer_runs, face)
    if len(outer_verts) < 3:
        return

    all_verts = list(outer_verts)
    all_uvs = list(outer_uvs)
    poly_loops_2d = [[Vector((u, v)) for (u, v) in outer_uvs]]

    for hole_runs in inner_runs:
        h_verts, h_uvs = _runs_to_loop_with_uvs(hole_runs, face)
        if len(h_verts) >= 3:
            all_verts.extend(h_verts)
            all_uvs.extend(h_uvs)
            poly_loops_2d.append([Vector((u, v)) for (u, v) in h_uvs])

    for v, uv in zip(all_verts, all_uvs):
        n = _surface_normal(gprop, uv[0], uv[1])
        if n is not None:
            vert_normals[(cad_idx, v)] = n

    tris = tessellate_polygon(poly_loops_2d)
    created_faces = []
    for i0, i1, i2 in tris:
        mid_u = (all_uvs[i0][0] + all_uvs[i1][0] + all_uvs[i2][0]) / 3.0
        mid_v = (all_uvs[i0][1] + all_uvs[i1][1] + all_uvs[i2][1]) / 3.0
        tn = _surface_normal(gprop, mid_u, mid_v)
        f = _make_bm_face(
            bm,
            (all_verts[i0], all_verts[i1], all_verts[i2]),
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
    classified, _ = classify_shape_with_map(
        shape, fillet_max_radius=params["fillet_max_radius"]
    )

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

    return {
        "cad_flat": cad_counts["FLAT"],
        "cad_fillet": cad_counts["FILLET"],
        "cad_curved": cad_counts["CURVED"],
        "verts": n_verts,
        "quads": n_quads,
        "tris": n_tris,
        "ngons": n_ngons,
        "non_manifold": n_non_manifold,
    }


# ---------------------------------------------------------------------------
# Main Public Entry Point
# ---------------------------------------------------------------------------

def build_retopo_mesh(shape, mesh_data, params):
    """
    Runs the full Math-to-Quad retopology pipeline on an OCCT `shape` and
    writes the result into Blender `mesh_data` (bpy.types.Mesh).

    Returns a stats dict with CAD face counts and resulting topology metrics.
    """
    classified, edge_face_buckets = classify_shape_with_map(
        shape, fillet_max_radius=params["fillet_max_radius"]
    )

    bm = bmesh.new()
    cad_idx_layer = bm.faces.layers.int.new("cad_face_idx")
    vert_map = {}
    vert_normals = {}

    # Stage 1: Sample all shared edges first (watertight guarantee)
    sampled_buckets = _sample_all_edges(bm, vert_map, classified, edge_face_buckets, params)

    cat_to_slot = {"FLAT": 0, "FILLET": 1, "CURVED": 2}
    cad_counts = {"FLAT": 0, "FILLET": 0, "CURVED": 0}
    scale = params["scale_factor"]
    flat_face_mode = params["flat_face_mode"]

    # Stage 2 & 3: Build faces by classification
    for cad_idx, (face, category) in enumerate(classified):
        cad_counts[category] += 1
        cat_slot = cat_to_slot[category]
        gprop = BRepGProp_Face(face)
        outer_runs, inner_runs = _extract_face_wires(face, sampled_buckets)
        if not outer_runs:
            continue

        if category == "FLAT":
            _mesh_flat_face(
                bm, face, gprop, outer_runs, inner_runs, cat_slot, cad_idx,
                cad_idx_layer, vert_normals, flat_face_mode,
            )
        else:
            surf = BRepAdaptor_Surface(face, True)
            handled = False
            if not inner_runs:
                if len(outer_runs) >= 4:
                    handled = _mesh_quad_grid(
                        bm, vert_map, face, surf, gprop, outer_runs, cat_slot,
                        cad_idx, cad_idx_layer, vert_normals, scale,
                    )
                elif len(outer_runs) == 3:
                    handled = _mesh_3way_corner(
                        bm, vert_map, face, surf, gprop, outer_runs, cat_slot,
                        cad_idx, cad_idx_layer, vert_normals, scale,
                    )
            if not handled:
                _mesh_trimmed_curved_face(
                    bm, face, gprop, outer_runs, inner_runs, cat_slot,
                    cad_idx, cad_idx_layer, vert_normals,
                )

    # Compute topology stats before freeing bmesh
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    n_verts = len(bm.verts)
    n_quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    n_tris = sum(1 for f in bm.faces if len(f.verts) == 3)
    n_ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    n_non_manifold = sum(1 for e in bm.edges if len(e.link_faces) != 2)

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

    return {
        "cad_flat": cad_counts["FLAT"],
        "cad_fillet": cad_counts["FILLET"],
        "cad_curved": cad_counts["CURVED"],
        "verts": n_verts,
        "quads": n_quads,
        "tris": n_tris,
        "ngons": n_ngons,
        "non_manifold": n_non_manifold,
    }
