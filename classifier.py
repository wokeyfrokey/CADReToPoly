from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepGProp import BRepGProp_Face
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
    GeomAbs_BSplineSurface,
)
from OCP.gp import gp_Pnt, gp_Vec

# OCCT 8.0 turned TopoDS into a namespace (TopoDS.Face / TopoDS.Edge);
# fall back to OCCT 7.x static methods (Face_s / Edge_s) if needed.
_to_face = getattr(TopoDS, "Face", None) or TopoDS.Face_s
_to_edge = getattr(TopoDS, "Edge", None) or TopoDS.Edge_s


def _edge_midpoint_key(edge):
    """Returns a rounded 3D midpoint tuple to bucket shared edges quickly."""
    try:
        c = BRepAdaptor_Curve(edge)
        mid = 0.5 * (c.FirstParameter() + c.LastParameter())
        p = c.Value(mid)
        return (round(p.X(), 3), round(p.Y(), 3), round(p.Z(), 3))
    except Exception:
        return None


def _build_edge_face_map(shape):
    """Maps each B-Rep edge to its adjacent faces using pure Python (OCCT 7 & 8 safe)."""
    buckets = {}
    exp_f = TopExp_Explorer(shape, TopAbs_FACE)
    while exp_f.More():
        face = _to_face(exp_f.Current())
        exp_e = TopExp_Explorer(face, TopAbs_EDGE)
        while exp_e.More():
            edge = _to_edge(exp_e.Current())
            key = _edge_midpoint_key(edge)
            if key is not None:
                entry = buckets.setdefault(key, [])
                matched = False
                for existing_edge, faces in entry:
                    if existing_edge.IsSame(edge):
                        if not any(f.IsSame(face) for f in faces):
                            faces.append(face)
                        matched = True
                        break
                if not matched:
                    entry.append((edge, [face]))
            exp_e.Next()
        exp_f.Next()
    return buckets


def _get_adjacent_faces(edge, buckets):
    key = _edge_midpoint_key(edge)
    if key is None or key not in buckets:
        return []
    for existing_edge, faces in buckets[key]:
        if existing_edge.IsSame(edge):
            return faces
    return []


def _face_normal_at_edge_mid(edge, face):
    """Returns the unit outward normal of `face` at the midpoint of `edge`."""
    try:
        c2d = BRepAdaptor_Curve2d(edge, face)
        mid = 0.5 * (c2d.FirstParameter() + c2d.LastParameter())
        uv = c2d.Value(mid)
        p = gp_Pnt()
        v = gp_Vec()
        BRepGProp_Face(face).Normal(uv.X(), uv.Y(), p, v)
        if v.Magnitude() > 1e-9:
            v.Normalize()
            return v
    except Exception:
        pass
    return None


def _count_tangent_edges(face, edge_face_buckets, cos_tol=0.985):
    """Counts how many boundary edges of `face` meet an adjacent face smoothly (G1)."""
    tangent_count = 0
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        edge = _to_edge(exp.Current())
        adj_faces = _get_adjacent_faces(edge, edge_face_buckets)
        if len(adj_faces) == 2:
            n1 = _face_normal_at_edge_mid(edge, adj_faces[0])
            n2 = _face_normal_at_edge_mid(edge, adj_faces[1])
            if n1 and n2 and abs(n1.Dot(n2)) >= cos_tol:
                tangent_count += 1
        exp.Next()
    return tangent_count


def classify_shape_with_map(shape, fillet_max_radius=10.0):
    """
    Classifies every B-Rep face in `shape` as 'FLAT', 'FILLET', or 'CURVED',
    and also returns the edge-to-face adjacency buckets for downstream meshing.
    `fillet_max_radius` is in STEP file units (typically mm from Fusion 360).
    """
    edge_face_buckets = _build_edge_face_map(shape)

    results = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = _to_face(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()

        if stype == GeomAbs_Plane:
            category = "FLAT"
        else:
            tangent_edges = _count_tangent_edges(face, edge_face_buckets)
            is_fillet = False

            if stype == GeomAbs_Cylinder:
                radius = surf.Cylinder().Radius()
                if radius <= fillet_max_radius and tangent_edges >= 2:
                    is_fillet = True
            elif stype == GeomAbs_Torus:
                radius = surf.Torus().MinorRadius()
                if radius <= fillet_max_radius and tangent_edges >= 2:
                    is_fillet = True
            elif stype == GeomAbs_Sphere:
                radius = surf.Sphere().Radius()
                if radius <= fillet_max_radius and tangent_edges >= 2:
                    is_fillet = True
            elif stype == GeomAbs_BSplineSurface:
                if tangent_edges >= 2:
                    is_fillet = True

            category = "FILLET" if is_fillet else "CURVED"

        results.append((face, category))
        exp.Next()

    return results, edge_face_buckets


def classify_shape(shape, fillet_max_radius=10.0):
    """
    Classifies every B-Rep face in `shape` as 'FLAT', 'FILLET', or 'CURVED'.
    `fillet_max_radius` is in STEP file units (typically mm from Fusion 360).
    """
    results, _ = classify_shape_with_map(shape, fillet_max_radius=fillet_max_radius)
    return results