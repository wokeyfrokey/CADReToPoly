"""
Global CAD Edge Discretization & Ownership Registry.

Guarantees model-level boundary coherence across independently meshed CAD faces:
  1. Assigns one canonical ID and one canonical vertex discretization per unique
     topological `TopoDS_Edge` across the entire model.
  2. Tracks edge topology role:
       - Shared internal edge (2 adjacent faces)
       - Intentional open CAD boundary (1 adjacent face, non-seam)
       - Periodic seam edge (1 face using the edge twice, `BRep_Tool.IsClosed_s`)
       - Non-manifold CAD edge (> 2 adjacent faces)
       - Degenerated edge (pole / zero-length edge, skipped for 3D sampling)
  3. Computes `expected_open_mesh_edges` so model-level validation can distinguish
     an intentional open CAD shell from unintended cracks or gaps.
  4. Provides orientation-safe vertex lookup (`get_oriented_verts`) and owns all
     shared boundary `BMVert`s so per-face recovery rollbacks never break neighbors.
"""

from dataclasses import dataclass, field


@dataclass
class EdgeRecord:
    """Canonical model-level record for one unique topological CAD edge."""
    eid: int
    bucket_key: tuple
    edge: object                 # TopoDS_Edge
    adj_faces: list              # list of adjacent TopoDS_Face
    n_segs: int
    is_line: bool
    is_seam: bool = False
    is_cad_open_boundary: bool = False
    is_cad_non_manifold: bool = False
    verts: list = field(default_factory=list)  # list of BMVert in forward parameter order


class GlobalEdgeRegistry:
    """Model-level owner of all discretized CAD boundary edges and vertices."""

    def __init__(self):
        self.records = []            # list[EdgeRecord]
        self.key_to_ids = {}         # midpoint_key -> list[(TopoDS_Edge, eid)]
        self.sampled_buckets = {}    # midpoint_key -> list[(TopoDS_Edge, [BMVert])]
        self.boundary_verts = set()  # set of all canonical boundary BMVerts
        self.degenerated_count = 0
        self.seam_edge_count = 0
        self.cad_open_edge_count = 0
        self.cad_non_manifold_edge_count = 0
        self.expected_open_mesh_edges = 0

    def register_edge(self, key, edge, adj_faces, n_segs, is_line):
        """Registers a unique non-degenerated CAD edge and detects seam/open status."""
        from OCP.BRep import BRep_Tool

        is_seam = False
        if len(adj_faces) == 1:
            try:
                is_seam = bool(BRep_Tool.IsClosed_s(edge, adj_faces[0]))
            except Exception:
                is_seam = False

        is_open = (len(adj_faces) == 1 and not is_seam)
        is_non_man = (len(adj_faces) > 2)

        eid = len(self.records)
        rec = EdgeRecord(
            eid=eid,
            bucket_key=key,
            edge=edge,
            adj_faces=list(adj_faces),
            n_segs=int(n_segs),
            is_line=bool(is_line),
            is_seam=is_seam,
            is_cad_open_boundary=is_open,
            is_cad_non_manifold=is_non_man,
        )
        self.records.append(rec)
        self.key_to_ids.setdefault(key, []).append((edge, eid))

        if is_seam:
            self.seam_edge_count += 1
        elif is_open:
            self.cad_open_edge_count += 1
        elif is_non_man:
            self.cad_non_manifold_edge_count += 1

        return eid

    def find_edge_id(self, edge, midpoint_key_fn):
        """Returns canonical `eid` for `edge`, or -1 if not registered."""
        k = midpoint_key_fn(edge)
        if k is None or k not in self.key_to_ids:
            return -1
        for existing_edge, eid in self.key_to_ids[k]:
            if existing_edge.IsSame(edge):
                return eid
        return -1

    def finalize_sampling(self, bm, vert_map, scale, get_or_create_vert_fn):
        """
        Samples every registered edge once using its finalized `n_segs`
        (after global opposite-edge sync and outer-loop balancing) and populates
        `sampled_buckets`, `boundary_verts`, and `expected_open_mesh_edges`.
        """
        from OCP.BRepAdaptor import BRepAdaptor_Curve

        self.sampled_buckets = {}
        self.boundary_verts = set()
        self.expected_open_mesh_edges = 0

        for rec in self.records:
            try:
                curve = BRepAdaptor_Curve(rec.edge)
                u0 = curve.FirstParameter()
                u1 = curve.LastParameter()
            except Exception:
                continue

            n_segs = max(1, rec.n_segs)
            verts = []
            for i in range(n_segs + 1):
                u = u0 + (u1 - u0) * (i / n_segs)
                pnt = curve.Value(u)
                bv = get_or_create_vert_fn(bm, vert_map, pnt, scale)
                verts.append(bv)
                self.boundary_verts.add(bv)

            rec.verts = verts
            self.sampled_buckets.setdefault(rec.bucket_key, []).append((rec.edge, verts))

            if rec.is_cad_open_boundary:
                self.expected_open_mesh_edges += n_segs

    def get_oriented_verts(self, edge, midpoint_key_fn):
        """Returns the canonical sampled BMVert list oriented to match `edge.Orientation()`."""
        from OCP.TopAbs import TopAbs_REVERSED

        key = midpoint_key_fn(edge)
        if key is None or key not in self.sampled_buckets:
            return None
        for existing_edge, verts in self.sampled_buckets[key]:
            if existing_edge.IsSame(edge):
                if edge.Orientation() == TopAbs_REVERSED:
                    return list(reversed(verts))
                return list(verts)
        return None

    def summary_dict(self):
        return {
            "unique_cad_edges": len(self.records),
            "degenerated_cad_edges": self.degenerated_count,
            "seam_cad_edges": self.seam_edge_count,
            "intentional_open_cad_edges": self.cad_open_edge_count,
            "expected_open_mesh_edges": self.expected_open_mesh_edges,
            "non_manifold_cad_edges": self.cad_non_manifold_edge_count,
            "shared_boundary_verts": len(self.boundary_verts),
        }
