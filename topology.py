"""
Adaptive Geometry-Aware Topology Reconstruction Engine for Planar CAD Faces.

Architecture (OCCT-independent, pure 2D/3D math):
  1. Geometry Analysis (`analyze_planar_geometry`):
       Computes convexity/concavity, local clearances, bottlenecks, curvature,
       asymmetry, feature sizes, and boundary parity — never relying on vertex
       count alone.
  2. Adaptive Boundary Loop Generation (`compute_adaptive_offset_loop_2d`):
       Per-vertex local-clearance offset loops with smoothing, miter clamping,
       and self-intersection prevention.
  3. Generalized M-Sector Geometric Bridge (`bridge_ring_to_outer_polygon`):
       Visibility-checked dynamic programming anchor solver that bridges any
       inner loop to any M-sided outer polygon (M >= 3, convex or concave).
  4. Multi-Hole & General Constrained Quad Partitioner (`partition_annulus_to_quads`):
       Self-contained 2D constrained bridge-ear-clipper + quality-weighted
       triangle-to-quad pairing (handles multi-hole, concave, and narrow regions).
  5. Pole-Based Step-Downs (`_emit_3to1_quad_block`, `build_closed_ring_stepdown`,
       `plan_dense_boundary_flat_patch`):
       Curvature-aware 3-to-1 quad reducers + T-junction-free nested pockets.
  6. Adaptive Quality-Driven Relaxation (`adaptive_relax_planar_patch_2d`):
       Area-safe, convexity-preserving Laplacian relaxation with convergence
       detection.
  7. Strategy Selection & Quality Scoring (`select_and_build_planar_topology`):
       Evaluates candidate strategies against measurable quality criteria,
       rejecting poor candidates and recording full decision traces.
"""

import bisect
import math
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Lightweight 2D Vector & Segment Primitives
# ---------------------------------------------------------------------------

def _v2_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _v2_sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _v2_scale(a, s):
    return (a[0] * s, a[1] * s)


def _v2_lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _v2_dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _v2_cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _v2_len_sq(a):
    return a[0] * a[0] + a[1] * a[1]


def _v2_len(a):
    return math.hypot(a[0], a[1])


def _v2_norm(a):
    l = math.hypot(a[0], a[1])
    if l < 1e-12:
        return (0.0, 0.0)
    return (a[0] / l, a[1] / l)


def signed_area_2d(pts):
    """Returns signed area of a 2D polygon (>0 CCW, <0 CW)."""
    area = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def point_to_segment_dist_2d(p, a, b):
    """Shortest 2D Euclidean distance from point `p` to segment `a-b`."""
    ab = _v2_sub(b, a)
    lsq = _v2_len_sq(ab)
    if lsq < 1e-12:
        return _v2_len(_v2_sub(p, a))
    t = max(0.0, min(1.0, _v2_dot(_v2_sub(p, a), ab) / lsq))
    proj = (a[0] + ab[0] * t, a[1] + ab[1] * t)
    return _v2_len(_v2_sub(p, proj))


def segments_properly_intersect_2d(a1, a2, b1, b2, eps=1e-7):
    """Returns True if open segments (a1, a2) and (b1, b2) strictly cross."""
    # Quick AABB reject
    if (
        max(a1[0], a2[0]) < min(b1[0], b2[0]) - eps
        or max(b1[0], b2[0]) < min(a1[0], a2[0]) - eps
        or max(a1[1], a2[1]) < min(b1[1], b2[1]) - eps
        or max(b1[1], b2[1]) < min(a1[1], a2[1]) - eps
    ):
        return False

    # Shared endpoint check (touching at endpoints is not a crossing)
    for pa in (a1, a2):
        for pb in (b1, b2):
            if _v2_len_sq(_v2_sub(pa, pb)) <= eps * eps:
                return False

    d1 = _v2_sub(a2, a1)
    d2 = _v2_sub(b2, b1)
    denom = _v2_cross(d1, d2)
    if abs(denom) <= 1e-12:
        return False

    diff = _v2_sub(b1, a1)
    t = _v2_cross(diff, d2) / denom
    u = _v2_cross(diff, d1) / denom
    return (eps < t < 1.0 - eps) and (eps < u < 1.0 - eps)


def loop_self_intersects_2d(pts):
    """Returns True if any two non-adjacent edges of a closed 2D loop cross."""
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        a1, a2 = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = pts[j], pts[(j + 1) % n]
            if segments_properly_intersect_2d(a1, a2, b1, b2):
                return True
    return False


def quad_signed_area_2d(p0, p1, p2, p3):
    return 0.5 * (
        _v2_cross(_v2_sub(p1, p0), _v2_sub(p2, p0))
        + _v2_cross(_v2_sub(p2, p0), _v2_sub(p3, p0))
    )


def tri_signed_area_2d(p0, p1, p2):
    return 0.5 * _v2_cross(_v2_sub(p1, p0), _v2_sub(p2, p0))


def quad_is_strictly_convex_2d(p0, p1, p2, p3, eps=1e-9):
    pts = (p0, p1, p2, p3)
    signs = []
    for i in range(4):
        a = _v2_sub(pts[(i + 1) % 4], pts[i])
        b = _v2_sub(pts[(i + 2) % 4], pts[(i + 1) % 4])
        c = _v2_cross(a, b)
        if abs(c) <= eps:
            return False
        signs.append(c > 0.0)
    return all(signs) or not any(signs)


def quad_aspect_ratio_2d(p0, p1, p2, p3):
    lens = (
        _v2_len(_v2_sub(p1, p0)),
        _v2_len(_v2_sub(p2, p1)),
        _v2_len(_v2_sub(p3, p2)),
        _v2_len(_v2_sub(p0, p3)),
    )
    mn = min(lens)
    mx = max(lens)
    if mn < 1e-9:
        return 999.0
    return mx / mn


def quad_min_angle_deg_2d(p0, p1, p2, p3):
    pts = (p0, p1, p2, p3)
    min_ang = 180.0
    for i in range(4):
        u = _v2_norm(_v2_sub(pts[(i - 1) % 4], pts[i]))
        v = _v2_norm(_v2_sub(pts[(i + 1) % 4], pts[i]))
        dot = max(-1.0, min(1.0, _v2_dot(u, v)))
        ang = math.degrees(math.acos(dot))
        if ang < min_ang:
            min_ang = ang
    return min_ang


def point_in_polygon_2d(p, poly):
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            x_int = x0 + (y - y0) * (x1 - x0) / (y1 - y0 + 1e-18)
            if x < x_int:
                inside = not inside
    return inside


def _polygon_is_convex_2d(pts, eps=1e-8):
    n = len(pts)
    if n < 3:
        return False
    pos = False
    neg = False
    for i in range(n):
        a = _v2_sub(pts[(i + 1) % n], pts[i])
        b = _v2_sub(pts[(i + 2) % n], pts[(i + 1) % n])
        c = _v2_cross(a, b)
        if c > eps:
            pos = True
        elif c < -eps:
            neg = True
        if pos and neg:
            return False
    return True


def _polygon_centroid_2d(pts):
    n = len(pts)
    if n == 0:
        return (0.0, 0.0)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


def _polygon_perimeter_2d(pts):
    n = len(pts)
    return sum(_v2_len(_v2_sub(pts[(i + 1) % n], pts[i])) for i in range(n))


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------

@dataclass
class PlanarPatch2D:
    """Self-contained 2D planar topology mesh decoupled from BMesh/OCCT."""
    points: list = field(default_factory=list)   # list of (u, v) tuples
    faces: list = field(default_factory=list)    # list of tuple of vertex indices
    pinned: set = field(default_factory=set)     # fixed CAD boundary vertex indices

    def add_point(self, pt, pin=False):
        idx = len(self.points)
        self.points.append((float(pt[0]), float(pt[1])))
        if pin:
            self.pinned.add(idx)
        return idx

    def add_face(self, verts):
        if len(verts) < 3 or len(set(verts)) < len(verts):
            return False
        self.faces.append(tuple(verts))
        return True


@dataclass
class GeometryProfile:
    """Quantitative geometric analysis of a planar CAD face and its extrusions."""
    outer_count: int
    outer_is_convex: bool
    outer_area: float
    outer_perimeter: float
    hole_count: int
    hole_counts: list
    holes_convex: list
    hole_min_clearances: list
    hole_max_clearances: list
    hole_asymmetry: list          # max_clear / max(min_clear, eps)
    total_boundary_edges: int
    is_odd_perimeter: bool
    has_narrow_bottleneck: bool   # True if any clearance < 10% of feature radius


@dataclass
class TopologyPlanResult:
    """Complete output of the adaptive planner including decision trace & metrics."""
    patch: PlanarPatch2D
    outer_idx: list
    remaining_inner_rings: list
    fully_solved: bool
    strategy_selected: str
    strategies_attempted: list
    rejection_reasons: dict
    quality: dict
    profile: GeometryProfile


# ---------------------------------------------------------------------------
# Stage 1: Geometry Classification & Analysis
# ---------------------------------------------------------------------------

def compute_per_vertex_clearance_2d(hole_pts, outer_pts, other_holes):
    """Computes exact 2D clearance from every vertex of `hole_pts` to all obstacles."""
    clearances = []
    n_out = len(outer_pts)
    for p in hole_pts:
        mc = float("inf")
        for k in range(n_out):
            d = point_to_segment_dist_2d(p, outer_pts[k], outer_pts[(k + 1) % n_out])
            if d < mc:
                mc = d
        for other in other_holes:
            n_oth = len(other)
            for k in range(n_oth):
                d = point_to_segment_dist_2d(p, other[k], other[(k + 1) % n_oth])
                if d < mc:
                    mc = d
        clearances.append(mc)
    return clearances


def compute_hole_clearance_2d(hole_pts, outer_pts, other_holes):
    """Minimum 2D distance from `hole_pts` to `outer_pts` and all `other_holes`."""
    cs = compute_per_vertex_clearance_2d(hole_pts, outer_pts, other_holes)
    return min(cs) if cs else 0.0


def analyze_planar_geometry(outer_pts, holes_pts):
    """
    Performs geometric analysis of a planar face before topology planning:
    convexity, per-hole local clearances, asymmetry, bottlenecks, and parity.
    """
    outer_area = abs(signed_area_2d(outer_pts))
    outer_perim = _polygon_perimeter_2d(outer_pts)
    outer_convex = _polygon_is_convex_2d(outer_pts)

    hole_counts = [len(h) for h in holes_pts]
    holes_convex = [_polygon_is_convex_2d(h) for h in holes_pts]
    min_clears = []
    max_clears = []
    asymmetries = []
    narrow = False

    for i, h in enumerate(holes_pts):
        others = [holes_pts[j] for j in range(len(holes_pts)) if j != i]
        cs = compute_per_vertex_clearance_2d(h, outer_pts, others)
        mn = min(cs) if cs else 0.0
        mx = max(cs) if cs else 0.0
        min_clears.append(mn)
        max_clears.append(mx)
        asymmetries.append(mx / max(mn, 1e-6))

        h_perim = _polygon_perimeter_2d(h)
        approx_r = h_perim / (2.0 * math.pi) if h_perim > 1e-6 else 1.0
        if mn < 0.12 * approx_r or mn < 0.15:
            narrow = True

    total_edges = len(outer_pts) + sum(hole_counts)
    return GeometryProfile(
        outer_count=len(outer_pts),
        outer_is_convex=outer_convex,
        outer_area=outer_area,
        outer_perimeter=outer_perim,
        hole_count=len(holes_pts),
        hole_counts=hole_counts,
        holes_convex=holes_convex,
        hole_min_clearances=min_clears,
        hole_max_clearances=max_clears,
        hole_asymmetry=asymmetries,
        total_boundary_edges=total_edges,
        is_odd_perimeter=(total_edges % 2 == 1),
        has_narrow_bottleneck=narrow,
    )


# ---------------------------------------------------------------------------
# Stage 2: Adaptive Boundary Loop Generation (Local-Clearance Offsets)
# ---------------------------------------------------------------------------

def compute_outward_offset_loop_2d(loop_pts, offset_dist):
    """Uniform outward offset with miter clamping (helper & fallback)."""
    return compute_adaptive_offset_loop_2d(loop_pts, [offset_dist] * len(loop_pts))


def compute_adaptive_offset_loop_2d(loop_pts, per_vertex_dists, outer_pts=None):
    """
    Offsets a closed 2D extrusion perimeter outward into the flat face using
    per-vertex local distances (`per_vertex_dists`). Smooths distances along
    the loop, clamps sharp miters, checks for self-intersections and outer
    containment, and shrinks gracefully if any local collision occurs.
    """
    n = len(loop_pts)
    ccw = signed_area_2d(loop_pts) > 0.0

    # Smooth per-vertex distances slightly so collar width transitions gently
    dists = list(per_vertex_dists)
    for _ in range(2):
        smoothed = []
        for i in range(n):
            d_avg = 0.25 * dists[(i - 1) % n] + 0.50 * dists[i] + 0.25 * dists[(i + 1) % n]
            smoothed.append(min(dists[i], d_avg) if d_avg > dists[i] * 1.15 else d_avg)
        dists = smoothed

    edge_normals = []
    for i in range(n):
        d = _v2_norm(_v2_sub(loop_pts[(i + 1) % n], loop_pts[i]))
        en = (d[1], -d[0]) if ccw else (-d[1], d[0])
        edge_normals.append(en)

    # Attempt offset with progressive shrink guard against self-intersection
    for scale in (1.0, 0.72, 0.50, 0.32):
        out_pts = []
        for i in range(n):
            d_i = dists[i] * scale
            n_prev = edge_normals[(i - 1) % n]
            n_curr = edge_normals[i]
            bis = _v2_add(n_prev, n_curr)
            if _v2_len(bis) < 1e-6:
                offset_vec = _v2_scale(n_curr, d_i)
            else:
                bis = _v2_norm(bis)
                cos_half = max(0.35, _v2_dot(bis, n_curr))
                miter_len = min(d_i / cos_half, d_i * 1.45)
                offset_vec = _v2_scale(bis, miter_len)
            out_pts.append(_v2_add(loop_pts[i], offset_vec))

        if loop_self_intersects_2d(out_pts):
            continue
        if outer_pts is not None:
            if not all(point_in_polygon_2d(p, outer_pts) for p in out_pts):
                continue
        return out_pts

    # Ultra-safe minimal fallback
    return [
        _v2_add(loop_pts[i], _v2_scale(edge_normals[i], dists[i] * 0.18))
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Stage 3: Pole-Based Edge-Flow Redirection (Symmetric 4-Quad 3-to-1 Reducer)
# ---------------------------------------------------------------------------

def _emit_3to1_quad_block(patch, a0, a1, a2, a3, b0, b1):
    """
    Emits the symmetric 4-quad 3-to-1 density reducer between 3 dense edges
    (a0-a1-a2-a3) and 1 coarse edge (b0-b1), placing two 3-poles cleanly inside
    the flat transition band and 5-poles on the outer coarse ring.
    """
    pa0, pa1, pa2, pa3 = (
        patch.points[a0], patch.points[a1], patch.points[a2], patch.points[a3]
    )
    pb0, pb1 = patch.points[b0], patch.points[b1]

    mid_top_l = _v2_lerp(pb0, pb1, 0.30)
    mid_top_r = _v2_lerp(pb0, pb1, 0.70)
    pL_pos = _v2_lerp(pa1, mid_top_l, 0.50)
    pR_pos = _v2_lerp(pa2, mid_top_r, 0.50)

    for ratio in (0.50, 0.40, 0.62, 0.30, 0.72):
        cand_l = _v2_lerp(pa1, mid_top_l, ratio)
        cand_r = _v2_lerp(pa2, mid_top_r, ratio)
        if (
            quad_is_strictly_convex_2d(pa0, pa1, cand_l, pb0)
            and quad_is_strictly_convex_2d(pa1, pa2, cand_r, cand_l)
            and quad_is_strictly_convex_2d(pa2, pa3, pb1, cand_r)
            and quad_is_strictly_convex_2d(pb0, cand_l, cand_r, pb1)
        ):
            pL_pos, pR_pos = cand_l, cand_r
            break

    pL = patch.add_point(pL_pos, pin=False)
    pR = patch.add_point(pR_pos, pin=False)

    patch.add_face((a0, a1, pL, b0))
    patch.add_face((a1, a2, pR, pL))
    patch.add_face((a2, a3, b1, pR))
    patch.add_face((b0, pL, pR, b1))


def build_closed_ring_stepdown(patch, inner_indices, outer_target_pts, target_count):
    """
    Reduces a closed ring of `N` vertices outward to `M` vertices using
    curvature-aware, evenly spaced 3-to-1 quad reducers (plus 1 parity 2-to-1
    if `N - target_count` is odd).
    """
    n = len(inner_indices)
    if target_count >= n or n < 5:
        out_ring = [patch.add_point(p, pin=False) for p in outer_target_pts]
        for i in range(n):
            i_next = (i + 1) % n
            patch.add_face((inner_indices[i], inner_indices[i_next], out_ring[i_next], out_ring[i]))
        return out_ring

    diff = n - target_count
    need_parity_tri = (diff % 2 == 1)
    n_avail = n - (2 if need_parity_tri else 0)
    desired_k = (diff - (1 if need_parity_tri else 0)) // 2
    max_k = (n_avail // 4) if n_avail >= 8 else (n_avail // 3)
    k = max(0, min(desired_k, max_k))

    pass_count = n_avail - 3 * k
    blocks = []
    if k > 0:
        total_slots = k + pass_count
        err = 0
        for _ in range(total_slots):
            err += k
            if err >= total_slots:
                blocks.append("3to1")
                err -= total_slots
            else:
                blocks.append("1to1")
    else:
        blocks = ["1to1"] * pass_count

    if need_parity_tri:
        blocks.insert(0, "2to1")

    # Curvature-aware rotation: place reducers on the flattest segments
    inner_pts = [patch.points[vi] for vi in inner_indices]
    turn_cost = []
    for i in range(n):
        d_prev = _v2_norm(_v2_sub(inner_pts[i], inner_pts[(i - 1) % n]))
        d_next = _v2_norm(_v2_sub(inner_pts[(i + 1) % n], inner_pts[i]))
        turn_cost.append(1.0 - _v2_dot(d_prev, d_next))

    best_rot = 0
    best_score = float("inf")
    for rot in range(n):
        score = 0.0
        cur = rot
        for btype in blocks:
            if btype == "3to1":
                score += (
                    turn_cost[(cur + 1) % n]
                    + turn_cost[(cur + 2) % n]
                    + 0.5 * (turn_cost[cur % n] + turn_cost[(cur + 3) % n])
                )
                cur += 3
            elif btype == "2to1":
                score += turn_cost[(cur + 1) % n] + 0.5 * (turn_cost[cur % n] + turn_cost[(cur + 2) % n])
                cur += 2
            else:
                cur += 1
        if score < best_score:
            best_score = score
            best_rot = rot

    block_starts = []
    cursor = best_rot
    for btype in blocks:
        block_starts.append(cursor % n)
        cursor += 3 if btype == "3to1" else (2 if btype == "2to1" else 1)

    m = len(blocks)
    if m <= 8:
        cx, cy = _polygon_centroid_2d(outer_target_pts)
        sec_boost = min(1.35, 1.0 / max(0.70, math.cos(math.pi / m)))
        out_ring = []
        for idx in block_starts:
            p = outer_target_pts[idx]
            vx, vy = p[0] - cx, p[1] - cy
            out_ring.append(patch.add_point((cx + vx * sec_boost, cy + vy * sec_boost), pin=False))
    else:
        out_ring = [patch.add_point(outer_target_pts[idx], pin=False) for idx in block_starts]

    for bi, btype in enumerate(blocks):
        s = block_starts[bi]
        b0 = out_ring[bi]
        b1 = out_ring[(bi + 1) % m]
        if btype == "3to1":
            _emit_3to1_quad_block(
                patch,
                inner_indices[s % n],
                inner_indices[(s + 1) % n],
                inner_indices[(s + 2) % n],
                inner_indices[(s + 3) % n],
                b0,
                b1,
            )
        elif btype == "2to1":
            a0 = inner_indices[s % n]
            a1 = inner_indices[(s + 1) % n]
            a2 = inner_indices[(s + 2) % n]
            patch.add_face((a0, a1, b1, b0))
            patch.add_face((a1, a2, b1))
        else:
            patch.add_face((inner_indices[s % n], inner_indices[(s + 1) % n], b1, b0))

    return out_ring


def build_open_strip_stepdown(patch, dense_row, target_row_pts, target_edges, next_is_pinned=False):
    """Reduces an open chain of `N` edges to `M = N - 2*k` edges with 3-to-1 blocks."""
    n_edges = len(dense_row) - 1
    if n_edges < 3 or target_edges >= n_edges:
        out_row = list(target_row_pts) if next_is_pinned else [patch.add_point(p, pin=False) for p in target_row_pts]
        for i in range(n_edges):
            patch.add_face((dense_row[i], dense_row[i + 1], out_row[i + 1], out_row[i]))
        return out_row

    max_k = n_edges // 3
    desired_k = (n_edges - target_edges) // 2
    k = max(1, min(desired_k, max_k))
    pass_count = n_edges - 3 * k
    total_slots = k + pass_count

    if k == 1 and pass_count >= 2:
        left_p = pass_count // 2
        blocks = ["1to1"] * left_p + ["3to1"] + ["1to1"] * (pass_count - left_p)
    else:
        blocks = []
        err = 0
        for _ in range(total_slots):
            err += k
            if err >= total_slots:
                blocks.append("3to1")
                err -= total_slots
            else:
                blocks.append("1to1")

    block_starts = []
    cursor = 0
    for btype in blocks:
        block_starts.append(cursor)
        cursor += 3 if btype == "3to1" else 1
    block_starts.append(n_edges)

    if next_is_pinned:
        out_row = list(target_row_pts)
    else:
        out_row = [patch.add_point(target_row_pts[idx], pin=False) for idx in block_starts]

    for bi, btype in enumerate(blocks):
        s = block_starts[bi]
        b0, b1 = out_row[bi], out_row[bi + 1]
        if btype == "3to1":
            _emit_3to1_quad_block(
                patch,
                dense_row[s], dense_row[s + 1], dense_row[s + 2], dense_row[s + 3],
                b0, b1,
            )
        else:
            patch.add_face((dense_row[s], dense_row[s + 1], b1, b0))

    return out_row


# ---------------------------------------------------------------------------
# Stage 4: Generalized M-Sector Geometric Boundary Bridge (Any M >= 3)
# ---------------------------------------------------------------------------

def _bridge_sector_to_edge(patch, sector_verts, b0, b1):
    """
    Connects an open inner chain `sector_verts` (`c >= 1` edges) to one outer
    edge `(b0, b1)` using quads (+ at most 1 tri if `c` is even), zero T-junctions.
    """
    c = len(sector_verts) - 1
    if c == 1:
        patch.add_face((sector_verts[0], sector_verts[1], b1, b0))
        return
    if c == 2:
        patch.add_face((sector_verts[0], sector_verts[1], b1, b0))
        patch.add_face((sector_verts[1], sector_verts[2], b1))
        return
    if c == 3:
        _emit_3to1_quad_block(
            patch,
            sector_verts[0], sector_verts[1], sector_verts[2], sector_verts[3],
            b0, b1,
        )
        return

    curr = list(sector_verts)
    pb0, pb1 = patch.points[b0], patch.points[b1]
    depth = 0
    while len(curr) - 1 >= 4 and depth < 3:
        depth += 1
        n_cur = len(curr) - 1
        inner = curr[1:-1]
        n_mid = len(inner) - 1
        if n_mid < 1:
            break
        max_drop = 2 * (n_mid // 3)
        target_mid = max(1, n_mid - max_drop)
        if (n_mid - target_mid) % 2 != 0:
            target_mid = max(1, target_mid - 1) if target_mid > 1 else target_mid + 1

        frac = min(0.60, 0.34 + 0.15 * (depth - 1))
        row_pts = [
            _v2_lerp(patch.points[inner[i]], _v2_lerp(pb0, pb1, (i + 1) / n_cur), frac)
            for i in range(n_mid + 1)
        ]
        next_mid = build_open_strip_stepdown(patch, inner, row_pts, target_mid, next_is_pinned=False)
        patch.add_face((curr[0], curr[1], next_mid[0], b0))
        patch.add_face((curr[-2], curr[-1], b1, next_mid[-1]))
        curr = next_mid

    rem = len(curr) - 1
    if rem == 1:
        patch.add_face((curr[0], curr[1], b1, b0))
    elif rem == 2:
        patch.add_face((curr[0], curr[1], b1, b0))
        patch.add_face((curr[1], curr[2], b1))
    elif rem == 3:
        _emit_3to1_quad_block(patch, curr[0], curr[1], curr[2], curr[3], b0, b1)
    else:
        for i in range(rem - 1):
            patch.add_face((curr[i], curr[i + 1], b0))
        patch.add_face((curr[rem - 1], curr[rem], b1, b0))


def _segment_is_visible(p_a, p_b, poly_loops):
    """Returns True if segment (p_a, p_b) does not cross any edge of `poly_loops`."""
    for loop in poly_loops:
        nl = len(loop)
        for i in range(nl):
            if segments_properly_intersect_2d(p_a, p_b, loop[i], loop[(i + 1) % nl]):
                return False
    return True


def plan_outer_edge_subdivisions_2d(
    outer_edges_pts,
    holes_pts,
    outer_is_line,
    existing_segs,
    max_subdiv_per_edge=6,
):
    """
    Geometry-aware outer-edge subdivision planner for arbitrary M-sided planar
    faces containing 1 or more inner extrusions/holes (works for rectangles,
    trapezoids, triangles, pentagons, hexagons, mixed curved+straight outer
    boundaries, and multi-hole plates).

    Instead of relying on edge length alone, evaluates:
      1. Inner boundary vertex projections onto each visible outer edge
         (how many inner vertices actually face each outer edge).
      2. Outer edge lengths & local clearance (prevents over-subdividing short
         edges into high-aspect slivers).
      3. Existing subdivisions on curved/neighboring outer edges.

    Returns a list of target segment counts (one per outer edge, >= existing_segs).
    """
    m = len(outer_edges_pts)
    if m == 0 or not holes_pts:
        return list(existing_segs)

    # Build outer boundary loop segments for visibility & projection
    outer_loop = [seg[0] for seg in outer_edges_pts]
    edge_lens = [_v2_len(_v2_sub(seg[1], seg[0])) for seg in outer_edges_pts]
    edge_dirs = [_v2_norm(_v2_sub(seg[1], seg[0])) for seg in outer_edges_pts]
    outer_ccw = signed_area_2d(outer_loop) > 0.0

    # Inward normal for each outer edge (pointing into the planar face)
    inward_norms = [
        (-d[1], d[0]) if outer_ccw else (d[1], -d[0])
        for d in edge_dirs
    ]

    # Project every inner hole vertex onto its best facing outer edge
    facing_counts = [0] * m
    min_dist_to_edge = [float("inf")] * m

    for h_pts in holes_pts:
        for p in h_pts:
            best_k = -1
            best_score = float("inf")
            for k in range(m):
                a, b = outer_edges_pts[k]
                d = point_to_segment_dist_2d(p, a, b)
                # Prefer edges that actually face `p` (p lies on inward side)
                mid = _v2_lerp(a, b, 0.5)
                to_p = _v2_norm(_v2_sub(p, mid))
                align = _v2_dot(to_p, inward_norms[k])
                if align < -0.15:
                    continue
                score = d / max(0.25, align + 0.35)
                if score < best_score:
                    best_score = score
                    best_k = k
            if best_k >= 0:
                facing_counts[best_k] += 1
                d_exact = point_to_segment_dist_2d(p, outer_edges_pts[best_k][0], outer_edges_pts[best_k][1])
                if d_exact < min_dist_to_edge[best_k]:
                    min_dist_to_edge[best_k] = d_exact

    # Compute quality-aware target segments per outer straight edge
    targets = list(existing_segs)
    for k in range(m):
        if not outer_is_line[k]:
            continue
        fc = facing_counts[k]
        if fc <= 1:
            continue

        # Target segments based on facing inner density, capped by aspect-ratio guard:
        # keep segment length >= 0.45 * min_dist_to_edge (prevents skinny slivers!)
        clear_k = min_dist_to_edge[k] if min_dist_to_edge[k] < float("inf") else edge_lens[k]
        max_by_aspect = max(1, int(edge_lens[k] / max(0.35 * clear_k, 1e-4)))
        desired = max(1, min(fc, max_subdiv_per_edge, max_by_aspect))
        targets[k] = max(targets[k], desired)

    # For single-hole faces, never over-subdivide the outer boundary past the
    # inner loop's vertex count (keeps n_in >= m_out so clean 1-to-1 / M-sector
    # bridging always applies without forcing outer-to-inner step-downs).
    if len(holes_pts) == 1:
        total_inner = len(holes_pts[0])
        while sum(targets) > total_inner:
            # Trim 1 segment from the straight edge with the largest added subdivs
            best_k = -1
            best_excess = 0
            for k in range(m):
                if outer_is_line[k] and targets[k] > existing_segs[k]:
                    excess = targets[k] - existing_segs[k]
                    if excess > best_excess:
                        best_excess = excess
                        best_k = k
            if best_k < 0:
                break
            targets[best_k] -= 1

    return targets


def _vertex_outward_normals_2d(pts):
    """Returns approximate unit outward normal at each vertex of a closed 2D loop."""
    n = len(pts)
    ccw = signed_area_2d(pts) > 0.0
    e_norms = []
    for i in range(n):
        d = _v2_norm(_v2_sub(pts[(i + 1) % n], pts[i]))
        e_norms.append((d[1], -d[0]) if ccw else (-d[1], d[0]))
    v_norms = []
    for i in range(n):
        v_norms.append(_v2_norm(_v2_add(e_norms[(i - 1) % n], e_norms[i])))
    return v_norms


def _vertex_corner_sharpness_2d(pts):
    """Returns corner sharpness in [0, 2] at each vertex (0=straight, 1=90deg, 2=180deg)."""
    n = len(pts)
    sharp = []
    for i in range(n):
        d_prev = _v2_norm(_v2_sub(pts[i], pts[(i - 1) % n]))
        d_next = _v2_norm(_v2_sub(pts[(i + 1) % n], pts[i]))
        sharp.append(1.0 - _v2_dot(d_prev, d_next))
    return sharp


def bridge_ring_to_outer_polygon(patch, inner_r, outer_idx):
    """
    Generalized M-Sector Geometric Bridge (works for ANY M >= 3 outer polygon:
    triangles, quads, trapezoids, pentagons, hexagons, chamfered/L-shaped plates).

    Uses visibility-checked Dynamic Programming with topology-aware correspondence
    scoring:
      - Spatial distance
      - Outward normal / ray direction alignment (avoids sheared/twisted quads)
      - Corner preservation (aligns sharp inner corners with sharp outer corners)
      - Sector balance
    """
    n_in = len(inner_r)
    m_out = len(outer_idx)
    if n_in < 3 or m_out < 3 or n_in < m_out:
        return False

    a_in = signed_area_2d([patch.points[i] for i in inner_r])
    a_out = signed_area_2d([patch.points[i] for i in outer_idx])
    aligned_out = list(outer_idx)
    if (a_in > 0.0) != (a_out > 0.0):
        aligned_out = list(reversed(aligned_out))

    in_pts = [patch.points[i] for i in inner_r]
    out_pts = [patch.points[i] for i in aligned_out]
    boundary_loops = [in_pts, out_pts]

    in_norms = _vertex_outward_normals_2d(in_pts)
    in_sharp = _vertex_corner_sharpness_2d(in_pts)
    out_sharp = _vertex_corner_sharpness_2d(out_pts)

    # Characteristic scale for normalizing distance vs direction/corner terms
    char_len = max(1e-3, _polygon_perimeter_2d(out_pts) / m_out)
    inv_char_sq = 1.0 / (char_len * char_len)

    # Precompute topology-aware correspondence cost matrix [m_out][n_in]
    INF = 1e18
    cost_mat = [[INF] * n_in for _ in range(m_out)]
    for k in range(m_out):
        for i in range(n_in):
            if not _segment_is_visible(in_pts[i], out_pts[k], boundary_loops):
                continue
            ray = _v2_sub(out_pts[k], in_pts[i])
            dist_sq = _v2_len_sq(ray)
            ray_dir = _v2_norm(ray)

            # 1. Normalized spatial distance
            c_dist = dist_sq * inv_char_sq

            # 2. Direction alignment with inner outward normal (penalizes sheared rays)
            align = _v2_dot(in_norms[i], ray_dir)
            c_dir = 1.5 * max(0.0, 1.0 - align)

            # 3. Corner preservation bonus/penalty (sharp outer corners prefer sharp inner corners)
            c_corner = 0.4 * abs(out_sharp[k] - in_sharp[i])

            cost_mat[k][i] = c_dist + c_dir + c_corner

    vis_cands = sorted(
        [i for i in range(n_in) if cost_mat[0][i] < INF * 0.5],
        key=lambda i: cost_mat[0][i],
    )
    start_cands = vis_cands if n_in == m_out else vis_cands[:6]
    if not start_cands:
        return False

    best_anchors = None
    best_total = INF
    avg_span = n_in / m_out

    for a0 in start_cands:
        # DP table: dp[k][offset] = (min_cost, prev_offset)
        # where offset in 0..n_in-1 means inner index (a0 + offset) % n_in
        dp = [{} for _ in range(m_out)]
        dp[0][0] = (cost_mat[0][a0], -1)

        for k in range(1, m_out):
            min_off = k
            max_off = n_in - (m_out - k)
            for off in range(min_off, max_off + 1):
                i_cur = (a0 + off) % n_in
                c_anchor = cost_mat[k][i_cur]
                if c_anchor >= INF * 0.5:
                    continue
                best_prev_c = INF
                best_prev_o = -1
                for prev_o, (prev_c, _) in dp[k - 1].items():
                    if prev_o >= off:
                        continue
                    span = off - prev_o
                    balance_pen = 0.05 * (span - avg_span) * (span - avg_span)
                    tot = prev_c + c_anchor + balance_pen
                    if tot < best_prev_c:
                        best_prev_c = tot
                        best_prev_o = prev_o
                if best_prev_o >= 0:
                    dp[k][off] = (best_prev_c, best_prev_o)

        # Close loop from last corner (m_out - 1) back to a0 (offset = n_in)
        for last_off, (last_c, _) in dp[m_out - 1].items():
            last_span = n_in - last_off
            if last_span < 1:
                continue
            tot = last_c + 0.05 * (last_span - avg_span) * (last_span - avg_span)
            if tot < best_total:
                # Reconstruct monotonic anchors
                offs = [0] * m_out
                cur_o = last_off
                for k in range(m_out - 1, -1, -1):
                    offs[k] = cur_o
                    cur_o = dp[k][cur_o][1]
                best_total = tot
                best_anchors = [(a0 + o) % n_in for o in offs]

    if best_anchors is None:
        return False

    n_pts_before = len(patch.points)
    n_faces_before = len(patch.faces)

    for k in range(m_out):
        start = best_anchors[k]
        end = best_anchors[(k + 1) % m_out]
        span = (end - start) % n_in
        sector_verts = [inner_r[(start + j) % n_in] for j in range(span + 1)]
        _bridge_sector_to_edge(patch, sector_verts, aligned_out[k], aligned_out[(k + 1) % m_out])

    # Validate orientation, convexity, and minimum angle of all newly created bridge faces
    # For CCW inner ring (a_in > 0), outward quads (a0, a1, b1, b0) wind CW (negative area)
    sign_ref = -1.0 if a_in > 0.0 else 1.0
    for f in patch.faces[n_faces_before:]:
        if len(f) == 4:
            p0, p1, p2, p3 = (
                patch.points[f[0]], patch.points[f[1]],
                patch.points[f[2]], patch.points[f[3]],
            )
            if (
                quad_signed_area_2d(p0, p1, p2, p3) * sign_ref <= 1e-8
                or not quad_is_strictly_convex_2d(p0, p1, p2, p3)
                or quad_min_angle_deg_2d(p0, p1, p2, p3) < 12.0
            ):
                del patch.points[n_pts_before:]
                del patch.faces[n_faces_before:]
                return False
        elif len(f) == 3:
            if tri_signed_area_2d(patch.points[f[0]], patch.points[f[1]], patch.points[f[2]]) * sign_ref <= 1e-8:
                del patch.points[n_pts_before:]
                del patch.faces[n_faces_before:]
                return False

    return True


# ---------------------------------------------------------------------------
# Stage 5: Self-Contained Multi-Hole Constrained Triangulation + Quad Pairing
# ---------------------------------------------------------------------------

def _point_in_tri_2d(p, a, b, c, eps=1e-9):
    c1 = _v2_cross(_v2_sub(b, a), _v2_sub(p, a))
    c2 = _v2_cross(_v2_sub(c, b), _v2_sub(p, b))
    c3 = _v2_cross(_v2_sub(a, c), _v2_sub(p, c))
    return (c1 >= -eps and c2 >= -eps and c3 >= -eps) or (c1 <= eps and c2 <= eps and c3 <= eps)


def _merge_holes_into_simple_polygon(pts_lookup, outer_idx, hole_rings_idx):
    """
    Eberly's hole-bridging algorithm: merges arbitrary inner hole loops into
    the outer polygon via mutually visible non-crossing bridge cuts, returning
    a single vertex-index cycle ready for ear-clipping triangulation.
    """
    # Ensure outer is CCW
    poly = list(outer_idx)
    if signed_area_2d([pts_lookup[i] for i in poly]) < 0.0:
        poly.reverse()

    # Ensure every hole is CW and sort holes by rightmost X descending
    holes = []
    for h in hole_rings_idx:
        hl = list(h)
        if signed_area_2d([pts_lookup[i] for i in hl]) > 0.0:
            hl.reverse()
        max_x_pos = max(range(len(hl)), key=lambda idx: pts_lookup[hl[idx]][0])
        holes.append((pts_lookup[hl[max_x_pos]][0], hl, max_x_pos))

    holes.sort(key=lambda item: item[0], reverse=True)

    for h_i, (_max_x, hole, h_right_pos) in enumerate(holes):
        # All obstacles = current outer poly + this hole + all remaining unmerged holes!
        poly_pts = [pts_lookup[i] for i in poly]
        hole_pts = [pts_lookup[i] for i in hole]
        other_holes_pts = [[pts_lookup[i] for i in oh] for _, oh, _ in holes[h_i + 1 :]]
        all_obs = [poly_pts, hole_pts] + other_holes_pts

        # First try from rightmost vertex of the hole; if blocked, search ALL hole vertices
        # for the shortest unobstructed mutually visible bridge (never emit a crossing bridge!)
        best_h_pos = -1
        best_p_pos = -1
        best_dist = float("inf")

        cand_h_positions = [h_right_pos] + [idx for idx in range(len(hole)) if idx != h_right_pos]
        for h_pos in cand_h_positions:
            h_v = hole[h_pos]
            hp = pts_lookup[h_v]
            for pi, pv in enumerate(poly):
                pp = pts_lookup[pv]
                d = _v2_len_sq(_v2_sub(pp, hp))
                if d < best_dist and _segment_is_visible(hp, pp, all_obs):
                    best_dist = d
                    best_h_pos = h_pos
                    best_p_pos = pi
            if best_p_pos >= 0 and h_pos == h_right_pos:
                break

        if best_p_pos < 0:
            # No unobstructed bridge exists -> fail cleanly instead of crossing edges!
            return None

        h_v = hole[best_h_pos]
        h_rot = hole[best_h_pos:] + hole[:best_h_pos]
        poly = poly[: best_p_pos + 1] + h_rot + [h_v, poly[best_p_pos]] + poly[best_p_pos + 1 :]

    return poly


def _ear_clip_polygon_indices(pts_lookup, poly_idx):
    """Robust 2D ear-clipping triangulation on a simple CCW vertex-index cycle."""
    verts = list(poly_idx)
    tris = []
    guard = len(verts) * len(verts) + 10

    while len(verts) > 3 and guard > 0:
        guard -= 1
        n = len(verts)
        ear_found = False

        # Prefer ears with best minimum angle (avoids skinny slivers!)
        best_i = -1
        best_quality = -1.0

        for i in range(n):
            i_prev = verts[(i - 1) % n]
            i_curr = verts[i]
            i_next = verts[(i + 1) % n]
            if i_prev == i_curr or i_curr == i_next or i_prev == i_next:
                verts.pop(i)
                ear_found = True
                break

            pa, pb, pc = pts_lookup[i_prev], pts_lookup[i_curr], pts_lookup[i_next]
            area = tri_signed_area_2d(pa, pb, pc)
            if area <= 1e-9:
                continue

            # Check no other vertex lies inside triangle (pa, pb, pc)
            contains_other = False
            for j in range(n):
                vj = verts[j]
                if vj in (i_prev, i_curr, i_next):
                    continue
                if _point_in_tri_2d(pts_lookup[vj], pa, pb, pc):
                    contains_other = True
                    break
            if contains_other:
                continue

            # Quality = area / sum(edge_len^2) (prefers equilateral triangles)
            perim_sq = (
                _v2_len_sq(_v2_sub(pb, pa))
                + _v2_len_sq(_v2_sub(pc, pb))
                + _v2_len_sq(_v2_sub(pa, pc))
            )
            q = area / max(perim_sq, 1e-12)
            if q > best_quality:
                best_quality = q
                best_i = i

        if ear_found:
            continue

        if best_i >= 0:
            i_prev = verts[(best_i - 1) % n]
            i_curr = verts[best_i]
            i_next = verts[(best_i + 1) % n]
            tris.append((i_prev, i_curr, i_next))
            verts.pop(best_i)
        else:
            # Only collapse zero-width bridge spikes (i_prev == i_next).
            # NEVER pop a distinct collinear boundary vertex (that would drop a boundary
            # edge and create a T-junction + an edge cutting across existing vertices!).
            collapsed = False
            for i in range(n):
                if verts[(i - 1) % n] == verts[(i + 1) % n]:
                    verts.pop(i)
                    collapsed = True
                    break
            if not collapsed:
                return []

    if len(verts) == 3:
        if len(set(verts)) == 3:
            tris.append((verts[0], verts[1], verts[2]))
    elif len(verts) > 3:
        return []
    return tris


def pair_triangles_to_quads_2d(pts_lookup, tris):
    """
    Quality-weighted greedy triangle-to-quad pairing: scores every shared
    interior edge by the resulting quad's convexity, minimum angle, and aspect
    ratio, merging the best pairs into clean quads first.
    """
    if not tris:
        return []

    # Map undirected edge -> list of (tri_idx, opposite_vert)
    edge_to_tris = {}
    for ti, (a, b, c) in enumerate(tris):
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_to_tris.setdefault(key, []).append((ti, opp, u, v))

    # Score every candidate quad formed by two adjacent triangles
    candidates = []
    for key, adj in edge_to_tris.items():
        if len(adj) != 2:
            continue
        (t1, opp1, u1, v1), (t2, opp2, u2, v2) = adj
        if opp1 == opp2:
            continue
        # Quad vertices in consistent CCW order: (u1, opp2, v1, opp1) or (u1, opp1, v1, opp2)
        q = (u1, opp2, v1, opp1)
        p0, p1, p2, p3 = pts_lookup[q[0]], pts_lookup[q[1]], pts_lookup[q[2]], pts_lookup[q[3]]
        if quad_signed_area_2d(p0, p1, p2, p3) < 0.0:
            q = (u1, opp1, v1, opp2)
            p0, p1, p2, p3 = pts_lookup[q[0]], pts_lookup[q[1]], pts_lookup[q[2]], pts_lookup[q[3]]
        if not quad_is_strictly_convex_2d(p0, p1, p2, p3):
            continue

        min_ang = quad_min_angle_deg_2d(p0, p1, p2, p3)
        aspect = quad_aspect_ratio_2d(p0, p1, p2, p3)
        if min_ang < 18.0:
            continue
        score = min_ang - 12.0 * aspect
        candidates.append((score, t1, t2, q))

    candidates.sort(key=lambda item: item[0], reverse=True)

    used = set()
    faces_out = []
    for _score, t1, t2, q in candidates:
        if t1 in used or t2 in used:
            continue
        used.add(t1)
        used.add(t2)
        faces_out.append(q)

    for ti, tri in enumerate(tris):
        if ti not in used:
            faces_out.append(tri)

    return faces_out


def partition_annulus_to_quads(patch, outer_idx, inner_rings_idx):
    """
    Partitions an arbitrary planar region with 0, 1, or N inner loops (including
    concave holes, closely spaced multi-holes, and non-4-sided outer boundaries)
    into quality-paired quads + minimal triangles.
    """
    merged = _merge_holes_into_simple_polygon(patch.points, outer_idx, inner_rings_idx)
    if not merged:
        return False
    tris = _ear_clip_polygon_indices(patch.points, merged)
    if not tris:
        return False
    faces = pair_triangles_to_quads_2d(patch.points, tris)
    for f in faces:
        patch.add_face(f)
    return len(faces) > 0


# ---------------------------------------------------------------------------
# Stage 6: Adaptive Quality-Driven Relaxation
# ---------------------------------------------------------------------------

def adaptive_relax_planar_patch_2d(patch, max_iterations=16, damping=0.5, tol=0.01):
    """
    Quality-driven planar Laplacian relaxation:
      - Pins all CAD boundary vertices.
      - Rejects any vertex move that inverts or breaks convexity of an incident quad.
      - Tracks mean quad aspect ratio and stops early once converged (`delta < tol`)
        or when mesh quality is already high (`max_aspect <= 1.5`).
    """
    if max_iterations <= 0 or not patch.faces:
        return 0

    n_pts = len(patch.points)
    neighbors = [set() for _ in range(n_pts)]
    inc_faces = [[] for _ in range(n_pts)]

    for fi, face in enumerate(patch.faces):
        nf = len(face)
        for i in range(nf):
            u = face[i]
            v = face[(i + 1) % nf]
            neighbors[u].add(v)
            neighbors[v].add(u)
            inc_faces[u].append(fi)

    face_signs = []
    for face in patch.faces:
        if len(face) == 4:
            a = quad_signed_area_2d(
                patch.points[face[0]], patch.points[face[1]],
                patch.points[face[2]], patch.points[face[3]],
            )
        else:
            a = signed_area_2d([patch.points[i] for i in face])
        face_signs.append(1.0 if a >= 0.0 else -1.0)

    def _mean_aspect():
        tot = 0.0
        cnt = 0
        mx = 0.0
        for f in patch.faces:
            if len(f) == 4:
                ar = quad_aspect_ratio_2d(
                    patch.points[f[0]], patch.points[f[1]],
                    patch.points[f[2]], patch.points[f[3]],
                )
                tot += ar
                cnt += 1
                if ar > mx:
                    mx = ar
        return (tot / cnt if cnt else 1.0), mx

    prev_mean, prev_max = _mean_aspect()
    if prev_max <= 1.45:
        return 0

    iters_run = 0
    for it in range(max_iterations):
        iters_run = it + 1
        moved_any = False
        for vi in range(n_pts):
            if vi in patch.pinned or not neighbors[vi]:
                continue

            sx = sum(patch.points[nb][0] for nb in neighbors[vi])
            sy = sum(patch.points[nb][1] for nb in neighbors[vi])
            inv_deg = 1.0 / len(neighbors[vi])
            old_pt = patch.points[vi]
            cand = _v2_lerp(old_pt, (sx * inv_deg, sy * inv_deg), damping)
            if _v2_len_sq(_v2_sub(cand, old_pt)) < 1e-10:
                continue

            patch.points[vi] = cand
            valid = True
            for fi in inc_faces[vi]:
                face = patch.faces[fi]
                if len(face) == 4:
                    p0, p1, p2, p3 = (
                        patch.points[face[0]], patch.points[face[1]],
                        patch.points[face[2]], patch.points[face[3]],
                    )
                    if (
                        quad_signed_area_2d(p0, p1, p2, p3) * face_signs[fi] <= 1e-8
                        or not quad_is_strictly_convex_2d(p0, p1, p2, p3)
                    ):
                        valid = False
                        break
                else:
                    if signed_area_2d([patch.points[i] for i in face]) * face_signs[fi] <= 1e-8:
                        valid = False
                        break

            if valid:
                moved_any = True
            else:
                patch.points[vi] = old_pt

        if not moved_any:
            break

        cur_mean, cur_max = _mean_aspect()
        if it >= 2 and abs(prev_mean - cur_mean) < tol:
            break
        prev_mean = cur_mean

    return iters_run


# Backward-compatible alias
def relax_planar_patch_2d(patch, iterations=8, damping=0.5):
    return adaptive_relax_planar_patch_2d(patch, max_iterations=iterations, damping=damping)


# ---------------------------------------------------------------------------
# Stage 7: Comprehensive Quality Evaluation & Strategy Scoring
# ---------------------------------------------------------------------------

def evaluate_patch_quality(patch, expected_boundary_edges=None):
    """
    Evaluates a `PlanarPatch2D` across topological validity, pole distribution,
    quad aspect ratios, edge-length distribution, minimum face area, convexity,
    and T-junction / manifoldness checks.
    """
    n_quads = sum(1 for f in patch.faces if len(f) == 4)
    n_tris = sum(1 for f in patch.faces if len(f) == 3)
    n_ngons = sum(1 for f in patch.faces if len(f) > 4)
    total_faces = len(patch.faces)

    edge_counts = {}
    edge_lengths = []
    vert_edges = {i: set() for i in range(len(patch.points))}

    for f in patch.faces:
        nf = len(f)
        for i in range(nf):
            a, b = f[i], f[(i + 1) % nf]
            key = (a, b) if a < b else (b, a)
            if key not in edge_counts:
                edge_lengths.append(_v2_len(_v2_sub(patch.points[b], patch.points[a])))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            vert_edges[a].add(b)
            vert_edges[b].add(a)

    boundary_edges = sum(1 for c in edge_counts.values() if c == 1)
    manifold_edges = sum(1 for c in edge_counts.values() if c == 2)
    non_manifold_edges = sum(1 for c in edge_counts.values() if c > 2)
    t_junctions = (
        abs(boundary_edges - expected_boundary_edges)
        if expected_boundary_edges is not None
        else 0
    )

    interior_poles = {"3": 0, "4": 0, "5": 0, "6+": 0}
    for vi, nbs in vert_edges.items():
        if vi in patch.pinned or not nbs:
            continue
        deg = len(nbs)
        if deg == 3:
            interior_poles["3"] += 1
        elif deg == 4:
            interior_poles["4"] += 1
        elif deg == 5:
            interior_poles["5"] += 1
        elif deg >= 6:
            interior_poles["6+"] += 1

    aspects = []
    min_ang_global = 180.0
    min_area = float("inf")
    non_convex = 0

    for f in patch.faces:
        if len(f) == 4:
            p0, p1, p2, p3 = (
                patch.points[f[0]], patch.points[f[1]],
                patch.points[f[2]], patch.points[f[3]],
            )
            aspects.append(quad_aspect_ratio_2d(p0, p1, p2, p3))
            ang = quad_min_angle_deg_2d(p0, p1, p2, p3)
            if ang < min_ang_global:
                min_ang_global = ang
            area = abs(quad_signed_area_2d(p0, p1, p2, p3))
            if area < min_area:
                min_area = area
            if not quad_is_strictly_convex_2d(p0, p1, p2, p3):
                non_convex += 1
        else:
            area = abs(signed_area_2d([patch.points[i] for i in f]))
            if area < min_area:
                min_area = area

    mean_len = sum(edge_lengths) / len(edge_lengths) if edge_lengths else 0.0
    len_std = (
        math.sqrt(sum((l - mean_len) ** 2 for l in edge_lengths) / len(edge_lengths))
        if edge_lengths
        else 0.0
    )
    edge_len_cv = (len_std / mean_len) if mean_len > 1e-9 else 0.0

    return {
        "verts": len(patch.points),
        "edges": len(edge_counts),
        "quads": n_quads,
        "tris": n_tris,
        "ngons": n_ngons,
        "quad_ratio": round(n_quads / total_faces, 3) if total_faces else 0.0,
        "boundary_edges": boundary_edges,
        "manifold_edges": manifold_edges,
        "non_manifold_edges": non_manifold_edges,
        "t_junctions": t_junctions,
        "interior_poles": interior_poles,
        "mean_quad_aspect": round(sum(aspects) / len(aspects), 3) if aspects else 0.0,
        "max_quad_aspect": round(max(aspects), 3) if aspects else 0.0,
        "min_quad_angle": round(min_ang_global, 1) if aspects else 0.0,
        "min_face_area": round(min_area, 5) if min_area < float("inf") else 0.0,
        "edge_len_cv": round(edge_len_cv, 3),
        "non_convex_quads": non_convex,
    }


def _score_candidate(quality, fully_solved):
    """
    Computes a composite quality score (higher is better) for strategy selection.
    Hard-rejects invalid / non-manifold / non-convex / T-junction candidates.
    Returns (is_acceptable, score, rejection_reason).
    """
    if quality["non_manifold_edges"] > 0:
        return False, -1e9, f"non_manifold_edges={quality['non_manifold_edges']}"
    if quality["t_junctions"] > 0:
        return False, -1e9, f"t_junctions={quality['t_junctions']}"
    if quality["non_convex_quads"] > 0:
        return False, -1e9, f"non_convex_quads={quality['non_convex_quads']}"
    if quality["quads"] + quality["tris"] + quality["ngons"] == 0:
        return False, -1e9, "empty_mesh"
    if quality["min_face_area"] <= 1e-7:
        return False, -1e9, "degenerate_zero_area_face"

    score = 0.0
    score += 100.0 if fully_solved else 0.0
    score += 60.0 * quality["quad_ratio"]
    score -= 4.0 * quality["tris"]
    score -= 12.0 * quality["ngons"]
    score -= 10.0 * quality["interior_poles"]["6+"]
    score -= 3.5 * quality["mean_quad_aspect"]
    score -= 0.4 * min(quality["max_quad_aspect"], 30.0)
    score -= 8.0 * quality["edge_len_cv"]
    return True, score, ""


# ---------------------------------------------------------------------------
# Strategy Builders & Adaptive Strategy Selector
# ---------------------------------------------------------------------------

def _build_adaptive_collars(patch, outer_pts, holes_pts, holes_idx, collar_width, collar_rings):
    """
    Builds per-vertex local-clearance adaptive supporting collars around every
    hole (handling off-center, closely spaced, and multi-hole geometries cleanly).
    Returns list of outer collar ring index lists (one per hole).
    """
    active_rings = []
    for h_i, (h_pts, h_idx) in enumerate(zip(holes_pts, holes_idx)):
        others = [holes_pts[j] for j in range(len(holes_pts)) if j != h_i]
        per_v_clear = compute_per_vertex_clearance_2d(h_pts, outer_pts, others)
        if not per_v_clear or min(per_v_clear) < 0.08:
            active_rings.append(h_idx)
            continue

        # Local per-vertex step capped at 35% of local clearance (so two neighboring
        # holes' collars each take at most 35% of the gap -> guaranteed >= 30% gap left!)
        n_rings = max(1, collar_rings)
        per_v_step = [min(collar_width, 0.35 * c / n_rings) for c in per_v_clear]
        if max(per_v_step) <= 0.04:
            active_rings.append(h_idx)
            continue

        curr_ring = h_idx
        for r_i in range(1, n_rings + 1):
            dists = [d * r_i for d in per_v_step]
            off_pts = compute_adaptive_offset_loop_2d(h_pts, dists, outer_pts=outer_pts)
            next_ring = [patch.add_point(p, pin=False) for p in off_pts]
            nr = len(curr_ring)
            for i in range(nr):
                i_next = (i + 1) % nr
                patch.add_face((curr_ring[i], curr_ring[i_next], next_ring[i_next], next_ring[i]))
            curr_ring = next_ring

        active_rings.append(curr_ring)
    return active_rings


def _strategy_collar_stepdown_m_bridge(outer_pts, holes_pts, collar_width, collar_rings, relax_iters):
    """
    Strategy 1: Adaptive local-clearance collar + curvature-aware 3-to-1
    step-downs + generalized M-sector bridge + adaptive relaxation.
    """
    patch = PlanarPatch2D()
    outer_idx = [patch.add_point(p, pin=True) for p in outer_pts]
    holes_idx = [[patch.add_point(p, pin=True) for p in h] for h in holes_pts]

    active_rings = _build_adaptive_collars(
        patch, outer_pts, holes_pts, holes_idx, collar_width, collar_rings
    )

    n_outer = len(outer_pts)
    new_rings = []
    for h_i, curr_ring in enumerate(active_rings):
        others = [holes_pts[j] for j in range(len(holes_pts)) if j != h_i]
        cur = len(curr_ring)
        ideal_stop = (3 * n_outer) if (len(holes_pts) == 1 and n_outer <= 6) else max(8, n_outer)
        step_count = 0
        while cur > ideal_stop and cur >= 10 and step_count < 3:
            need_odd = ((cur - ideal_stop) % 2 == 1)
            n_avail = cur - (2 if need_odd else 0)
            max_k_step = (n_avail // 4) if n_avail >= 8 else (n_avail // 3)
            max_drop = 2 * max_k_step + (1 if need_odd else 0)
            nxt = max(ideal_stop, cur - max_drop)
            if nxt >= cur or nxt < 8:
                break

            curr_pts = [patch.points[vi] for vi in curr_ring]
            per_v_clear = compute_per_vertex_clearance_2d(curr_pts, outer_pts, others)
            if not per_v_clear or min(per_v_clear) < 0.12:
                break
            per_v_step = [min(max(collar_width, 0.25 * c), 0.36 * c) for c in per_v_clear]
            off_pts = compute_adaptive_offset_loop_2d(curr_pts, per_v_step, outer_pts=outer_pts)
            curr_ring = build_closed_ring_stepdown(patch, curr_ring, off_pts, nxt)
            cur = len(curr_ring)
            step_count += 1
        new_rings.append(curr_ring)

    fully_solved = False
    if len(new_rings) == 1:
        fully_solved = bridge_ring_to_outer_polygon(patch, new_rings[0], outer_idx)

    if not fully_solved:
        fully_solved = partition_annulus_to_quads(patch, outer_idx, new_rings)

    adaptive_relax_planar_patch_2d(patch, max_iterations=max(6, relax_iters), damping=0.5)
    return patch, outer_idx, new_rings, fully_solved


def _strategy_direct_collar_m_bridge(outer_pts, holes_pts, collar_width, collar_rings, relax_iters):
    """
    Strategy 2: Adaptive local-clearance collar + direct generalized M-sector
    bridge (no intermediate closed-ring step-down; ideal for tight clearances,
    moderate vertex counts, or non-4-sided polygons).
    """
    patch = PlanarPatch2D()
    outer_idx = [patch.add_point(p, pin=True) for p in outer_pts]
    holes_idx = [[patch.add_point(p, pin=True) for p in h] for h in holes_pts]

    active_rings = _build_adaptive_collars(
        patch, outer_pts, holes_pts, holes_idx, collar_width, collar_rings
    )

    fully_solved = False
    if len(active_rings) == 1:
        fully_solved = bridge_ring_to_outer_polygon(patch, active_rings[0], outer_idx)

    if not fully_solved:
        fully_solved = partition_annulus_to_quads(patch, outer_idx, active_rings)

    adaptive_relax_planar_patch_2d(patch, max_iterations=max(6, relax_iters), damping=0.5)
    return patch, outer_idx, active_rings, fully_solved


def _strategy_multi_hole_collar_partition(outer_pts, holes_pts, collar_width, collar_rings, relax_iters):
    """
    Strategy 3: Adaptive local-clearance supporting collars around all holes +
    self-contained constrained triangulation & quality-weighted quad pairing
    across the shared multi-hole / concave region + adaptive relaxation.
    """
    patch = PlanarPatch2D()
    outer_idx = [patch.add_point(p, pin=True) for p in outer_pts]
    holes_idx = [[patch.add_point(p, pin=True) for p in h] for h in holes_pts]

    active_rings = _build_adaptive_collars(
        patch, outer_pts, holes_pts, holes_idx, collar_width, collar_rings
    )
    fully_solved = partition_annulus_to_quads(patch, outer_idx, active_rings)
    adaptive_relax_planar_patch_2d(patch, max_iterations=max(6, relax_iters), damping=0.5)
    return patch, outer_idx, active_rings, fully_solved


def _strategy_direct_constrained_partition(outer_pts, holes_pts, relax_iters):
    """
    Strategy 4 (tight-clearance / concave fallback): Directly partitions the
    planar region without collars using constrained ear-clipping + quality-
    weighted quad pairing + relaxation.
    """
    patch = PlanarPatch2D()
    outer_idx = [patch.add_point(p, pin=True) for p in outer_pts]
    holes_idx = [[patch.add_point(p, pin=True) for p in h] for h in holes_pts]

    fully_solved = partition_annulus_to_quads(patch, outer_idx, holes_idx)
    adaptive_relax_planar_patch_2d(patch, max_iterations=max(4, relax_iters), damping=0.5)
    return patch, outer_idx, holes_idx, fully_solved


def select_and_build_planar_topology(
    outer_pts,
    holes_pts,
    collar_width=2.0,
    collar_rings=1,
    enable_stepdown=True,
    relax_iters=8,
):
    """
    Master Adaptive Topology Planner:
      1. Analyzes geometry (`analyze_planar_geometry`).
      2. Selects and orders candidate strategies based on geometric profile.
      3. Evaluates every candidate against measurable topology quality criteria.
      4. Picks the highest-scoring valid plan and records full decision traces.
    """
    profile = analyze_planar_geometry(outer_pts, holes_pts)
    expected_b = profile.total_boundary_edges

    # Order candidate strategies intelligently based on analyzed geometry
    candidates = []
    if profile.hole_count == 1 and not profile.has_narrow_bottleneck:
        if enable_stepdown and profile.hole_counts[0] >= 10:
            candidates.append(("collar_stepdown_m_bridge", _strategy_collar_stepdown_m_bridge))
        candidates.append(("direct_collar_m_bridge", _strategy_direct_collar_m_bridge))
        candidates.append(("multi_hole_collar_partition", _strategy_multi_hole_collar_partition))
    elif profile.hole_count >= 2:
        candidates.append(("multi_hole_collar_partition", _strategy_multi_hole_collar_partition))
    else:
        candidates.append(("direct_collar_m_bridge", _strategy_direct_collar_m_bridge))
        candidates.append(("multi_hole_collar_partition", _strategy_multi_hole_collar_partition))

    candidates.append(("direct_constrained_partition", None))

    attempted = []
    rejections = {}
    best_result = None
    best_score = -1e18

    for name, fn in candidates:
        attempted.append(name)
        try:
            if fn is None:
                patch, o_idx, r_rings, solved = _strategy_direct_constrained_partition(
                    outer_pts, holes_pts, relax_iters
                )
            else:
                patch, o_idx, r_rings, solved = fn(
                    outer_pts, holes_pts, collar_width, collar_rings, relax_iters
                )
        except Exception as exc:
            rejections[name] = f"exception:{exc}"
            continue

        q = evaluate_patch_quality(patch, expected_boundary_edges=expected_b)
        ok, score, reason = _score_candidate(q, solved)
        if not ok:
            rejections[name] = reason
            continue

        if score > best_score:
            best_score = score
            best_result = (name, patch, o_idx, r_rings, solved, q)

        # Early accept if we found an excellent pure-quad or near-pure-quad solution
        if solved and q["quad_ratio"] >= 0.94 and q["mean_quad_aspect"] <= 3.2 and q["interior_poles"]["6+"] == 0:
            break

    if best_result is None:
        # Emergency fallback (should almost never trigger)
        patch, o_idx, r_rings, solved = _strategy_direct_constrained_partition(
            outer_pts, holes_pts, relax_iters
        )
        q = evaluate_patch_quality(patch, expected_boundary_edges=expected_b)
        return TopologyPlanResult(
            patch=patch,
            outer_idx=o_idx,
            remaining_inner_rings=r_rings,
            fully_solved=solved,
            strategy_selected="direct_constrained_partition_emergency",
            strategies_attempted=attempted,
            rejection_reasons=rejections,
            quality=q,
            profile=profile,
        )

    sel_name, patch, o_idx, r_rings, solved, q = best_result
    return TopologyPlanResult(
        patch=patch,
        outer_idx=o_idx,
        remaining_inner_rings=r_rings,
        fully_solved=solved,
        strategy_selected=sel_name,
        strategies_attempted=attempted,
        rejection_reasons=rejections,
        quality=q,
        profile=profile,
    )


def plan_interior_extrusion_patch(
    outer_pts,
    holes_pts,
    collar_width=2.0,
    collar_rings=1,
    enable_stepdown=True,
    relax_iters=8,
):
    """Backward-compatible wrapper returning (patch, outer_idx, rings, fully_solved)."""
    res = select_and_build_planar_topology(
        outer_pts,
        holes_pts,
        collar_width=collar_width,
        collar_rings=collar_rings,
        enable_stepdown=enable_stepdown,
        relax_iters=relax_iters,
    )
    return res.patch, res.outer_idx, res.remaining_inner_rings, res.fully_solved


# ---------------------------------------------------------------------------
# Boundary-Touching Dense Extrusion Planner (e.g. 2|11|2|2)
# ---------------------------------------------------------------------------

def plan_dense_boundary_flat_patch(side_pts_list, relax_iters=8):
    """
    Plans a watertight, T-junction-free planar quad transition for a 4-sided
    flat face where one side is dense (N edges) and the opposite side is sparse
    (M edges, typically 1), with unsplit left/right edges (1 edge each).
    """
    if len(side_pts_list) != 4:
        return None

    lens = [len(s) - 1 for s in side_pts_list]
    rot = -1
    for r in range(4):
        e_bot = lens[r]
        e_rgt = lens[(r + 1) % 4]
        e_top = lens[(r + 2) % 4]
        e_lft = lens[(r + 3) % 4]
        if e_bot >= e_top + 2 and e_rgt == 1 and e_lft == 1:
            rot = r
            break

    if rot < 0:
        return None

    s_bot = list(side_pts_list[rot])
    s_top = list(reversed(side_pts_list[(rot + 2) % 4]))
    n_dense = len(s_bot) - 1
    n_sparse = len(s_top) - 1

    patch = PlanarPatch2D()
    bot_idx = [patch.add_point(p, pin=True) for p in s_bot]
    top_idx = [patch.add_point(p, pin=True) for p in s_top]

    if (n_dense - n_sparse) % 2 == 0 and (n_dense - n_sparse) <= 2 * (n_dense // 3):
        build_open_strip_stepdown(patch, bot_idx, top_idx, n_sparse, next_is_pinned=True)
        adaptive_relax_planar_patch_2d(patch, max_iterations=max(6, relax_iters), damping=0.5)
        return patch

    curr_row = bot_idx
    depth = 0
    max_depth = 5

    while len(curr_row) - 1 > n_sparse and depth < max_depth:
        n_cur = len(curr_row) - 1
        if (n_cur - n_sparse) % 2 == 0 and (n_cur - n_sparse) <= 2 * (n_cur // 3):
            build_open_strip_stepdown(patch, curr_row, top_idx, n_sparse, next_is_pinned=True)
            curr_row = top_idx
            break

        if n_cur == n_sparse + 1:
            mid = n_sparse // 2
            for i in range(mid):
                patch.add_face((curr_row[i], curr_row[i + 1], top_idx[i + 1], top_idx[i]))
            patch.add_face((curr_row[mid], curr_row[mid + 1], top_idx[mid]))
            for i in range(mid, n_sparse):
                patch.add_face((curr_row[i + 1], curr_row[i + 2], top_idx[i + 1], top_idx[i]))
            curr_row = top_idx
            break

        depth += 1
        frac = min(0.68, 0.28 + 0.20 * (depth - 1))
        inner_chain = curr_row[1:-1]
        n_mid = len(inner_chain) - 1
        if n_mid < 1:
            return None

        max_drop = 2 * (n_mid // 3)
        target_mid = max(n_sparse, n_mid - max_drop)
        if (n_mid - target_mid) % 2 != 0:
            target_mid = max(1, target_mid - 1) if target_mid > 1 else target_mid + 1

        p_t0 = patch.points[top_idx[0]]
        p_t1 = patch.points[top_idx[-1]]
        row_pts = [
            _v2_lerp(patch.points[inner_chain[i]], _v2_lerp(p_t0, p_t1, (i + 1) / n_cur), frac)
            for i in range(n_mid + 1)
        ]

        next_mid_row = build_open_strip_stepdown(
            patch, inner_chain, row_pts, target_mid, next_is_pinned=False
        )
        patch.add_face((curr_row[0], curr_row[1], next_mid_row[0], top_idx[0]))
        patch.add_face((curr_row[-2], curr_row[-1], top_idx[-1], next_mid_row[-1]))
        curr_row = next_mid_row

    if curr_row != top_idx:
        n_cur = len(curr_row) - 1
        if n_cur == n_sparse:
            for i in range(n_sparse):
                patch.add_face((curr_row[i], curr_row[i + 1], top_idx[i + 1], top_idx[i]))
        else:
            return None

    adaptive_relax_planar_patch_2d(patch, max_iterations=max(6, relax_iters), damping=0.5)
    return patch



# ---------------------------------------------------------------------------
# Stage 6: Structured Quad-Core + Narrow Border Paving (Planar & Metric-UV)
# ---------------------------------------------------------------------------

def _delaunay_flip_border_tris_2d(pts, tris, fixed_edges, max_passes=12):
    """
    Multi-pass Delaunay edge-flipping on a 2D triangle list `tris`, strictly
    preserving all edges in `fixed_edges` (both CAD boundaries and quad-core
    boundary edges). Also eliminates zero-area collinear boundary slivers.
    """
    tris = list(tris)
    if len(tris) < 2:
        return tris

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    domain_area = max((max(xs) - min(xs)) * (max(ys) - min(ys)), 1e-6)
    sliver_tol = 1e-7 * domain_area

    for _ in range(max_passes):
        edge_map = {}
        for ti, (a, b, c) in enumerate(tris):
            for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                k = (u, v) if u < v else (v, u)
                edge_map.setdefault(k, []).append((ti, opp))

        flipped = set()
        any_flipped = False
        for (u, v), adj in list(edge_map.items()):
            if len(adj) != 2 or (u, v) in fixed_edges:
                continue
            (t1, o1), (t2, o2) = adj
            if t1 in flipped or t2 in flipped or o1 == o2:
                continue

            pu, pv, po1, po2 = pts[u], pts[v], pts[o1], pts[o2]
            a1 = abs(tri_signed_area_2d(pu, pv, po1))
            a2 = abs(tri_signed_area_2d(pu, pv, po2))
            do_flip = False
            if (a1 < sliver_tol and a2 >= sliver_tol) or (a2 < sliver_tol and a1 >= sliver_tol):
                na1 = abs(tri_signed_area_2d(po1, po2, pu))
                na2 = abs(tri_signed_area_2d(po1, po2, pv))
                if na1 > sliver_tol and na2 > sliver_tol:
                    do_flip = True
            elif quad_is_strictly_convex_2d(pu, po1, pv, po2):
                d_old = _v2_len_sq(_v2_sub(pu, pv))
                d_new = _v2_len_sq(_v2_sub(po1, po2))
                if d_new < 0.94 * d_old:
                    do_flip = True

            if do_flip:
                t1_new = (o1, o2, u) if tri_signed_area_2d(po1, po2, pu) >= 0.0 else (o2, o1, u)
                t2_new = (o2, o1, v) if tri_signed_area_2d(po2, po1, pv) >= 0.0 else (o1, o2, v)
                tris[t1] = t1_new
                tris[t2] = t2_new
                flipped.add(t1)
                flipped.add(t2)
                any_flipped = True
        if not any_flipped:
            break

    return tris


def build_quad_core_patch_2d(
    outer_pts,
    holes_pts=(),
    cell_size_u=None,
    cell_size_v=None,
    align_to_longest_edge=False,
    relax_iters=6,
    max_grid_cells=20,
):
    """
    Structured Quad-Core + Narrow Border Paving for arbitrary trimmed 2D domains
    (used for BOTH multi-edge planar CAD faces and physical-metric curved UV faces).

    Eliminates ear-clipping radial fans, stretched cross-domain diagonals, and
    irregular density by:
      1. Emitting a regular, orthogonal, valence-4 quad grid strictly inside the
         trimmed domain (aligned to CAD U/V curvature or longest straight edge).
      2. Extracting simple, pinch-free quad-core boundary loop(s).
      3. Triangulating ONLY the narrow 1-cell border strip(s) between the CAD
         boundary and the quad-core perimeter, running isotropic Delaunay flips,
         and pairing border triangles into quads.
      4. Running constrained Laplacian relaxation on interior vertices (with all
         CAD boundary vertices pinned) so edge lengths blend smoothly.

    Returns `(patch, outer_idx, hole_indices_list)` or `None` if no interior
    quad-core cell fits cleanly inside the domain.
    """
    if len(outer_pts) < 3 or abs(signed_area_2d(outer_pts)) < 1e-8:
        return None

    origin = (0.0, 0.0)
    cos_a, sin_a = 1.0, 0.0
    if align_to_longest_edge:
        no = len(outer_pts)
        best_len_sq = -1.0
        best_dir = (1.0, 0.0)
        for i in range(no):
            d = _v2_sub(outer_pts[(i + 1) % no], outer_pts[i])
            lsq = _v2_len_sq(d)
            if lsq > best_len_sq:
                best_len_sq = lsq
                best_dir = d
        if best_len_sq > 1e-10:
            l = math.sqrt(best_len_sq)
            cos_a, sin_a = best_dir[0] / l, best_dir[1] / l
            origin = _polygon_centroid_2d(outer_pts)

    def _to_local(p):
        dx = p[0] - origin[0]
        dy = p[1] - origin[1]
        return (dx * cos_a + dy * sin_a, -dx * sin_a + dy * cos_a)

    def _to_world(p):
        return (
            origin[0] + p[0] * cos_a - p[1] * sin_a,
            origin[1] + p[0] * sin_a + p[1] * cos_a,
        )

    outer_loc = [_to_local(p) for p in outer_pts]
    holes_loc = [[_to_local(p) for p in h] for h in holes_pts if len(h) >= 3]

    xs = [p[0] for p in outer_loc]
    ys = [p[1] for p in outer_loc]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span_x = x_max - x_min
    span_y = y_max - y_min
    if span_x < 1e-6 or span_y < 1e-6:
        return None

    edge_lens = []
    for loop in [outer_loc] + holes_loc:
        nl = len(loop)
        for i in range(nl):
            l = _v2_len(_v2_sub(loop[(i + 1) % nl], loop[i]))
            if l > 1e-6:
                edge_lens.append(l)
    edge_lens.sort()
    h_med = edge_lens[len(edge_lens) // 2] if edge_lens else (0.15 * min(span_x, span_y))

    hu = float(cell_size_u) if (cell_size_u is not None and cell_size_u > 1e-6) else h_med
    hv = float(cell_size_v) if (cell_size_v is not None and cell_size_v > 1e-6) else h_med

    nx = max(3, min(max_grid_cells, int(round(span_x / max(hu, 1e-6)))))
    ny = max(3, min(max_grid_cells, int(round(span_y / max(hv, 1e-6)))))
    hu = span_x / nx
    hv = span_y / ny
    margin = 0.36 * min(hu, hv)

    all_loops = [outer_loc] + holes_loc

    def _pt_clear(pt):
        if not point_in_polygon_2d(pt, outer_loc):
            return False
        for h in holes_loc:
            if point_in_polygon_2d(pt, h):
                return False
        for loop in all_loops:
            nl = len(loop)
            for k in range(nl):
                if point_to_segment_dist_2d(pt, loop[k], loop[(k + 1) % nl]) < margin:
                    return False
        return True

    def _seg_clear(a, b):
        for loop in all_loops:
            nl = len(loop)
            for k in range(nl):
                if segments_properly_intersect_2d(a, b, loop[k], loop[(k + 1) % nl]):
                    return False
        return True

    node_pos = {}
    node_ok = {}
    for j in range(ny + 1):
        yv = y_min + hv * j
        for i in range(nx + 1):
            xv = x_min + hu * i
            p = (xv, yv)
            node_pos[(i, j)] = p
            node_ok[(i, j)] = _pt_clear(p)

    active_cells = set()
    for j in range(ny):
        for i in range(nx):
            c00, c10, c11, c01 = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
            if not (node_ok[c00] and node_ok[c10] and node_ok[c11] and node_ok[c01]):
                continue
            p00, p10, p11, p01 = node_pos[c00], node_pos[c10], node_pos[c11], node_pos[c01]
            mid = (0.25 * (p00[0] + p10[0] + p11[0] + p01[0]), 0.25 * (p00[1] + p10[1] + p11[1] + p01[1]))
            if not point_in_polygon_2d(mid, outer_loc):
                continue
            if any(point_in_polygon_2d(mid, h) for h in holes_loc):
                continue
            if not (_seg_clear(p00, p10) and _seg_clear(p10, p11) and _seg_clear(p11, p01) and _seg_clear(p01, p00)):
                continue
            active_cells.add((i, j))

    if not active_cells:
        return None

    def _boundary_directed_edges(cells):
        directed = set()
        for (i, j) in cells:
            for a, b in (
                ((i, j), (i + 1, j)),
                ((i + 1, j), (i + 1, j + 1)),
                ((i + 1, j + 1), (i, j + 1)),
                ((i, j + 1), (i, j)),
            ):
                if (b, a) in directed:
                    directed.remove((b, a))
                else:
                    directed.add((a, b))
        return directed

    for _ in range(16):
        b_edges = _boundary_directed_edges(active_cells)
        out_deg = {}
        for a, _b in b_edges:
            out_deg[a] = out_deg.get(a, 0) + 1
        pinch_nodes = {n for n, d in out_deg.items() if d != 1}
        if not pinch_nodes:
            break
        to_drop = set()
        for pn in pinch_nodes:
            pi, pj = pn
            cands = [
                c for c in ((pi, pj), (pi - 1, pj), (pi, pj - 1), (pi - 1, pj - 1))
                if c in active_cells
            ]
            if cands:
                cands.sort(key=lambda c: sum(
                    1 for nb in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1))
                    if nb in active_cells
                ))
                to_drop.add(cands[0])
        if not to_drop:
            break
        active_cells -= to_drop
        if not active_cells:
            return None

    b_edges = _boundary_directed_edges(active_cells)
    if not b_edges:
        return None

    next_map = {a: b for a, b in b_edges}
    visited_nodes = set()
    core_loops_grid = []
    for start in next_map:
        if start in visited_nodes:
            continue
        loop = []
        cur = start
        while cur not in visited_nodes:
            visited_nodes.add(cur)
            loop.append(cur)
            cur = next_map.get(cur)
            if cur is None:
                return None
        if cur != start or len(loop) < 4:
            return None
        core_loops_grid.append(loop)

    patch = PlanarPatch2D()
    outer_idx = [patch.add_point(p, pin=True) for p in outer_loc]
    hole_indices_list = []
    for h_loc in holes_loc:
        hole_indices_list.append([patch.add_point(p, pin=True) for p in h_loc])

    grid_to_idx = {}
    for (i, j) in sorted(active_cells):
        corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        idxs = []
        for c in corners:
            if c not in grid_to_idx:
                grid_to_idx[c] = patch.add_point(node_pos[c], pin=False)
            idxs.append(grid_to_idx[c])
        patch.add_face(tuple(idxs))

    core_island_loops = []
    core_cavity_loops = []
    for gloop in core_loops_grid:
        idx_loop = [grid_to_idx[c] for c in gloop]
        area = signed_area_2d([patch.points[idx] for idx in idx_loop])
        if area > 0.0:
            core_island_loops.append(idx_loop)
        else:
            core_cavity_loops.append(idx_loop)

    cavity_holes_map = {ci: [] for ci in range(len(core_cavity_loops))}
    outer_border_holes = list(core_island_loops)
    for h_idx in hole_indices_list:
        h_pt = patch.points[h_idx[0]]
        assigned = False
        for ci, cav in enumerate(core_cavity_loops):
            cav_pts = [patch.points[idx] for idx in cav]
            if point_in_polygon_2d(h_pt, cav_pts):
                cavity_holes_map[ci].append(h_idx)
                assigned = True
                break
        if not assigned:
            outer_border_holes.append(h_idx)

    regions = [(outer_idx, outer_border_holes)]
    for ci, cav in enumerate(core_cavity_loops):
        regions.append((list(reversed(cav)), cavity_holes_map[ci]))

    fixed_edges = set()
    for loop in [outer_idx] + hole_indices_list + core_island_loops + core_cavity_loops:
        nl = len(loop)
        for k in range(nl):
            a, b = loop[k], loop[(k + 1) % nl]
            fixed_edges.add((a, b) if a < b else (b, a))

    for reg_outer, reg_holes in regions:
        if reg_holes:
            merged_cycle = _merge_holes_into_simple_polygon(patch.points, reg_outer, reg_holes)
            if not merged_cycle:
                return None
        else:
            merged_cycle = list(reg_outer)
            if signed_area_2d([patch.points[i] for i in merged_cycle]) < 0.0:
                merged_cycle.reverse()
        border_tris = _ear_clip_polygon_indices(patch.points, merged_cycle)
        if not border_tris:
            return None
        border_tris = _delaunay_flip_border_tris_2d(patch.points, border_tris, fixed_edges, max_passes=12)
        border_faces = pair_triangles_to_quads_2d(patch.points, border_tris)
        for bf in border_faces:
            patch.add_face(bf)

    # Strict pre-relaxation integrity gate: reject any crossing edges, T-junctions,
    # duplicate faces, or inverted elements before accepting!
    ok_pre, _ = validate_patch_topology_2d(patch)
    if not ok_pre:
        return None

    if relax_iters > 0:
        saved_pts = list(patch.points)
        adaptive_relax_planar_patch_2d(patch, max_iterations=relax_iters, damping=0.45)
        ok_post, _ = validate_patch_topology_2d(patch)
        if not ok_post:
            patch.points = saved_pts

    # Closed-loop singularity resolution & pinch-aware eased refinement
    # (no-op if patch is already clean; strictly gated by validate_patch_topology_2d)
    try:
        from . import refinement as _refinement
    except ImportError:
        import refinement as _refinement
    import sys as _sys
    _refinement.refine_patch_convergence_2d(
        patch, _sys.modules[__name__], max_iters=3, easing_mode="smootherstep"
    )

    if align_to_longest_edge:
        patch.points = [_to_world(p) for p in patch.points]

    return patch, outer_idx, hole_indices_list


def validate_patch_topology_2d(patch):
    """
    Strict 2D mesh-integrity gate for a `PlanarPatch2D`.
    Checks:
      1. No non-manifold edges (edge shared by > 2 faces).
      2. No duplicate/overlapping faces (same canonical vertex set).
      3. No degenerate or inverted faces (all areas > 1e-8, all quads convex).
      4. No proper edge-edge intersections between non-adjacent edges.
      5. No T-junctions (vertex lying strictly inside a non-incident edge).
    Returns `(is_valid: bool, issues: dict)`.
    """
    pts = patch.points
    faces = patch.faces
    if not faces:
        return False, {"reason": "empty"}

    edge_counts = {}
    seen_faces = set()
    dup_faces = 0
    bad_faces = 0

    for f in faces:
        nf = len(f)
        if nf < 3 or len(set(f)) != nf:
            bad_faces += 1
            continue
        fk = frozenset(f)
        if fk in seen_faces:
            dup_faces += 1
        else:
            seen_faces.add(fk)

        f_pts = [pts[i] for i in f]
        if signed_area_2d(f_pts) <= 1e-8:
            bad_faces += 1
        elif nf == 4 and not quad_is_strictly_convex_2d(f_pts[0], f_pts[1], f_pts[2], f_pts[3]):
            bad_faces += 1

        for k in range(nf):
            a, b = f[k], f[(k + 1) % nf]
            ek = (a, b) if a < b else (b, a)
            edge_counts[ek] = edge_counts.get(ek, 0) + 1

    non_man = sum(1 for c in edge_counts.values() if c > 2)
    # Sweep-and-prune 2D edge-edge intersection & T-junction checks
    edges = list(edge_counts.keys())
    used_verts = sorted({vi for a, b in edges for vi in (a, b)})
    xs_u = [pts[vi][0] for vi in used_verts]
    ys_u = [pts[vi][1] for vi in used_verts]
    ax = 0 if (max(xs_u) - min(xs_u)) >= (max(ys_u) - min(ys_u)) else 1
    ax1_i = 1 - ax

    edge_recs = []
    for a, b in edges:
        pa, pb = pts[a], pts[b]
        alo = pa[ax] if pa[ax] <= pb[ax] else pb[ax]
        ahi = pb[ax] if pa[ax] <= pb[ax] else pa[ax]
        blo = pa[ax1_i] if pa[ax1_i] <= pb[ax1_i] else pb[ax1_i]
        bhi = pb[ax1_i] if pa[ax1_i] <= pb[ax1_i] else pa[ax1_i]
        edge_recs.append((alo, ahi, blo, bhi, a, b))
    edge_recs.sort(key=lambda r: r[0])

    intersections = 0
    n_e = len(edge_recs)
    for i in range(n_e):
        ax0, ax1, ay0, ay1, a1, b1 = edge_recs[i]
        pa1, pb1 = pts[a1], pts[b1]
        for j in range(i + 1, n_e):
            bx0, bx1, by0, by1, a2, b2 = edge_recs[j]
            if bx0 > ax1:
                break
            if a1 == a2 or a1 == b2 or b1 == a2 or b1 == b2:
                continue
            if ay1 < by0 or by1 < ay0:
                continue
            if segments_properly_intersect_2d(pa1, pb1, pts[a2], pts[b2]):
                intersections += 1

    # T-junction check via bisect on sweep-axis-sorted used vertices
    sorted_v = sorted((pts[vi][ax], vi) for vi in used_verts)
    v_keys = [item[0] for item in sorted_v]
    n_v = len(sorted_v)

    t_juncs = 0
    for ax0, ax1, ay0, ay1, a, b in edge_recs:
        pa, pb = pts[a], pts[b]
        ab = _v2_sub(pb, pa)
        len_sq = _v2_len_sq(ab)
        if len_sq < 1e-10:
            continue
        elen = math.sqrt(len_sq)
        tol = max(1e-5, 1e-4 * elen)
        k = bisect.bisect_left(v_keys, ax0 - tol)
        end_k = ax1 + tol
        while k < n_v and v_keys[k] <= end_k:
            _, vi = sorted_v[k]
            k += 1
            if vi == a or vi == b:
                continue
            pv = pts[vi]
            if pv[ax1_i] < ay0 - tol or pv[ax1_i] > ay1 + tol:
                continue
            t = _v2_dot(_v2_sub(pv, pa), ab) / len_sq
            if 0.01 < t < 0.99:
                proj = (pa[0] + ab[0] * t, pa[1] + ab[1] * t)
                if _v2_len(_v2_sub(pv, proj)) < tol:
                    t_juncs += 1

    issues = {
        "non_manifold": non_man,
        "duplicate_faces": dup_faces,
        "bad_faces": bad_faces,
        "intersections": intersections,
        "t_junctions": t_juncs,
    }
    ok = (non_man == 0 and dup_faces == 0 and bad_faces == 0 and intersections == 0 and t_juncs == 0)
    return ok, issues
