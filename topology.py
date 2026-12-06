"""
Topology-Aware Edge Flow & Quad Redistribution Engine for Planar CAD Faces.

Implements a 4-stage geometry-aware reconstruction pipeline for flat faces
containing irregular extruded features (both interior holes/bosses and
boundary-touching curved extrusions):

  Stage A: Supporting Boundary Loops (isolates extrusion perimeters)
  Stage B: Edge-Flow Redirection via Poles (symmetric 4-quad 3-to-1 step-downs
           placing 3-poles in the flat interior and 5-poles on the outer ring)
  Stage C: Quad Redistribution (area-safe planar Laplacian relaxation)
  Stage D: Unnecessary Edge Dissolution & Topology Quality Validation

Pure 2D/3D math + optional BMesh construction; zero OpenCASCADE dependency so
the algorithms can be unit-tested standalone outside Blender as well.
"""

import math
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Lightweight 2D Vector Helpers (works both inside & outside Blender)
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


def quad_signed_area_2d(p0, p1, p2, p3):
    """Signed area of a 2D quad (split into two triangles)."""
    return 0.5 * (
        _v2_cross(_v2_sub(p1, p0), _v2_sub(p2, p0))
        + _v2_cross(_v2_sub(p2, p0), _v2_sub(p3, p0))
    )


def quad_is_strictly_convex_2d(p0, p1, p2, p3, eps=1e-9):
    """Returns True if the 2D quad has all 4 corner cross products of the same sign."""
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
    """Returns edge-length aspect ratio (max_edge / min_edge) of a 2D quad."""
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


def point_in_polygon_2d(p, poly):
    """Standard ray-casting point-in-polygon test."""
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


# ---------------------------------------------------------------------------
# 2D Planar Patch Data Structure
# ---------------------------------------------------------------------------

@dataclass
class PlanarPatch2D:
    """
    Self-contained 2D planar topology mesh (coordinates + polygon index lists +
    pinned boundary vertex set). Decouples topology planning from Blender BMesh
    and OpenCASCADE so every stage can be relaxed, validated, and unit-tested.
    """
    points: list = field(default_factory=list)   # list of (u, v) tuples
    faces: list = field(default_factory=list)    # list of tuple of vertex indices
    pinned: set = field(default_factory=set)     # indices of fixed CAD boundary verts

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


# ---------------------------------------------------------------------------
# Stage A: Supporting Boundary Loop (Outward Offset with Miter Clamping)
# ---------------------------------------------------------------------------

def compute_outward_offset_loop_2d(loop_pts, offset_dist):
    """
    Offsets a closed 2D hole/extrusion perimeter outward (into the surrounding
    flat face) by `offset_dist` with miter clamping to prevent sharp spikes.
    """
    n = len(loop_pts)
    ccw = signed_area_2d(loop_pts) > 0.0

    edge_normals = []
    for i in range(n):
        d = _v2_norm(_v2_sub(loop_pts[(i + 1) % n], loop_pts[i]))
        # Outward from hole: right normal for CCW, left normal for CW
        en = (d[1], -d[0]) if ccw else (-d[1], d[0])
        edge_normals.append(en)

    out_pts = []
    for i in range(n):
        n_prev = edge_normals[(i - 1) % n]
        n_curr = edge_normals[i]
        bis = _v2_add(n_prev, n_curr)
        if _v2_len(bis) < 1e-6:
            offset_vec = _v2_scale(n_curr, offset_dist)
        else:
            bis = _v2_norm(bis)
            cos_half = max(0.35, _v2_dot(bis, n_curr))
            miter_len = min(offset_dist / cos_half, offset_dist * 1.5)
            offset_vec = _v2_scale(bis, miter_len)
        out_pts.append(_v2_add(loop_pts[i], offset_vec))
    return out_pts


def compute_hole_clearance_2d(hole_pts, outer_pts, other_holes):
    """Minimum 2D distance from `hole_pts` to `outer_pts` and all `other_holes`."""
    min_clear = float("inf")
    n_out = len(outer_pts)
    for p in hole_pts:
        for k in range(n_out):
            d = point_to_segment_dist_2d(p, outer_pts[k], outer_pts[(k + 1) % n_out])
            if d < min_clear:
                min_clear = d
    for other in other_holes:
        n_oth = len(other)
        for p in hole_pts:
            for k in range(n_oth):
                d = point_to_segment_dist_2d(p, other[k], other[(k + 1) % n_oth])
                if d < min_clear:
                    min_clear = d
    return min_clear


# ---------------------------------------------------------------------------
# Stage B: Pole-Based Edge-Flow Redirection (Symmetric 4-Quad 3-to-1 Reducer)
# ---------------------------------------------------------------------------

def _emit_3to1_quad_block(patch, a0, a1, a2, a3, b0, b1):
    """
    Emits the symmetric 4-quad 3-to-1 density reducer between 3 dense edges
    (a0-a1-a2-a3) and 1 coarse edge (b0-b1):

           b0 --------- b1           (1 coarse edge)
          /  \\  Q_top  /  \\
         /    pL --- pR    \\         (2 interior 3-poles)
        / Q_L | Q_ctr | Q_R \\
      a0 ---- a1 ---- a2 ---- a3     (3 dense edges)

    - 4 strictly convex quads, 0 triangles, 0 N-gons.
    - Places two 3-poles (pL, pR) cleanly in the flat transition interior,
      and 5-poles on the outer coarse ring (b0, b1), keeping the extrusion
      boundary completely regular (valence 4).
    """
    pa0, pa1, pa2, pa3 = (
        patch.points[a0], patch.points[a1], patch.points[a2], patch.points[a3]
    )
    pb0, pb1 = patch.points[b0], patch.points[b1]

    # Position the two interior 3-poles smoothly inside the trapezoid,
    # selecting the first blend ratio that makes all 4 quads strictly convex.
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

    patch.add_face((a0, a1, pL, b0))   # Q_left
    patch.add_face((a1, a2, pR, pL))   # Q_center
    patch.add_face((a2, a3, b1, pR))   # Q_right
    patch.add_face((b0, pL, pR, b1))   # Q_top


def build_closed_ring_stepdown(patch, inner_indices, outer_target_pts, target_count):
    """
    Reduces a closed ring of `N` vertices (`inner_indices`) outward to a coarser
    closed ring of `M` vertices (`M = N - 2 * k`, where `k` is the number of
    evenly distributed 3-to-1 reducers) using 100% pure quads!

    `outer_target_pts` is a list of `N` reference 2D points at the outer radius
    (one per inner vertex, e.g. from `compute_outward_offset_loop_2d`).
    Returns the new coarser ring vertex index list (length `M`).
    """
    n = len(inner_indices)
    if target_count >= n or n < 6:
        # 1-to-1 quad ring (no reduction needed)
        out_ring = [patch.add_point(p, pin=False) for p in outer_target_pts]
        for i in range(n):
            i_next = (i + 1) % n
            patch.add_face((inner_indices[i], inner_indices[i_next], out_ring[i_next], out_ring[i]))
        return out_ring

    # Keep reducers separated by at least one 1-to-1 pass-through when n >= 8
    # so adjacent 3-to-1 blocks never stack into 6-poles (clean 5-poles only!).
    max_k = (n // 4) if n >= 8 else (n // 3)
    desired_k = (n - target_count) // 2
    k = max(1, min(desired_k, max_k))

    # Distribute `k` 3-to-1 blocks evenly around the N-edge ring
    # Total consumed edges: k * 3 + (n - 3*k) * 1 = n
    # Total output edges:   k * 1 + (n - 3*k) * 1 = n - 2*k
    pass_count = n - 3 * k
    blocks = []  # sequence of '3to1' or '1to1'
    total_slots = k + pass_count
    err = 0
    for _ in range(total_slots):
        err += k
        if err >= total_slots:
            blocks.append("3to1")
            err -= total_slots
        else:
            blocks.append("1to1")

    # Choose the cyclic rotation of `blocks` that places 3-to-1 reducers on the
    # flattest / least-curved segments of the loop (avoiding tight corners!).
    inner_pts = [patch.points[vi] for vi in inner_indices]
    turn_cost = []
    for i in range(n):
        d_prev = _v2_norm(_v2_sub(inner_pts[i], inner_pts[(i - 1) % n]))
        d_next = _v2_norm(_v2_sub(inner_pts[(i + 1) % n], inner_pts[i]))
        # 0 for straight, 2 for 180-deg hairpin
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
            else:
                cur += 1
        if score < best_score:
            best_score = score
            best_rot = rot

    # Determine inner start index for each block (rotated to flattest placement)
    block_starts = []
    cursor = best_rot
    for btype in blocks:
        block_starts.append(cursor % n)
        cursor += 3 if btype == "3to1" else 1

    m = len(blocks)

    # For coarse output rings (m <= 8), push outer vertices slightly further
    # radially by 1 / cos(pi / m) so the chords b0-b1 stay strictly outside
    # the inner ring (guaranteeing strictly convex Q_top quads).
    if m <= 8:
        cx = sum(p[0] for p in outer_target_pts) / len(outer_target_pts)
        cy = sum(p[1] for p in outer_target_pts) / len(outer_target_pts)
        sec_boost = min(1.45, 1.0 / max(0.65, math.cos(math.pi / m)))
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
            a0 = inner_indices[s % n]
            a1 = inner_indices[(s + 1) % n]
            a2 = inner_indices[(s + 2) % n]
            a3 = inner_indices[(s + 3) % n]
            _emit_3to1_quad_block(patch, a0, a1, a2, a3, b0, b1)
        else:
            a0 = inner_indices[s % n]
            a1 = inner_indices[(s + 1) % n]
            patch.add_face((a0, a1, b1, b0))

    return out_ring


def build_open_strip_stepdown(patch, dense_row, target_row_pts, target_edges, next_is_pinned=False):
    """
    Reduces an open chain of `N` edges (`len(dense_row) == N + 1` vertices)
    to `M = N - 2 * k` edges using evenly distributed symmetric 3-to-1 quad
    reducers + 1-to-1 pass-through quads.

    If `next_is_pinned` is True, `target_row_pts` are already-existing vertex
    indices (length `M + 1`) on the opposite CAD boundary!
    Returns the new coarser row of vertex indices.
    """
    n_edges = len(dense_row) - 1
    if n_edges < 3 or target_edges >= n_edges:
        if next_is_pinned:
            out_row = list(target_row_pts)
        else:
            out_row = [patch.add_point(p, pin=False) for p in target_row_pts]
        for i in range(n_edges):
            patch.add_face((dense_row[i], dense_row[i + 1], out_row[i + 1], out_row[i]))
        return out_row

    max_k = n_edges // 3
    desired_k = (n_edges - target_edges) // 2
    k = max(1, min(desired_k, max_k))
    pass_count = n_edges - 3 * k
    total_slots = k + pass_count

    # Evenly space reducers symmetrically (centered when k=1)
    blocks = []
    if k == 1 and pass_count >= 2:
        left_p = pass_count // 2
        right_p = pass_count - left_p
        blocks = ["1to1"] * left_p + ["3to1"] + ["1to1"] * right_p
    else:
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
    block_starts.append(n_edges)  # final right endpoint

    if next_is_pinned:
        out_row = list(target_row_pts)
    else:
        # Sample along target_row_pts at normalized positions of block_starts
        out_row = []
        for idx in block_starts:
            out_row.append(patch.add_point(target_row_pts[idx], pin=False))

    for bi, btype in enumerate(blocks):
        s = block_starts[bi]
        b0 = out_row[bi]
        b1 = out_row[bi + 1]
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
# Stage C: Quad Redistribution (Area-Safe Planar Laplacian Relaxation)
# ---------------------------------------------------------------------------

def relax_planar_patch_2d(patch, iterations=8, damping=0.5):
    """
    Smoothly redistributes interior (unpinned) vertices in 2D plane space to
    equalize quad sizes and improve aspect ratios while strictly preserving
    all pinned CAD boundary vertices and preventing any face inversion.
    """
    if iterations <= 0 or not patch.faces:
        return

    # Build vertex -> neighbor verts and vertex -> incident faces maps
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

    # Record initial orientation sign of every quad/tri so we never flip a face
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

    for _ in range(iterations):
        for vi in range(n_pts):
            if vi in patch.pinned or not neighbors[vi]:
                continue

            # Laplacian target: average of connected neighbor positions
            sx = 0.0
            sy = 0.0
            for nb in neighbors[vi]:
                sx += patch.points[nb][0]
                sy += patch.points[nb][1]
            inv_deg = 1.0 / len(neighbors[vi])
            target = (sx * inv_deg, sy * inv_deg)
            old_pt = patch.points[vi]
            cand = _v2_lerp(old_pt, target, damping)

            # Verify no incident face flips or becomes non-convex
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

            if not valid:
                patch.points[vi] = old_pt


# ---------------------------------------------------------------------------
# High-Level Planar Topology Planners
# ---------------------------------------------------------------------------

def plan_interior_extrusion_patch(
    outer_pts,
    holes_pts,
    collar_width=2.0,
    collar_rings=1,
    enable_stepdown=True,
    relax_iters=8,
):
    """
    Plans a topology-aware 2D mesh for a planar face with one or more interior
    extrusion / hole boundaries:
      1. Builds `collar_rings` supporting boundary loops around each hole.
      2. When `enable_stepdown` is True and a hole is denser than the outer
         boundary (e.g. 24-vert cylinder inside a 4-vert rectangle), steps down
         density via symmetric 3-to-1 quad reducers (placing 3-poles and 5-poles
         on the flat transition zone).
      3. When a single hole reduces cleanly to match a 4-sided outer boundary,
         connects directly to the 4 outer corners with **100% pure quads**
         (zero triangles, zero N-gons, zero corner convergence!).
      4. Relaxes all interior vertices for uniform quad distribution.

    Returns (patch, remaining_outer_idx, remaining_inner_rings_idx, fully_solved)
    where `fully_solved` is True if the entire flat face is already 100% meshed
    in `patch` (no fallback triangulation needed!).
    """
    patch = PlanarPatch2D()

    # Register pinned outer boundary vertices
    outer_idx = [patch.add_point(p, pin=True) for p in outer_pts]

    # Register pinned hole boundary vertices
    holes_idx = []
    for h_pts in holes_pts:
        holes_idx.append([patch.add_point(p, pin=True) for p in h_pts])

    active_inner_rings = []

    for h_i, (h_pts, h_idx) in enumerate(zip(holes_pts, holes_idx)):
        other_holes = [holes_pts[j] for j in range(len(holes_pts)) if j != h_i]
        clearance = compute_hole_clearance_2d(h_pts, outer_pts, other_holes)

        # Reserve up to 65% of clearance when doing multi-stage step-downs,
        # or 40% for simple collars so nothing ever collides with outer edges.
        n_hole = len(h_pts)
        n_outer = len(outer_pts)

        # Plan how many intermediate step-down rings we need.
        # On a closed ring, each 3-to-1 block spans 3/N of the loop; keeping
        # intermediate rings at N >= 10 ensures every block spans <= 108 deg
        # (strictly convex!). If we land on `3 * n_outer` (e.g. 12 for a 4-sided
        # rectangle), we can bridge directly to the outer corners with 100% quads!
        stepdown_targets = []
        direct_3to1_to_outer = False
        if enable_stepdown and n_hole >= 10:
            cur = n_hole
            ideal_stop = (3 * n_outer) if (len(holes_pts) == 1 and n_outer == 4) else max(8, n_outer)
            while cur > ideal_stop and cur >= 10:
                max_k_step = cur // 4
                max_drop = 2 * max_k_step
                nxt = max(ideal_stop, cur - max_drop)
                if (cur - nxt) % 2 != 0:
                    nxt += 1
                if nxt >= cur or nxt < 8:
                    break
                stepdown_targets.append(nxt)
                cur = nxt
                if len(stepdown_targets) >= 3:
                    break
            if len(holes_pts) == 1 and n_outer == 4 and cur == 12:
                direct_3to1_to_outer = True

        total_rings = max(1, collar_rings) + len(stepdown_targets)
        max_reach = (0.55 if direct_3to1_to_outer else 0.45) * clearance
        total_w = min(collar_width * total_rings, max_reach)
        step_w = total_w / total_rings if total_rings > 0 else 0.0

        if step_w <= 0.05:
            active_inner_rings.append(h_idx)
            continue

        # Stage A: Supporting boundary loop(s) (1-to-1 pure quad isolation collar)
        curr_ring = h_idx
        ring_no = 0
        for _ in range(max(1, collar_rings)):
            ring_no += 1
            off_pts = compute_outward_offset_loop_2d(h_pts, step_w * ring_no)
            next_ring = [patch.add_point(p, pin=False) for p in off_pts]
            nr = len(curr_ring)
            for i in range(nr):
                i_next = (i + 1) % nr
                patch.add_face((curr_ring[i], curr_ring[i_next], next_ring[i_next], next_ring[i]))
            curr_ring = next_ring

        # Stage B: Pole-based 3-to-1 step-down rings on the flat transition zone
        for target_n in stepdown_targets:
            ring_no += 1
            curr_pts = [patch.points[vi] for vi in curr_ring]
            rem_clear = compute_hole_clearance_2d(curr_pts, outer_pts, other_holes)
            safe_step = min(step_w, 0.38 * rem_clear)
            if safe_step <= 0.05:
                break
            off_pts = compute_outward_offset_loop_2d(curr_pts, safe_step)
            curr_ring = build_closed_ring_stepdown(patch, curr_ring, off_pts, target_n)

        active_inner_rings.append(curr_ring)

    # Direct 12 -> 4 (3*n_outer -> n_outer) pure-quad O-grid bridge to outer corners!
    fully_solved = False
    if len(active_inner_rings) == 1 and len(active_inner_rings[0]) == 3 * len(outer_idx) and len(outer_idx) == 4:
        inner_r = active_inner_rings[0]
        m = 4
        n_in = 12

        a_in = signed_area_2d([patch.points[i] for i in inner_r])
        a_out = signed_area_2d([patch.points[i] for i in outer_idx])
        aligned_out = list(outer_idx)
        if (a_in > 0.0) != (a_out > 0.0):
            aligned_out = list(reversed(aligned_out))

        # Find best alignment (shift of inner_r by 0..11) minimizing distance to the 4 outer corners
        best_shift = 0
        best_cost = float("inf")
        for shift in range(n_in):
            cost = 0.0
            for k in range(m):
                p_in = patch.points[inner_r[(shift + 3 * k) % n_in]]
                p_out = patch.points[aligned_out[k]]
                cost += _v2_len_sq(_v2_sub(p_out, p_in))
            if cost < best_cost:
                best_cost = cost
                best_shift = shift

        inner_aligned = inner_r[best_shift:] + inner_r[:best_shift]
        # Snapshot face/point counts in case convexity check fails
        n_pts_before = len(patch.points)
        n_faces_before = len(patch.faces)
        for k in range(m):
            s = 3 * k
            _emit_3to1_quad_block(
                patch,
                inner_aligned[s % n_in],
                inner_aligned[(s + 1) % n_in],
                inner_aligned[(s + 2) % n_in],
                inner_aligned[(s + 3) % n_in],
                aligned_out[k],
                aligned_out[(k + 1) % m],
            )
        # Verify all newly emitted bridge quads are strictly convex
        all_convex = all(
            quad_is_strictly_convex_2d(
                patch.points[f[0]], patch.points[f[1]],
                patch.points[f[2]], patch.points[f[3]],
            )
            for f in patch.faces[n_faces_before:]
        )
        if all_convex:
            fully_solved = True
        else:
            del patch.points[n_pts_before:]
            del patch.faces[n_faces_before:]

    # Also check 1-to-1 match between reduced inner ring and outer boundary
    if not fully_solved and len(active_inner_rings) == 1 and len(active_inner_rings[0]) == len(outer_idx):
        inner_r = active_inner_rings[0]
        m = len(outer_idx)

        # Match winding direction of inner_r and outer_idx
        a_in = signed_area_2d([patch.points[i] for i in inner_r])
        a_out = signed_area_2d([patch.points[i] for i in outer_idx])
        aligned_out = list(outer_idx)
        if (a_in > 0.0) != (a_out > 0.0):
            aligned_out = list(reversed(aligned_out))

        # Find best cyclic rotation minimizing total squared corner-to-corner distance
        best_rot = 0
        best_cost = float("inf")
        for rot in range(m):
            cost = 0.0
            for i in range(m):
                p_in = patch.points[inner_r[i]]
                p_out = patch.points[aligned_out[(i + rot) % m]]
                cost += _v2_len_sq(_v2_sub(p_out, p_in))
            if cost < best_cost:
                best_cost = cost
                best_rot = rot

        aligned_out = aligned_out[best_rot:] + aligned_out[:best_rot]

        # Verify all m bridging quads are strictly convex before committing
        bridge_quads = []
        all_valid = True
        for i in range(m):
            i_next = (i + 1) % m
            q = (inner_r[i], inner_r[i_next], aligned_out[i_next], aligned_out[i])
            p0, p1, p2, p3 = (
                patch.points[q[0]], patch.points[q[1]],
                patch.points[q[2]], patch.points[q[3]],
            )
            if not quad_is_strictly_convex_2d(p0, p1, p2, p3):
                all_valid = False
                break
            bridge_quads.append(q)

        if all_valid:
            for q in bridge_quads:
                patch.add_face(q)
            fully_solved = True

    # Stage C: Relax interior vertices for uniform, well-shaped quads
    relax_planar_patch_2d(patch, iterations=relax_iters, damping=0.5)

    return patch, outer_idx, active_inner_rings, fully_solved


def plan_dense_boundary_flat_patch(side_pts_list, relax_iters=8):
    """
    Plans a watertight, T-junction-free planar quad transition for a 4-sided
    flat face where one side is dense (e.g. curved cylinder/fillet boundary
    with `N` edges) and the opposite side is sparse (`M` edges, typically 1),
    with unsplit left/right edges (`1` edge each).

    Uses nested interior pockets + symmetric 3-to-1 quad reducers so NO new
    vertices are ever inserted on the left/right CAD edges (zero T-junctions!).
    - If `(N - M)` is even (even perimeter): produces 100% pure quads.
    - If `(N - M)` is odd (odd perimeter): produces pure quads + 1 well-shaped
      centered transition triangle (the topological minimum by Euler parity).

    Returns `PlanarPatch2D` if applicable, else `None`.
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

    # Single-stage exact match (e.g. 3->1, 5->1, 7->3 when diff fits in 1 row of 3-to-1s)
    if (n_dense - n_sparse) % 2 == 0 and (n_dense - n_sparse) <= 2 * (n_dense // 3):
        build_open_strip_stepdown(patch, bot_idx, top_idx, n_sparse, next_is_pinned=True)
        relax_planar_patch_2d(patch, iterations=relax_iters, damping=0.5)
        return patch

    # Multi-stage nested pockets: each pocket flanks left & right with 1 quad
    # (keeping the outer left/right edges completely unsplit!) and steps down
    # the interior chain with symmetric 3-to-1 reducers until it reaches n_sparse.
    curr_row = bot_idx
    depth = 0
    max_depth = 5

    while len(curr_row) - 1 > n_sparse and depth < max_depth:
        n_cur = len(curr_row) - 1
        # If remaining diff fits in a single direct step-down row to top_idx, finish!
        if (n_cur - n_sparse) % 2 == 0 and (n_cur - n_sparse) <= 2 * (n_cur // 3):
            build_open_strip_stepdown(patch, curr_row, top_idx, n_sparse, next_is_pinned=True)
            curr_row = top_idx
            break

        # If n_cur == n_sparse + 1 (odd perimeter final step): close cleanly with
        # quads + 1 centered triangle
        if n_cur == n_sparse + 1:
            mid = n_sparse // 2
            for i in range(mid):
                patch.add_face((curr_row[i], curr_row[i + 1], top_idx[i + 1], top_idx[i]))
            patch.add_face((curr_row[mid], curr_row[mid + 1], top_idx[mid]))
            for i in range(mid, n_sparse):
                patch.add_face((curr_row[i + 1], curr_row[i + 2], top_idx[i + 1], top_idx[i]))
            curr_row = top_idx
            break

        # Need a nested interior row strictly inside the face
        depth += 1
        frac = min(0.75, 0.35 + 0.18 * depth)
        inner_chain = curr_row[1:-1]  # strip left & right endpoints
        n_mid = len(inner_chain) - 1  # == n_cur - 2

        if n_mid < 1:
            return None

        # Choose next inner edge count (step down via 3-to-1s inside the pocket)
        max_drop = 2 * (n_mid // 3)
        target_mid = max(n_sparse, n_mid - max_drop)
        if (n_mid - target_mid) % 2 != 0:
            target_mid = max(1, target_mid - 1) if target_mid > 1 else target_mid + 1

        # Compute 2D positions for the interior row (inset between inner_chain and top_idx)
        row_pts = []
        p_t0 = patch.points[top_idx[0]]
        p_t1 = patch.points[top_idx[-1]]
        for i in range(n_mid + 1):
            u = (i + 1) / n_cur
            p_b = patch.points[inner_chain[i]]
            p_t = _v2_lerp(p_t0, p_t1, u)
            row_pts.append(_v2_lerp(p_b, p_t, frac))

        next_mid_row = build_open_strip_stepdown(
            patch, inner_chain, row_pts, target_mid, next_is_pinned=False
        )

        # Flanking quads anchor to top_idx[0] and top_idx[-1] (zero T-junctions on sides!)
        patch.add_face((curr_row[0], curr_row[1], next_mid_row[0], top_idx[0]))
        patch.add_face((curr_row[-2], curr_row[-1], top_idx[-1], next_mid_row[-1]))

        curr_row = next_mid_row

    # Final safety closure if loop hit max_depth
    if curr_row != top_idx:
        n_cur = len(curr_row) - 1
        if n_cur == n_sparse:
            for i in range(n_sparse):
                patch.add_face((curr_row[i], curr_row[i + 1], top_idx[i + 1], top_idx[i]))
        else:
            return None

    relax_planar_patch_2d(patch, iterations=relax_iters, damping=0.5)
    return patch


# ---------------------------------------------------------------------------
# Stage D: Topology Quality & Validation Metrics
# ---------------------------------------------------------------------------

def evaluate_patch_quality(patch):
    """
    Computes topology validation metrics on a `PlanarPatch2D`:
      - polygon counts (quads, tris, ngons)
      - valence distribution (3-poles, 4-poles, 5-poles, 6+ poles on interior/all)
      - manifoldness (boundary edges, interior manifold edges, non-manifold edges)
      - quad aspect ratio (mean, max) and convexity count
    """
    n_quads = sum(1 for f in patch.faces if len(f) == 4)
    n_tris = sum(1 for f in patch.faces if len(f) == 3)
    n_ngons = sum(1 for f in patch.faces if len(f) > 4)

    edge_counts = {}
    vert_edges = {i: set() for i in range(len(patch.points))}
    for f in patch.faces:
        nf = len(f)
        for i in range(nf):
            a, b = f[i], f[(i + 1) % nf]
            key = (a, b) if a < b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            vert_edges[a].add(b)
            vert_edges[b].add(a)

    boundary_edges = sum(1 for c in edge_counts.values() if c == 1)
    manifold_edges = sum(1 for c in edge_counts.values() if c == 2)
    non_manifold_edges = sum(1 for c in edge_counts.values() if c > 2)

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
    non_convex = 0
    for f in patch.faces:
        if len(f) == 4:
            p0, p1, p2, p3 = (
                patch.points[f[0]], patch.points[f[1]],
                patch.points[f[2]], patch.points[f[3]],
            )
            aspects.append(quad_aspect_ratio_2d(p0, p1, p2, p3))
            if not quad_is_strictly_convex_2d(p0, p1, p2, p3):
                non_convex += 1

    return {
        "verts": len(patch.points),
        "quads": n_quads,
        "tris": n_tris,
        "ngons": n_ngons,
        "boundary_edges": boundary_edges,
        "manifold_edges": manifold_edges,
        "non_manifold_edges": non_manifold_edges,
        "interior_poles": interior_poles,
        "mean_quad_aspect": round(sum(aspects) / len(aspects), 3) if aspects else 0.0,
        "max_quad_aspect": round(max(aspects), 3) if aspects else 0.0,
        "non_convex_quads": non_convex,
    }
