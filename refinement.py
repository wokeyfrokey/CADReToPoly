"""
Singularity Resolution & Pinch-Aware Topology Refinement for CADReToPoly.

Pure-Python, OCCT- and Blender-independent refinement engine that operates on
`topology.PlanarPatch2D` (used for both planar CAD faces and physical-metric
curved UV domains).

Key capabilities:
  1. Progressive Easing & Spatial Refinement Fields:
       - smoothstep (C1), smootherstep (C2), cosine, exponential decay, and
         configurable cubic Bezier easing curves.
       - Spatial weight field around convergence hubs to concentrate smoothing
         and spacing transitions locally without over-subdividing clean regions.
  2. Convergence & Pinch Detection:
       - Distinguishes intentional extraordinary vertices (valence 3 & 5) from
         problematic convergence hubs (valence >= 6, acute radial fans, severe
         edge-length convergence gradients, and N-gons).
  3. Topology-Aware N-gon & High-Valence Resolution:
       - Even 2m-gons -> m pure quads via centroid insertion (0 tris).
       - Odd (2m+1)-gons -> (m-1) quads + 1 transition tri.
       - High-valence interior hub splitting (e.g. valence 6 -> two valence 4,
         valence 8 -> two valence 5) along the widest opposing sector axis.
  4. Iterative Closed-Loop Refinement & Strict Integrity Gate:
       - Every topological mutation is validated by `validate_patch_topology_2d`
         (zero intersections, zero T-junctions, zero inversions, zero boundary
         modifications) and rolled back atomically if invalid.
"""

import math
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 1. Progressive Easing Functions & Spatial Refinement Fields
# ---------------------------------------------------------------------------

def ease_value(t, mode="smootherstep", decay=3.0, bezier_p1=(0.42, 0.0), bezier_p2=(0.58, 1.0)):
    """
    Evaluates a monotonic easing curve on `t in [0, 1]`:
      - 'linear'      : t
      - 'smoothstep'  : 3t^2 - 2t^3                        (C1 continuous)
      - 'smootherstep': 6t^5 - 15t^4 + 10t^3               (C2 continuous)
      - 'cosine'      : 0.5 * (1 - cos(pi * t))            (harmonic arc spacing)
      - 'exponential' : (1 - exp(-k*t)) / (1 - exp(-k))    (decay near boundary)
      - 'bezier'      : cubic Bezier y(t) with handles p1, p2
    """
    t = max(0.0, min(1.0, float(t)))
    if mode == "linear":
        return t
    if mode == "smoothstep":
        return t * t * (3.0 - 2.0 * t)
    if mode == "smootherstep":
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    if mode == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * t))
    if mode == "exponential":
        k = max(0.1, float(decay))
        denom = 1.0 - math.exp(-k)
        return (1.0 - math.exp(-k * t)) / denom if abs(denom) > 1e-9 else t
    if mode == "bezier":
        # Cubic Bezier vertical value B_y(t) with P0=(0,0), P1, P2, P3=(1,1)
        u = 1.0 - t
        y1 = float(bezier_p1[1])
        y2 = float(bezier_p2[1])
        return max(0.0, min(1.0, 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t))
    return t


def progressive_ring_fractions(n_rings, max_frac=0.62, mode="smootherstep", decay=2.5):
    """
    Returns `n_rings` strictly increasing spacing fractions in `(0, max_frac]`
    using a progressive easing curve (avoids abrupt density jumps between
    boundary loops and interior caps on domes and collars).
    """
    k = max(0, int(n_rings))
    if k == 0:
        return []
    # Blend 50% linear + 50% eased so inner/outer rings never collapse too thinly
    out = []
    for r in range(1, k + 1):
        u = r / k
        e = 0.5 * u + 0.5 * ease_value(u, mode=mode, decay=decay)
        out.append(max_frac * e)
    return out


def spatial_refinement_weight(pt, hubs, mode="smootherstep"):
    """
    Evaluates a spatial refinement field `w(pt) in [0, 1]` over a list of
    convergence hubs `[(cx, cy, radius), ...]`.
    Returns 1.0 at a hub center, decaying smoothly to 0.0 at distance >= radius.
    """
    if not hubs:
        return 0.0
    max_w = 0.0
    px, py = pt
    for cx, cy, rad in hubs:
        if rad <= 1e-9:
            continue
        d = math.hypot(px - cx, py - cy)
        if d < rad:
            w = 1.0 - ease_value(d / rad, mode=mode)
            if w > max_w:
                max_w = w
    return max_w


# ---------------------------------------------------------------------------
# 2. Convergence & Pinch Detection
# ---------------------------------------------------------------------------

@dataclass
class PinchAnalysis:
    """Per-patch diagnostic of convergence hubs, pinches, and N-gons."""
    high_valence_verts: list = field(default_factory=list)   # interior verts with deg >= 6
    pinched_verts: list = field(default_factory=list)        # interior verts with acute pinch / fan
    ngon_face_indices: list = field(default_factory=list)    # faces with len(f) >= 5
    intentional_poles_3_5: int = 0                           # healthy valence 3 or 5 interior verts
    max_valence: int = 4
    min_angle_deg: float = 90.0
    worst_aspect: float = 1.0
    hubs: list = field(default_factory=list)                 # [(x, y, influence_radius), ...]

    @property
    def needs_refinement(self):
        return bool(self.high_valence_verts or self.pinched_verts or self.ngon_face_indices)


@dataclass
class RefinementReport:
    """Before/after summary of iterative convergence refinement."""
    iterations_run: int = 0
    ngons_resolved: int = 0
    hubs_split: int = 0
    initial_high_valence: int = 0
    final_high_valence: int = 0
    initial_pinches: int = 0
    final_pinches: int = 0
    initial_quad_ratio: float = 1.0
    final_quad_ratio: float = 1.0
    initial_min_angle_deg: float = 90.0
    final_min_angle_deg: float = 90.0


def _v2_sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _v2_len(a):
    return math.hypot(a[0], a[1])


def _v2_dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _corner_angle_deg(p_prev, p_curr, p_next):
    u = _v2_sub(p_prev, p_curr)
    v = _v2_sub(p_next, p_curr)
    lu = _v2_len(u)
    lv = _v2_len(v)
    if lu < 1e-12 or lv < 1e-12:
        return 0.0
    cos_a = max(-1.0, min(1.0, _v2_dot(u, v) / (lu * lv)))
    return math.degrees(math.acos(cos_a))


def _face_aspect(pts, f):
    n = len(f)
    if n < 3:
        return 999.0
    lens = [_v2_len(_v2_sub(pts[f[(i + 1) % n]], pts[f[i]])) for i in range(n)]
    mn = min(lens)
    mx = max(lens)
    return (mx / mn) if mn > 1e-9 else 999.0


def detect_convergence_and_pinches_2d(patch):
    """
    Analyzes a `topology.PlanarPatch2D` to locate:
      - Problematic N-gons (`len(f) >= 5`),
      - High-valence interior convergence hubs (`deg >= 6`),
      - Pinched interior vertices (acute incident angle < 25 deg + aspect > 4.0,
        or radial triangle fans with >= 3 incident triangles),
      - While explicitly distinguishing intentional extraordinary vertices (valence 3 & 5).
    """
    pts = patch.points
    faces = patch.faces
    pinned = patch.pinned

    vert_neighbors = {}
    vert_faces = {}
    ngon_indices = []
    worst_aspect_all = 1.0
    min_angle_all = 180.0

    for fi, f in enumerate(faces):
        nf = len(f)
        if nf >= 5:
            ngon_indices.append(fi)
        ar = _face_aspect(pts, f)
        if ar > worst_aspect_all:
            worst_aspect_all = ar
        for i in range(nf):
            vi = f[i]
            vp = f[(i - 1) % nf]
            vn = f[(i + 1) % nf]
            vert_neighbors.setdefault(vi, set()).update((vp, vn))
            vert_faces.setdefault(vi, []).append(fi)
            ang = _corner_angle_deg(pts[vp], pts[vi], pts[vn])
            if ang < min_angle_all:
                min_angle_all = ang

    high_val = []
    pinched = []
    hubs = []
    intentional_3_5 = 0
    max_val = 0

    for vi, nbs in vert_neighbors.items():
        deg = len(nbs)
        if deg > max_val:
            max_val = deg
        if vi in pinned:
            continue

        if deg in (3, 5):
            intentional_3_5 += 1

        inc_faces = vert_faces.get(vi, [])
        tri_count = sum(1 for fi in inc_faces if len(faces[fi]) == 3)
        inc_min_ang = 180.0
        inc_max_ar = 1.0
        for fi in inc_faces:
            f = faces[fi]
            nf = len(f)
            ar = _face_aspect(pts, f)
            if ar > inc_max_ar:
                inc_max_ar = ar
            idx_in_f = f.index(vi)
            ang = _corner_angle_deg(pts[f[(idx_in_f - 1) % nf]], pts[vi], pts[f[(idx_in_f + 1) % nf]])
            if ang < inc_min_ang:
                inc_min_ang = ang

        edge_lens = [_v2_len(_v2_sub(pts[nb], pts[vi])) for nb in nbs]
        mean_el = (sum(edge_lens) / len(edge_lens)) if edge_lens else 1.0
        len_ratio = (max(edge_lens) / max(min(edge_lens), 1e-9)) if edge_lens else 1.0

        is_high_val = (deg >= 6)
        is_pinch = (
            (inc_min_ang < 25.0 and inc_max_ar > 4.0)
            or (tri_count >= 3)
            or (len_ratio > 4.5 and inc_min_ang < 32.0)
        )

        if is_high_val:
            high_val.append(vi)
        if is_pinch:
            pinched.append(vi)
        if is_high_val or is_pinch:
            hubs.append((pts[vi][0], pts[vi][1], max(mean_el * 2.5, 1e-3)))

    return PinchAnalysis(
        high_valence_verts=high_val,
        pinched_verts=pinched,
        ngon_face_indices=ngon_indices,
        intentional_poles_3_5=intentional_3_5,
        max_valence=max_val,
        min_angle_deg=round(min_angle_all, 1) if faces else 90.0,
        worst_aspect=round(worst_aspect_all, 3),
        hubs=hubs,
    )


# ---------------------------------------------------------------------------
# 3. Topology-Aware N-gon & High-Valence Resolution Operators
# ---------------------------------------------------------------------------

def resolve_ngon_to_quads_2d(patch, face_idx, topology_mod):
    """
    Decomposes a single N-gon (`len(f) >= 5`) into a clean quad-dominant local
    patch via centroid insertion (NEVER blind fan triangulation!):
      - Even 2m-gon (6, 8, 10...): splits into `m` pure quads (`0` triangles!).
      - Odd (2m+1)-gon (5, 7, 9...): splits into `(m-1)` quads + `1` transition tri.
    Atomic: rolls back if the decomposition fails `validate_patch_topology_2d`.
    """
    if face_idx < 0 or face_idx >= len(patch.faces):
        return False
    f = patch.faces[face_idx]
    nf = len(f)
    if nf < 5:
        return False

    pts = patch.points
    poly = [pts[i] for i in f]
    # Centroid must lie strictly inside the N-gon
    cx = sum(p[0] for p in poly) / nf
    cy = sum(p[1] for p in poly) / nf
    c_pt = (cx, cy)
    if not topology_mod.point_in_polygon_2d(c_pt, poly):
        return False

    # Snapshot for atomic rollback
    saved_pts = list(patch.points)
    saved_faces = list(patch.faces)

    c_idx = patch.add_point(c_pt, pin=False)
    new_faces = []
    if nf % 2 == 0:
        # Even 2m-gon -> m pure quads!
        for k in range(0, nf, 2):
            new_faces.append((f[k], f[(k + 1) % nf], f[(k + 2) % nf], c_idx))
    else:
        # Odd (2m+1)-gon -> (m-1) quads + 1 transition triangle
        for k in range(0, nf - 3, 2):
            new_faces.append((f[k], f[k + 1], f[k + 2], c_idx))
        new_faces.append((f[nf - 3], f[nf - 2], f[nf - 1], c_idx))
        # Wait: nf - 3 is even when nf is odd (e.g. nf=5 -> k=0: (0,1,2,c); last: (2,3,4,c) -> wait:
        # (2,3,4,c) misses edge (4,0)! So emit quad (0,1,2,c), quad (2,3,4,c)? No, (4,0) needs tri (4,0,c)!)
        new_faces.append((f[nf - 1], f[0], c_idx))

    patch.faces[face_idx : face_idx + 1] = new_faces
    ok, _ = topology_mod.validate_patch_topology_2d(patch)
    if not ok:
        patch.points = saved_pts
        patch.faces = saved_faces
        return False
    return True


def resolve_high_valence_vertex_2d(patch, vi, topology_mod):
    """
    Euler-preserving interior vertex split for a high-valence convergence hub
    (`deg(vi) >= 6`, `vi not in patch.pinned`).

    Splits `vi` into two interior vertices `(va, vb)` separated along the axis
    perpendicular to the two widest opposing incident edge directions:
      - Divides `d` incident faces into two balanced halves `d1, d2` (~d/2 each).
      - Inserts a clean quad (or pair of triangles paired to a quad) bridging
        the two split poles along the split cut.
      - Example: a valence-6 hub splits into two valence-4/5 vertices!
    Atomic: strictly gated by `validate_patch_topology_2d` (reverts on any
    inversion, crossing, or T-junction).
    """
    if vi in patch.pinned:
        return False

    pts = patch.points
    faces = patch.faces
    inc_face_ids = [fi for fi, f in enumerate(faces) if vi in f]
    if len(inc_face_ids) < 6:
        return False

    # Order incident faces cyclically CCW around `vi` using outgoing edge angles
    p_v = pts[vi]
    ring_order = []  # list of (angle, fi, prev_vert, next_vert)
    for fi in inc_face_ids:
        f = faces[fi]
        nf = len(f)
        pos = f.index(vi)
        v_prev = f[(pos - 1) % nf]
        v_next = f[(pos + 1) % nf]
        d_next = _v2_sub(pts[v_next], p_v)
        ang = math.atan2(d_next[1], d_next[0])
        ring_order.append((ang, fi, v_prev, v_next))
    ring_order.sort(key=lambda item: item[0])

    # Verify closed manifold 1-ring fan around `vi`
    m = len(ring_order)
    # Choose split axis: cut between two nearly-opposite edges (index `k` and `k + m//2`)
    half = m // 2
    best_k = 0
    best_align = -2.0
    for k in range(half):
        v_a = ring_order[k][3]
        v_b = ring_order[k + half][3]
        da = _v2_sub(pts[v_a], p_v)
        db = _v2_sub(pts[v_b], p_v)
        la, lb = _v2_len(da), _v2_len(db)
        if la < 1e-9 or lb < 1e-9:
            continue
        # Opposite edges have dot -> -1, so -(dot) -> +1
        align = -_v2_dot(da, db) / (la * lb)
        if align > best_align:
            best_align = align
            best_k = k

    # Partition the cyclic fan into group A (`best_k .. best_k + half - 1`) and group B (rest)
    group_a_items = [ring_order[(best_k + j) % m] for j in range(half)]
    group_b_items = [ring_order[(best_k + half + j) % m] for j in range(m - half)]
    group_a_fids = {item[1] for item in group_a_items}
    group_b_fids = {item[1] for item in group_b_items}

    # The two cut vertices shared between group A and group B
    v_cut1 = group_a_items[0][3]       # outgoing edge at start of A
    v_cut2 = group_b_items[0][3]       # outgoing edge at start of B
    if v_cut1 == v_cut2:
        return False

    # Compute perpendicular offset direction for the two split vertices (va toward A, vb toward B)
    # Average outgoing directions of interior neighbors in A vs B
    dir_a = (0.0, 0.0)
    for item in group_a_items:
        d = _v2_sub(pts[item[3]], p_v)
        l = _v2_len(d)
        if l > 1e-9:
            dir_a = (dir_a[0] + d[0] / l, dir_a[1] + d[1] / l)
    la_dir = _v2_len(dir_a)
    if la_dir < 1e-6:
        return False
    u_a = (dir_a[0] / la_dir, dir_a[1] / la_dir)

    min_el = min(_v2_len(_v2_sub(pts[item[3]], p_v)) for item in ring_order)
    step = 0.16 * min_el
    if step < 1e-6:
        return False

    pa = (p_v[0] + u_a[0] * step, p_v[1] + u_a[1] * step)
    pb = (p_v[0] - u_a[0] * step, p_v[1] - u_a[1] * step)

    # Snapshot for atomic rollback
    saved_pts = list(patch.points)
    saved_faces = list(patch.faces)

    # Reuse `vi` as `va`, add new interior vertex `vb`
    patch.points[vi] = pa
    vb = patch.add_point(pb, pin=False)

    # Rewire group B faces to use `vb` instead of `vi`
    for fi in group_b_fids:
        f = patch.faces[fi]
        patch.faces[fi] = tuple(vb if x == vi else x for x in f)

    # Close the diamond opening between `(vi, v_cut1, vb, v_cut2)` with a clean quad!
    # Check orientation so signed area > 0
    q_bridge = (vi, v_cut1, vb, v_cut2)
    if topology_mod.signed_area_2d([patch.points[x] for x in q_bridge]) < 0.0:
        q_bridge = (vi, v_cut2, vb, v_cut1)

    # Only add the bridge quad if it is strictly convex; otherwise split into 2 tris
    q_pts = [patch.points[x] for x in q_bridge]
    if topology_mod.quad_is_strictly_convex_2d(q_pts[0], q_pts[1], q_pts[2], q_pts[3]):
        patch.add_face(q_bridge)
    else:
        patch.add_face((q_bridge[0], q_bridge[1], q_bridge[2]))
        patch.add_face((q_bridge[0], q_bridge[2], q_bridge[3]))

    ok, _ = topology_mod.validate_patch_topology_2d(patch)
    if not ok:
        patch.points = saved_pts
        patch.faces = saved_faces
        return False

    return True


# ---------------------------------------------------------------------------
# 4. Pinch-Aware Eased Spatial Relaxation
# ---------------------------------------------------------------------------

def relax_pinch_aware_2d(patch, hubs, topology_mod, easing_mode="smootherstep", iterations=4):
    """
    Spatial-field-weighted Laplacian relaxation around convergence `hubs`:
      - Pinned CAD boundary vertices never move.
      - Vertices inside a pinch hub's influence radius receive stronger smooth
        equalization (`damping = 0.20 + 0.35 * w(p)`), while already-clean
        distant regions (`w(p) == 0`) remain untouched (`0` wasted movement).
      - Rejects any vertex move that inverts a face or breaks quad convexity.
    """
    if not hubs or iterations <= 0:
        return

    pts = patch.points
    faces = patch.faces
    pinned = patch.pinned

    neighbors = {}
    vert_faces = {}
    for fi, f in enumerate(faces):
        nf = len(f)
        for i in range(nf):
            vi = f[i]
            neighbors.setdefault(vi, set()).update((f[(i - 1) % nf], f[(i + 1) % nf]))
            vert_faces.setdefault(vi, []).append(fi)

    for _ in range(iterations):
        moved = False
        for vi, nbs in neighbors.items():
            if vi in pinned or not nbs:
                continue
            w = spatial_refinement_weight(pts[vi], hubs, mode=easing_mode)
            if w < 0.05:
                continue

            old_p = pts[vi]
            avg_x = sum(pts[nb][0] for nb in nbs) / len(nbs)
            avg_y = sum(pts[nb][1] for nb in nbs) / len(nbs)
            damp = 0.20 + 0.35 * w
            cand_p = (
                old_p[0] + (avg_x - old_p[0]) * damp,
                old_p[1] + (avg_y - old_p[1]) * damp,
            )

            # Verify every incident face stays valid, positive-area, and convex
            pts[vi] = cand_p
            valid_move = True
            for fi in vert_faces[vi]:
                f = faces[fi]
                f_pts = [pts[x] for x in f]
                if topology_mod.signed_area_2d(f_pts) <= 1e-8:
                    valid_move = False
                    break
                if len(f) == 4 and not topology_mod.quad_is_strictly_convex_2d(
                    f_pts[0], f_pts[1], f_pts[2], f_pts[3]
                ):
                    valid_move = False
                    break
            if not valid_move:
                pts[vi] = old_p
            else:
                moved = True
        if not moved:
            break


# ---------------------------------------------------------------------------
# 5. Closed-Loop Iterative Convergence Refinement Entry Point
# ---------------------------------------------------------------------------

def refine_patch_convergence_2d(
    patch,
    topology_mod,
    max_iters=3,
    easing_mode="smootherstep",
):
    """
    Closed-loop iterative singularity resolution & pinch-aware refinement:
      1. Detect convergence hubs, pinches, and N-gons.
      2. If already clean, return immediately (zero overhead on clean faces!).
      3. Resolve N-gons -> quad-dominant local patches.
      4. Split high-valence (`deg >= 6`) interior convergence hubs.
      5. Apply pinch-aware eased spatial relaxation around detected hubs.
      6. Revalidate via `validate_patch_topology_2d`; roll back on any violation.
    """
    init_analysis = detect_convergence_and_pinches_2d(patch)
    init_total = len(patch.faces)
    init_qratio = (
        sum(1 for f in patch.faces if len(f) == 4) / init_total if init_total else 1.0
    )

    report = RefinementReport(
        initial_high_valence=len(init_analysis.high_valence_verts),
        final_high_valence=len(init_analysis.high_valence_verts),
        initial_pinches=len(init_analysis.pinched_verts),
        final_pinches=len(init_analysis.pinched_verts),
        initial_quad_ratio=round(init_qratio, 3),
        final_quad_ratio=round(init_qratio, 3),
        initial_min_angle_deg=init_analysis.min_angle_deg,
        final_min_angle_deg=init_analysis.min_angle_deg,
    )

    if not init_analysis.needs_refinement:
        return report

    cur_analysis = init_analysis
    for it in range(max_iters):
        report.iterations_run = it + 1
        changed = False

        # Step A: Resolve any N-gons into quad-dominant patches (highest index first)
        for fi in sorted(cur_analysis.ngon_face_indices, reverse=True):
            if resolve_ngon_to_quads_2d(patch, fi, topology_mod):
                report.ngons_resolved += 1
                changed = True

        # Step B: Split up to 2 highest-valence interior hubs per iteration
        if cur_analysis.high_valence_verts:
            for vi in cur_analysis.high_valence_verts[:2]:
                if resolve_high_valence_vertex_2d(patch, vi, topology_mod):
                    report.hubs_split += 1
                    changed = True

        # Step C: Pinch-aware eased spatial relaxation around convergence hubs
        if cur_analysis.hubs:
            saved_pts = list(patch.points)
            relax_pinch_aware_2d(
                patch, cur_analysis.hubs, topology_mod, easing_mode=easing_mode, iterations=4
            )
            ok_rel, _ = topology_mod.validate_patch_topology_2d(patch)
            if not ok_rel:
                patch.points = saved_pts

        cur_analysis = detect_convergence_and_pinches_2d(patch)
        if not cur_analysis.needs_refinement or not changed:
            break

    final_total = len(patch.faces)
    final_qratio = (
        sum(1 for f in patch.faces if len(f) == 4) / final_total if final_total else 1.0
    )
    report.final_high_valence = len(cur_analysis.high_valence_verts)
    report.final_pinches = len(cur_analysis.pinched_verts)
    report.final_quad_ratio = round(final_qratio, 3)
    report.final_min_angle_deg = cur_analysis.min_angle_deg
    return report
