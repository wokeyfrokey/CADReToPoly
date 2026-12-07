"""
Independent Per-Face & Model-Level Validation Layer for CADReToPoly.

Per-Face Geometric & Quad Quality Validation (`FaceValidationResult`):
  - Multi-point surface deviation: polygon centroids + edge midpoints +
    interior quad bilinear samples (never relies on centroid alone!).
  - Normal deviation (degrees between mesh polygon normal and CAD surface normal).
  - Boundary correspondence deviation (boundary vertices vs. CAD surface).
  - 3D Quad Quality: min/max interior angles, 3D scaled Jacobian (detects
    inverted, concave, or degenerate elements), aspect ratio, quad ratio.
  - Explicit separation of geometric accuracy (`geom_ok`) vs. topological quality.

Model-Level Topology Integrity (`ModelValidationResult`, `validate_model_integrity`):
  - Distinguishes intentional open CAD shells from unintended cracks/gaps
    using `GlobalEdgeRegistry.expected_open_mesh_edges`.
  - Detects non-manifold edges (> 2 faces), inconsistent winding across shared
    edges, duplicate boundary vertices, and connected component count.
"""

import math
from dataclasses import dataclass


@dataclass
class FaceValidationResult:
    """Comprehensive geometric + topological validation report for one CAD face."""
    status: str = "OK"               # 'OK', 'RECOVERED', 'DEGRADED', 'FAILED'
    geom_ok: bool = True
    topo_ok: bool = True
    max_surface_dev_mm: float = 0.0
    avg_surface_dev_mm: float = 0.0
    max_boundary_dev_mm: float = 0.0
    max_normal_dev_deg: float = 0.0
    worst_aspect: float = 1.0
    min_angle_deg: float = 90.0
    max_angle_deg: float = 90.0
    min_scaled_jacobian: float = 1.0
    inverted_quads: int = 0
    degenerate_faces: int = 0
    intersecting_edges: int = 0
    t_junctions: int = 0
    duplicate_faces: int = 0
    quads: int = 0
    tris: int = 0
    ngons: int = 0
    quad_ratio: float = 1.0
    failure_reason: str = ""

    @property
    def is_acceptable(self):
        return self.status in ("OK", "RECOVERED")


@dataclass
class ModelValidationResult:
    """Model-level topology integrity report across all meshed CAD faces."""
    model_status: str = "VALID_CLOSED_SOLID"  # VALID_CLOSED_SOLID, VALID_OPEN_SHELL, CRACKED, NON_MANIFOLD
    total_verts: int = 0
    total_edges: int = 0
    total_faces: int = 0
    manifold_edges: int = 0
    actual_open_edges: int = 0
    expected_open_edges: int = 0
    unexpected_open_edges: int = 0
    non_manifold_edges: int = 0
    inconsistent_winding_edges: int = 0
    duplicate_boundary_verts: int = 0
    loose_edges: int = 0
    intersecting_edges: int = 0
    t_junctions: int = 0
    duplicate_faces: int = 0
    connected_components: int = 0
    extraordinary_verts: int = 0
    notes: str = ""


# ---------------------------------------------------------------------------
# Pure 3D Vector & Element Quality Primitives
# ---------------------------------------------------------------------------

def _v3_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v3_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v3_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _v3_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v3_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v3_len(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v3_norm(a):
    l = _v3_len(a)
    if l < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / l, a[1] / l, a[2] / l)


def _pt_seg_dist_3d(p, a, b):
    """Returns `(distance, t)` from 3D point `p` to segment `a-b` (`t in [0, 1]`)."""
    ab = _v3_sub(b, a)
    lsq = _v3_dot(ab, ab)
    if lsq < 1e-12:
        return _v3_len(_v3_sub(p, a)), 0.0
    t = max(0.0, min(1.0, _v3_dot(_v3_sub(p, a), ab) / lsq))
    proj = (a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t)
    return _v3_len(_v3_sub(p, proj)), t


def _seg_seg_dist_3d(a0, a1, b0, b1):
    """
    Returns `(distance, s, t)` for closest points between 3D segments
    `a0->a1` (`s in [0, 1]`) and `b0->b1` (`t in [0, 1]`).
    """
    u = _v3_sub(a1, a0)
    v = _v3_sub(b1, b0)
    w = _v3_sub(a0, b0)
    a = _v3_dot(u, u)
    b = _v3_dot(u, v)
    c = _v3_dot(v, v)
    d = _v3_dot(u, w)
    e = _v3_dot(v, w)
    denom = a * c - b * b

    if denom < 1e-12:
        # Nearly parallel segments: test endpoint projections
        best_dist = float("inf")
        best_s = 0.0
        best_t = 0.0
        for s_val, p in ((0.0, a0), (1.0, a1)):
            dist, t_val = _pt_seg_dist_3d(p, b0, b1)
            if dist < best_dist:
                best_dist, best_s, best_t = dist, s_val, t_val
        for t_val, q in ((0.0, b0), (1.0, b1)):
            dist, s_val = _pt_seg_dist_3d(q, a0, a1)
            if dist < best_dist:
                best_dist, best_s, best_t = dist, s_val, t_val
        return best_dist, best_s, best_t

    s = max(0.0, min(1.0, (b * e - c * d) / denom))
    t = max(0.0, min(1.0, (a * e - b * d) / denom))
    # Re-project clamped s onto segment b and vice versa for exact endpoint clamping
    p = (a0[0] + u[0] * s, a0[1] + u[1] * s, a0[2] + u[2] * s)
    q = (b0[0] + v[0] * t, b0[1] + v[1] * t, b0[2] + v[2] * t)
    return _v3_len(_v3_sub(p, q)), s, t


def _detect_3d_intersections_and_tjunctions(unique_verts_mm, unique_edges, tol_mm=1e-3):
    """
    AABB-pruned detector for:
      - `intersecting_edges`: pairs of non-adjacent 3D edges whose closest
        interior points (`0.02 < s, t < 0.98`) are within `tol_mm`.
      - `t_junctions`: vertices lying strictly in the interior (`0.02 < t < 0.98`)
        of a non-incident edge within `tol_mm`.
    """
    n_e = len(unique_edges)
    if n_e == 0:
        return 0, 0

    e_aabbs = []
    for a, b in unique_edges:
        pa, pb = unique_verts_mm[a], unique_verts_mm[b]
        e_aabbs.append((
            min(pa[0], pb[0]) - tol_mm, max(pa[0], pb[0]) + tol_mm,
            min(pa[1], pb[1]) - tol_mm, max(pa[1], pb[1]) + tol_mm,
            min(pa[2], pb[2]) - tol_mm, max(pa[2], pb[2]) + tol_mm,
        ))

    intersections = 0
    for i in range(n_e):
        a1, b1 = unique_edges[i]
        ax0, ax1, ay0, ay1, az0, az1 = e_aabbs[i]
        pa1, pb1 = unique_verts_mm[a1], unique_verts_mm[b1]
        for j in range(i + 1, n_e):
            a2, b2 = unique_edges[j]
            if a1 == a2 or a1 == b2 or b1 == a2 or b1 == b2:
                continue
            bx0, bx1, by0, by1, bz0, bz1 = e_aabbs[j]
            if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0 or az1 < bz0 or bz1 < az0:
                continue
            dist, s, t = _seg_seg_dist_3d(pa1, pb1, unique_verts_mm[a2], unique_verts_mm[b2])
            if dist < tol_mm and 0.02 < s < 0.98 and 0.02 < t < 0.98:
                intersections += 1

    t_juncs = 0
    for i in range(n_e):
        a, b = unique_edges[i]
        ax0, ax1, ay0, ay1, az0, az1 = e_aabbs[i]
        pa, pb = unique_verts_mm[a], unique_verts_mm[b]
        for vi, pv in enumerate(unique_verts_mm):
            if vi == a or vi == b:
                continue
            if pv[0] < ax0 or pv[0] > ax1 or pv[1] < ay0 or pv[1] > ay1 or pv[2] < az0 or pv[2] > az1:
                continue
            dist, t = _pt_seg_dist_3d(pv, pa, pb)
            if dist < tol_mm and 0.02 < t < 0.98:
                t_juncs += 1

    return intersections, t_juncs


def _poly_area_and_normal_3d(pts):
    """Returns (area, unit_normal) for a 3D polygon via Newell's method."""
    n = len(pts)
    if n < 3:
        return 0.0, (0.0, 0.0, 0.0)
    nx = ny = nz = 0.0
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        nx += (p0[1] - p1[1]) * (p0[2] + p1[2])
        ny += (p0[2] - p1[2]) * (p0[0] + p1[0])
        nz += (p0[0] - p1[0]) * (p0[1] + p1[1])
    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
    if mag < 1e-12:
        return 0.0, (0.0, 0.0, 0.0)
    return 0.5 * mag, (nx / mag, ny / mag, nz / mag)


def _poly_aspect_3d(pts):
    n = len(pts)
    if n < 3:
        return 999.0
    lens = [_v3_len(_v3_sub(pts[(i + 1) % n], pts[i])) for i in range(n)]
    mn = min(lens)
    mx = max(lens)
    if mn < 1e-9:
        return 999.0
    return mx / mn


def _poly_centroid_3d(pts):
    n = len(pts)
    if n == 0:
        return (0.0, 0.0, 0.0)
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n,
        sum(p[2] for p in pts) / n,
    )


def quad_angles_and_jacobian_3d(pts, ref_normal=None):
    """
    Computes (min_angle_deg, max_angle_deg, min_scaled_jacobian) for a 3D quad.
    At each corner `i`, scaled Jacobian J_i = dot(n_ref, norm(e_next) x norm(e_prev)).
      - J_i == 1.0: ideal 90-deg corner
      - J_i <= 0.0: inverted, concave, or collapsed corner!
    """
    if len(pts) != 4:
        return 60.0, 60.0, 1.0

    _, poly_n = _poly_area_and_normal_3d(pts)
    n_ref = ref_normal if (ref_normal is not None and _v3_len(ref_normal) > 0.5) else poly_n
    if _v3_len(n_ref) < 0.5:
        return 0.0, 180.0, -1.0

    min_ang = 180.0
    max_ang = 0.0
    min_jac = 1.0

    for i in range(4):
        e_next = _v3_norm(_v3_sub(pts[(i + 1) % 4], pts[i]))
        e_prev = _v3_norm(_v3_sub(pts[(i - 1) % 4], pts[i]))
        if _v3_len(e_next) < 0.5 or _v3_len(e_prev) < 0.5:
            return 0.0, 180.0, -1.0

        dot = max(-1.0, min(1.0, _v3_dot(e_next, e_prev)))
        ang = math.degrees(math.acos(dot))
        if ang < min_ang:
            min_ang = ang
        if ang > max_ang:
            max_ang = ang

        # Cross product e_next x e_prev aligns with CCW normal
        jac = _v3_dot(n_ref, _v3_cross(e_next, e_prev))
        if jac < min_jac:
            min_jac = jac

    return min_ang, max_ang, min_jac


# ---------------------------------------------------------------------------
# Per-Face Independent Geometric & Topological Validator
# ---------------------------------------------------------------------------

def validate_face_polygons(
    polys_mm,
    surface_dist_fn=None,
    surface_normal_fn=None,
    dev_tol_mm=0.5,
    max_aspect_tol=25.0,
    max_normal_tol_deg=35.0,
    is_curved=True,
    is_recovered=False,
):
    """
    Pure-Python independent validator (100% unit-testable outside Blender/OCCT).

    Samples surface deviation at:
      - every polygon centroid,
      - every polygon edge midpoint,
      - and 2 interior bilinear points for quads (catches sag & saddle error).
    Also evaluates boundary vertex deviation, normal deviation, 3D scaled
    Jacobian, interior angles, aspect ratios, and degenerate faces.
    """
    if not polys_mm:
        return FaceValidationResult(
            status="FAILED", geom_ok=False, topo_ok=False, failure_reason="no_faces_generated"
        )

    quads = tris = ngons = degen = inverted = 0
    worst_aspect = 1.0
    min_ang_all = 180.0
    max_ang_all = 0.0
    min_jac_all = 1.0
    surf_devs = []
    bound_devs = []
    norm_devs = []

    # Per-face topological integrity: duplicate faces, 3D edge-edge intersections, T-junctions
    v_index_map = {}
    unique_verts_mm = []
    edge_set = set()
    seen_face_keys = set()
    dup_faces = 0

    for pts in polys_mm:
        f_vids = []
        for p in pts:
            vk = (round(p[0], 3), round(p[1], 3), round(p[2], 3))
            vid = v_index_map.get(vk)
            if vid is None:
                vid = len(unique_verts_mm)
                v_index_map[vk] = vid
                unique_verts_mm.append(p)
            f_vids.append(vid)
        fk = frozenset(f_vids)
        if fk in seen_face_keys:
            dup_faces += 1
        else:
            seen_face_keys.add(fk)
        nf_v = len(f_vids)
        for k in range(nf_v):
            a, b = f_vids[k], f_vids[(k + 1) % nf_v]
            if a != b:
                edge_set.add((a, b) if a < b else (b, a))

    inter_edges, t_juncs = _detect_3d_intersections_and_tjunctions(
        unique_verts_mm, list(edge_set), tol_mm=1e-3
    )

    for pts in polys_mm:
        nv = len(pts)
        if nv == 4:
            quads += 1
        elif nv == 3:
            tris += 1
        elif nv > 4:
            ngons += 1

        area, poly_n = _poly_area_and_normal_3d(pts)
        if area <= 1e-7:
            degen += 1

        ar = _poly_aspect_3d(pts)
        if ar > worst_aspect:
            worst_aspect = ar

        # 3D Quad angle & scaled Jacobian quality
        if nv == 4:
            mn_a, mx_a, mn_j = quad_angles_and_jacobian_3d(pts, poly_n)
            if mn_a < min_ang_all:
                min_ang_all = mn_a
            if mx_a > max_ang_all:
                max_ang_all = mx_a
            if mn_j < min_jac_all:
                min_jac_all = mn_j
            if mn_j <= 0.0:
                inverted += 1

        # Multi-point surface deviation & boundary correspondence
        if surface_dist_fn is not None:
            # 1. Vertices (boundary/surface correspondence)
            for p in pts:
                try:
                    bound_devs.append(float(surface_dist_fn(p)))
                except Exception:
                    pass

            if is_curved:
                # 2. Polygon centroid
                c = _poly_centroid_3d(pts)
                try:
                    surf_devs.append(float(surface_dist_fn(c)))
                except Exception:
                    pass

                # 3. Edge midpoints (catches chord sag on cylinders/spheres!)
                for i in range(nv):
                    p0, p1 = pts[i], pts[(i + 1) % nv]
                    mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2]))
                    try:
                        surf_devs.append(float(surface_dist_fn(mid)))
                    except Exception:
                        pass

                # 4. Interior bilinear samples on all 4 quadrants of quads
                # (catches sag, saddle, and off-diagonal ridge deviations!)
                if nv == 4:
                    for s, t in ((0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)):
                        w00 = (1.0 - s) * (1.0 - t)
                        w10 = s * (1.0 - t)
                        w11 = s * t
                        w01 = (1.0 - s) * t
                        q_in = (
                            w00 * pts[0][0] + w10 * pts[1][0] + w11 * pts[2][0] + w01 * pts[3][0],
                            w00 * pts[0][1] + w10 * pts[1][1] + w11 * pts[2][1] + w01 * pts[3][1],
                            w00 * pts[0][2] + w10 * pts[1][2] + w11 * pts[2][2] + w01 * pts[3][2],
                        )
                        try:
                            surf_devs.append(float(surface_dist_fn(q_in)))
                        except Exception:
                            pass

        # Normal deviation at centroid
        if surface_normal_fn is not None and _v3_len(poly_n) > 0.5:
            c = _poly_centroid_3d(pts)
            try:
                cad_n = surface_normal_fn(c)
                if cad_n is not None and _v3_len(cad_n) > 0.5:
                    dot = max(-1.0, min(1.0, abs(_v3_dot(poly_n, _v3_norm(cad_n)))))
                    norm_devs.append(math.degrees(math.acos(dot)))
            except Exception:
                pass

    total = len(polys_mm)
    q_ratio = quads / total if total else 0.0
    max_dev = max(surf_devs) if surf_devs else 0.0
    avg_dev = (sum(surf_devs) / len(surf_devs)) if surf_devs else 0.0
    max_b_dev = max(bound_devs) if bound_devs else 0.0
    max_n_dev = max(norm_devs) if norm_devs else 0.0

    # Separate geometric accuracy from topological quality
    geom_reasons = []
    topo_reasons = []

    if degen > 0:
        geom_reasons.append(f"degenerate_faces={degen}")
    if is_curved and max_dev > dev_tol_mm:
        geom_reasons.append(f"surface_dev={max_dev:.3f}mm>{dev_tol_mm:.3f}mm")
    if is_curved and max_n_dev > max_normal_tol_deg:
        geom_reasons.append(f"normal_dev={max_n_dev:.1f}deg>{max_normal_tol_deg:.0f}deg")

    if inverted > 0:
        topo_reasons.append(f"inverted_quads={inverted}")
    if inter_edges > 0:
        topo_reasons.append(f"intersecting_edges={inter_edges}")
    if t_juncs > 0:
        topo_reasons.append(f"t_junctions={t_juncs}")
    if dup_faces > 0:
        topo_reasons.append(f"duplicate_faces={dup_faces}")
    if worst_aspect > max_aspect_tol:
        topo_reasons.append(f"high_aspect={worst_aspect:.1f}")

    geom_ok = (len(geom_reasons) == 0)
    topo_ok = (len(topo_reasons) == 0)
    all_reasons = geom_reasons + topo_reasons

    if inter_edges > 0 or dup_faces > 0 or t_juncs > 0:
        status = "FAILED"
    elif not geom_ok:
        if degen >= total or (is_curved and max_dev > dev_tol_mm * 3.0):
            status = "FAILED"
        else:
            status = "DEGRADED"
    elif not topo_ok:
        status = "DEGRADED"
    else:
        status = "RECOVERED" if is_recovered else "OK"

    return FaceValidationResult(
        status=status,
        geom_ok=geom_ok,
        topo_ok=topo_ok,
        max_surface_dev_mm=round(max_dev, 4),
        avg_surface_dev_mm=round(avg_dev, 4),
        max_boundary_dev_mm=round(max_b_dev, 4),
        max_normal_dev_deg=round(max_n_dev, 2),
        worst_aspect=round(worst_aspect, 3),
        min_angle_deg=round(min_ang_all, 1) if quads else 0.0,
        max_angle_deg=round(max_ang_all, 1) if quads else 0.0,
        min_scaled_jacobian=round(min_jac_all, 3) if quads else 1.0,
        inverted_quads=inverted,
        degenerate_faces=degen,
        intersecting_edges=inter_edges,
        t_junctions=t_juncs,
        duplicate_faces=dup_faces,
        quads=quads,
        tris=tris,
        ngons=ngons,
        quad_ratio=round(q_ratio, 3),
        failure_reason=";".join(all_reasons),
    )


# ---------------------------------------------------------------------------
# OpenCASCADE Analytic / Projected Surface Evaluators
# ---------------------------------------------------------------------------

def build_ocp_surface_evaluators(face, surf):
    """
    Returns `(dist_fn, normal_fn)` for an OCCT `face`:
      - `dist_fn(p_mm) -> distance_mm`
      - `normal_fn(p_mm) -> (nx, ny, nz)` unit normal
    Uses fast closed-form math for Planes, Spheres, Cylinders, and Tori, and
    `ShapeAnalysis_Surface` for general NURBS/BSpline/Cone surfaces.
    """
    from OCP.GeomAbs import (
        GeomAbs_Plane,
        GeomAbs_Cylinder,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )

    stype = surf.GetType()

    if stype == GeomAbs_Plane:
        pln = surf.Plane()
        loc = pln.Location()
        ax = pln.Axis().Direction()
        ox, oy, oz = loc.X(), loc.Y(), loc.Z()
        n = (ax.X(), ax.Y(), ax.Z())
        return (
            lambda p: abs((p[0] - ox) * n[0] + (p[1] - oy) * n[1] + (p[2] - oz) * n[2]),
            lambda _p: n,
        )

    if stype == GeomAbs_Sphere:
        sph = surf.Sphere()
        loc = sph.Location()
        cx, cy, cz = loc.X(), loc.Y(), loc.Z()
        r = sph.Radius()

        def _sph_dist(p):
            return abs(math.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2) - r)

        def _sph_norm(p):
            return _v3_norm((p[0] - cx, p[1] - cy, p[2] - cz))

        return _sph_dist, _sph_norm

    if stype == GeomAbs_Cylinder:
        cyl = surf.Cylinder()
        loc = cyl.Location()
        ax = cyl.Axis().Direction()
        ox, oy, oz = loc.X(), loc.Y(), loc.Z()
        dx, dy, dz = ax.X(), ax.Y(), ax.Z()
        r = cyl.Radius()

        def _cyl_radial(p):
            vx, vy, vz = p[0] - ox, p[1] - oy, p[2] - oz
            proj = vx * dx + vy * dy + vz * dz
            return (vx - proj * dx, vy - proj * dy, vz - proj * dz)

        return (
            lambda p: abs(_v3_len(_cyl_radial(p)) - r),
            lambda p: _v3_norm(_cyl_radial(p)),
        )

    if stype == GeomAbs_Torus:
        tor = surf.Torus()
        loc = tor.Location()
        ax = tor.Axis().Direction()
        ox, oy, oz = loc.X(), loc.Y(), loc.Z()
        dx, dy, dz = ax.X(), ax.Y(), ax.Z()
        r_maj = tor.MajorRadius()
        r_min = tor.MinorRadius()

        def _tor_dist(p):
            vx, vy, vz = p[0] - ox, p[1] - oy, p[2] - oz
            h = vx * dx + vy * dy + vz * dz
            rx, ry, rz = vx - h * dx, vy - h * dy, vz - h * dz
            rho = math.sqrt(rx * rx + ry * ry + rz * rz)
            return abs(math.sqrt((rho - r_maj) ** 2 + h * h) - r_min)

        def _tor_norm(p):
            vx, vy, vz = p[0] - ox, p[1] - oy, p[2] - oz
            h = vx * dx + vy * dy + vz * dz
            rx, ry, rz = vx - h * dx, vy - h * dy, vz - h * dz
            rho = math.sqrt(rx * rx + ry * ry + rz * rz)
            if rho < 1e-9:
                return (dx, dy, dz)
            cx_m = ox + (rx / rho) * r_maj
            cy_m = oy + (ry / rho) * r_maj
            cz_m = oz + (rz / rho) * r_maj
            return _v3_norm((p[0] - cx_m, p[1] - cy_m, p[2] - cz_m))

        return _tor_dist, _tor_norm

    try:
        from OCP.BRep import BRep_Tool
        from OCP.BRepGProp import BRepGProp_Face
        from OCP.ShapeAnalysis import ShapeAnalysis_Surface
        from OCP.gp import gp_Pnt, gp_Vec

        sas = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
        gprop = BRepGProp_Face(face)

        def _gen_dist(p):
            gp_p = gp_Pnt(p[0], p[1], p[2])
            uv = sas.ValueOfUV(gp_p, 1e-3)
            q = surf.Value(uv.X(), uv.Y())
            return gp_p.Distance(q)

        def _gen_norm(p):
            gp_p = gp_Pnt(p[0], p[1], p[2])
            uv = sas.ValueOfUV(gp_p, 1e-3)
            qp, nv = gp_Pnt(), gp_Vec()
            gprop.Normal(uv.X(), uv.Y(), qp, nv)
            if nv.Magnitude() > 1e-9:
                return _v3_norm((nv.X(), nv.Y(), nv.Z()))
            return None

        return _gen_dist, _gen_norm
    except Exception:
        return None, None


def validate_bmesh_cad_face(bm_faces, face_ocp, desc, scale, dev_tol_mm, is_recovered=False):
    """Validates a list of BMesh faces belonging to one OCCT `face_ocp`."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    inv_scale = (1.0 / scale) if scale > 1e-9 else 1000.0
    polys_mm = [
        [(v.co.x * inv_scale, v.co.y * inv_scale, v.co.z * inv_scale) for v in f.verts]
        for f in bm_faces
        if f.is_valid
    ]

    surf = BRepAdaptor_Surface(face_ocp, True)
    dist_fn, norm_fn = build_ocp_surface_evaluators(face_ocp, surf)
    is_curved = (desc.category != "FLAT" and desc.surface_type != "Plane")

    # Scale-aware tolerance: never tighter than 0.2% of feature size
    eff_tol = max(dev_tol_mm, 0.002 * desc.feature_size_mm)
    return validate_face_polygons(
        polys_mm,
        surface_dist_fn=dist_fn,
        surface_normal_fn=norm_fn,
        dev_tol_mm=eff_tol,
        max_aspect_tol=30.0,
        max_normal_tol_deg=45.0,
        is_curved=is_curved,
        is_recovered=is_recovered,
    )


# ---------------------------------------------------------------------------
# Model-Level Topology Integrity Validator
# ---------------------------------------------------------------------------

def validate_model_integrity(bm, expected_open_mesh_edges=0, scale=0.001):
    """
    Validates the complete assembled BMesh across all CAD faces:
      - Distinguishes intentional open shells (`actual_open == expected_open`)
        from unintended cracks/gaps (`unexpected_open > 0`).
      - Detects non-manifold edges (`len(link_faces) > 2`).
      - Detects inconsistent face winding across shared edges.
      - Detects duplicate coincident boundary vertices.
      - Counts connected face components and extraordinary vertices (valence != 4).
    """
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    manifold = 0
    open_edges = 0
    non_manifold = 0
    loose_edges = 0
    inconsistent_winding = 0

    for e in bm.edges:
        nf = len(e.link_faces)
        if nf == 2:
            manifold += 1
            # Check consistent winding across shared edge:
            # In a consistently oriented manifold mesh, the two loops sharing `e`
            # must traverse `e` in OPPOSITE directions (l0.vert != l1.vert).
            if len(e.link_loops) == 2:
                if e.link_loops[0].vert == e.link_loops[1].vert:
                    inconsistent_winding += 1
        elif nf == 1:
            open_edges += 1
        elif nf > 2:
            non_manifold += 1
        else:
            loose_edges += 1

    # Duplicate coincident boundary vertex check (quantized to 1e-4 mm)
    inv_s = (1.0 / scale) if scale > 1e-9 else 1000.0
    seen_coords = set()
    dup_verts = 0
    extraordinary = 0
    for v in bm.verts:
        deg = len(v.link_edges)
        if deg > 0 and deg != 4:
            extraordinary += 1
        key = (round(v.co.x * inv_s, 3), round(v.co.y * inv_s, 3), round(v.co.z * inv_s, 3))
        if key in seen_coords:
            dup_verts += 1
        else:
            seen_coords.add(key)

    # Connected components via BFS over faces
    visited = set()
    components = 0
    for f in bm.faces:
        if f in visited:
            continue
        components += 1
        stack = [f]
        visited.add(f)
        while stack:
            cur = stack.pop()
            for e in cur.edges:
                for nb in e.link_faces:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)

    # Duplicate/overlapping faces + 3D edge-edge intersections + T-junctions across the model
    seen_model_faces = set()
    dup_faces = 0
    for f in bm.faces:
        fk = frozenset(v.index for v in f.verts)
        if fk in seen_model_faces:
            dup_faces += 1
        else:
            seen_model_faces.add(fk)

    verts_mm = [(v.co.x * inv_s, v.co.y * inv_s, v.co.z * inv_s) for v in bm.verts]
    edges_idx = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.verts[0].index != e.verts[1].index]
    inter_edges, t_juncs = _detect_3d_intersections_and_tjunctions(verts_mm, edges_idx, tol_mm=1e-3)

    unexpected_open = max(0, open_edges - expected_open_mesh_edges)
    notes = []
    if non_manifold > 0:
        model_status = "NON_MANIFOLD"
        notes.append(f"non_manifold_edges={non_manifold}")
    elif inter_edges > 0 or dup_faces > 0 or loose_edges > 0:
        model_status = "SELF_INTERSECTING"
        if loose_edges > 0:
            notes.append(f"loose_edges={loose_edges}")
        if inter_edges > 0:
            notes.append(f"intersecting_edges={inter_edges}")
        if dup_faces > 0:
            notes.append(f"duplicate_faces={dup_faces}")
    elif t_juncs > 0:
        model_status = "T_JUNCTIONS"
        notes.append(f"t_junctions={t_juncs}")
    elif unexpected_open > 0:
        model_status = "CRACKED"
        notes.append(f"unexpected_open_edges={unexpected_open}")
    elif open_edges > 0:
        model_status = "VALID_OPEN_SHELL"
        notes.append(f"intentional_open_edges={open_edges}")
    else:
        model_status = "VALID_CLOSED_SOLID"

    if inconsistent_winding > 0:
        notes.append(f"winding_flips={inconsistent_winding}")
    if dup_verts > 0:
        notes.append(f"dup_verts={dup_verts}")

    return ModelValidationResult(
        model_status=model_status,
        total_verts=len(bm.verts),
        total_edges=len(bm.edges),
        total_faces=len(bm.faces),
        manifold_edges=manifold,
        actual_open_edges=open_edges,
        expected_open_edges=expected_open_mesh_edges,
        unexpected_open_edges=unexpected_open,
        non_manifold_edges=non_manifold,
        inconsistent_winding_edges=inconsistent_winding,
        duplicate_boundary_verts=dup_verts,
        loose_edges=loose_edges,
        intersecting_edges=inter_edges,
        t_junctions=t_juncs,
        duplicate_faces=dup_faces,
        connected_components=components,
        extraordinary_verts=extraordinary,
        notes=";".join(notes),
    )
