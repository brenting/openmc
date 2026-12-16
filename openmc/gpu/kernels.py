"""Pure-Python Triton GPU kernels for OpenMC multi-group Monte Carlo transport."""

from __future__ import annotations

import triton
import triton.language as tl

# Surface type constants (must match geometry_ir.py)
SURF_XPLANE = tl.constexpr(0)
SURF_YPLANE = tl.constexpr(1)
SURF_ZPLANE = tl.constexpr(2)
SURF_PLANE = tl.constexpr(3)
SURF_XCYL = tl.constexpr(4)
SURF_YCYL = tl.constexpr(5)
SURF_ZCYL = tl.constexpr(6)
SURF_SPHERE = tl.constexpr(7)

# Boundary condition constants
BC_TRANSMISSION = tl.constexpr(0)
BC_VACUUM = tl.constexpr(1)
BC_REFLECTIVE = tl.constexpr(2)
BC_WHITE = tl.constexpr(3)

# RPN operator tokens
OP_AND = tl.constexpr(-1_000_001)
OP_OR = tl.constexpr(-1_000_002)
OP_NOT = tl.constexpr(-1_000_003)

# Cell fill types
FILL_MATERIAL = tl.constexpr(0)
FILL_UNIVERSE = tl.constexpr(1)
FILL_RECT_LATTICE = tl.constexpr(2)
FILL_VOID = tl.constexpr(3)

# Score codes
SCORE_FLUX = tl.constexpr(0)
SCORE_FISSION = tl.constexpr(1)
SCORE_NU_FISSION = tl.constexpr(2)
SCORE_ABSORPTION = tl.constexpr(3)
SCORE_SCATTER = tl.constexpr(4)
SCORE_TOTAL = tl.constexpr(5)

# Estimator codes
EST_TRACKLENGTH = tl.constexpr(0)
EST_COLLISION = tl.constexpr(1)


@triton.jit
def _pcg64_next(state, USE_FP64: tl.constexpr):
    """OpenMC-compatible PCG-RXS-M-XS-64 RNG returning (new_state, uniform in (0, 1))."""
    mult = tl.full([], 6364136223846793005, tl.uint64)
    inc = tl.full([], 1442695040888963407, tl.uint64)
    new_state = state * mult + inc
    shift = (new_state >> tl.full([], 59, tl.uint64)) + tl.full([], 5, tl.uint64)
    word = ((new_state >> shift) ^ new_state) * tl.full([], 12605985483714917081, tl.uint64)
    res = (word >> tl.full([], 43, tl.uint64)) ^ word
    if USE_FP64:
        u = res.to(tl.float64) * 5.421010862427522e-20
        u = tl.where(u <= 0.0, 5.421010862427522e-20, u)
        u = tl.where(u >= 1.0, 1.0 - 1.1102230246251565e-16, u)
    else:
        u = (res >> tl.full([], 40, tl.uint64)).to(tl.float32) * 5.960464477539063e-08
        u = tl.where(u <= 0.0, 5.960464477539063e-08, u)
        u = tl.where(u >= 1.0, 1.0 - 5.960464477539063e-08, u)
    return new_state, u


@triton.jit
def _eval_surface_sense(
    stype, c0, c1, c2, c3,
    rx, ry, rz, ux, uy, uz,
    on_last_surf,
    SENSE_TOL: tl.constexpr,
):
    """Evaluate surface f(r) and return boolean sense (True if f > 0, using u.n on coincidence)."""
    # Compute f and normal (nx, ny, nz)
    f = rx - c0
    nx = tl.full(rx.shape, 1.0, rx.dtype)
    ny = tl.zeros_like(rx)
    nz = tl.zeros_like(rx)

    is_yp = stype == SURF_YPLANE
    f = tl.where(is_yp, ry - c0, f)
    nx = tl.where(is_yp, 0.0, nx)
    ny = tl.where(is_yp, 1.0, ny)

    is_zp = stype == SURF_ZPLANE
    f = tl.where(is_zp, rz - c0, f)
    nx = tl.where(is_zp, 0.0, nx)
    ny = tl.where(is_zp, 0.0, ny)
    nz = tl.where(is_zp, 1.0, nz)

    is_pl = stype == SURF_PLANE
    f = tl.where(is_pl, c0 * rx + c1 * ry + c2 * rz - c3, f)
    nx = tl.where(is_pl, c0, nx)
    ny = tl.where(is_pl, c1, ny)
    nz = tl.where(is_pl, c2, nz)

    is_xc = stype == SURF_XCYL
    dy_xc = ry - c0
    dz_xc = rz - c1
    f = tl.where(is_xc, dy_xc * dy_xc + dz_xc * dz_xc - c2, f)
    nx = tl.where(is_xc, 0.0, nx)
    ny = tl.where(is_xc, dy_xc, ny)
    nz = tl.where(is_xc, dz_xc, nz)

    is_yc = stype == SURF_YCYL
    dx_yc = rx - c0
    dz_yc = rz - c1
    f = tl.where(is_yc, dx_yc * dx_yc + dz_yc * dz_yc - c2, f)
    nx = tl.where(is_yc, dx_yc, nx)
    ny = tl.where(is_yc, 0.0, ny)
    nz = tl.where(is_yc, dz_yc, nz)

    is_zc = stype == SURF_ZCYL
    dx_zc = rx - c0
    dy_zc = ry - c1
    f = tl.where(is_zc, dx_zc * dx_zc + dy_zc * dy_zc - c2, f)
    nx = tl.where(is_zc, dx_zc, nx)
    ny = tl.where(is_zc, dy_zc, ny)
    nz = tl.where(is_zc, 0.0, nz)

    is_sp = stype == SURF_SPHERE
    dx_sp = rx - c0
    dy_sp = ry - c1
    dz_sp = rz - c2
    f = tl.where(is_sp, dx_sp * dx_sp + dy_sp * dy_sp + dz_sp * dz_sp - c3, f)
    nx = tl.where(is_sp, dx_sp, nx)
    ny = tl.where(is_sp, dy_sp, ny)
    nz = tl.where(is_sp, dz_sp, nz)

    coinc = on_last_surf | (tl.abs(f) <= SENSE_TOL)
    dot = ux * nx + uy * ny + uz * nz
    return tl.where(coinc, dot > 0.0, f > 0.0)


@triton.jit
def _surface_distance_and_normal(
    stype, c0, c1, c2, c3,
    rx, ry, rz, ux, uy, uz,
    coincident,
    INF_DIST: tl.constexpr,
    SENSE_TOL: tl.constexpr,
):
    """Compute distance to surface along ray (r, u) and surface normal at hit point.

    Matches OpenMC src/surface.cpp analytical intersection and coincidence rules.
    """
    inf_v = tl.full(rx.shape, INF_DIST, rx.dtype)
    zero_v = tl.zeros_like(rx)
    one_v = tl.full(rx.shape, 1.0, rx.dtype)

    d = inf_v
    nx = one_v
    ny = zero_v
    nz = zero_v

    # XPlane
    is_xp = stype == SURF_XPLANE
    f_xp = c0 - rx
    valid_xp = is_xp & (~coincident) & (tl.abs(f_xp) > SENSE_TOL) & (ux != 0.0)
    d_xp = tl.where(valid_xp, f_xp / tl.where(ux != 0.0, ux, one_v), inf_v)
    d_xp = tl.where(d_xp > 0.0, d_xp, inf_v)
    d = tl.where(is_xp, d_xp, d)

    # YPlane
    is_yp = stype == SURF_YPLANE
    f_yp = c0 - ry
    valid_yp = is_yp & (~coincident) & (tl.abs(f_yp) > SENSE_TOL) & (uy != 0.0)
    d_yp = tl.where(valid_yp, f_yp / tl.where(uy != 0.0, uy, one_v), inf_v)
    d_yp = tl.where(d_yp > 0.0, d_yp, inf_v)
    d = tl.where(is_yp, d_yp, d)
    nx = tl.where(is_yp, zero_v, nx)
    ny = tl.where(is_yp, one_v, ny)

    # ZPlane
    is_zp = stype == SURF_ZPLANE
    f_zp = c0 - rz
    valid_zp = is_zp & (~coincident) & (tl.abs(f_zp) > SENSE_TOL) & (uz != 0.0)
    d_zp = tl.where(valid_zp, f_zp / tl.where(uz != 0.0, uz, one_v), inf_v)
    d_zp = tl.where(d_zp > 0.0, d_zp, inf_v)
    d = tl.where(is_zp, d_zp, d)
    nx = tl.where(is_zp, zero_v, nx)
    ny = tl.where(is_zp, zero_v, ny)
    nz = tl.where(is_zp, one_v, nz)

    # General Plane: c0*x + c1*y + c2*z - c3 = 0
    is_pl = stype == SURF_PLANE
    f_pl = c3 - (c0 * rx + c1 * ry + c2 * rz)
    un_pl = c0 * ux + c1 * uy + c2 * uz
    valid_pl = is_pl & (~coincident) & (tl.abs(f_pl) > SENSE_TOL) & (un_pl != 0.0)
    d_pl = tl.where(valid_pl, f_pl / tl.where(un_pl != 0.0, un_pl, one_v), inf_v)
    d_pl = tl.where(d_pl > 0.0, d_pl, inf_v)
    d = tl.where(is_pl, d_pl, d)
    nx = tl.where(is_pl, c0, nx)
    ny = tl.where(is_pl, c1, ny)
    nz = tl.where(is_pl, c2, nz)

    # Quadratic surfaces (XCyl, YCyl, ZCyl, Sphere)
    is_xc = stype == SURF_XCYL
    is_yc = stype == SURF_YCYL
    is_zc = stype == SURF_ZCYL
    is_sp = stype == SURF_SPHERE
    is_quad = is_xc | is_yc | is_zc | is_sp

    # Compute quadratic coefficients: a*d^2 + 2*k*d + c = 0
    qx = tl.where(is_xc, zero_v, rx - c0)
    qy = tl.where(is_xc, ry - c0, tl.where(is_yc, zero_v, ry - c1))
    qz = tl.where(is_zc, zero_v, tl.where(is_sp, rz - c2, rz - c1))

    qux = tl.where(is_xc, zero_v, ux)
    quy = tl.where(is_yc, zero_v, uy)
    quz = tl.where(is_zc, zero_v, uz)

    r2 = tl.where(is_sp, c3, c2)
    a = qux * qux + quy * quy + quz * quz
    k = qx * qux + qy * quy + qz * quz
    c = qx * qx + qy * qy + qz * qz - r2

    a_safe = tl.where(a > 0.0, a, one_v)
    is_coinc_q = coincident | (tl.abs(c) <= SENSE_TOL)

    # Coincident branch: if k >= 0 -> INF, else -2*k/a
    d_q_coinc = tl.where((k < 0.0) & (a > 0.0), (-2.0 * k) / a_safe, inf_v)

    # Non-coincident branch (cancellation-free Citardauq form)
    disc = k * k - a * c
    sqrt_disc = tl.math.sqrt(tl.where(disc > 0.0, disc, zero_v))
    denom_in = tl.where((k + sqrt_disc) > 0.0, k + sqrt_disc, one_v)
    denom_out = tl.where((-k + sqrt_disc) > 0.0, -k + sqrt_disc, one_v)
    d_inside = tl.where(k <= 0.0, (-k + sqrt_disc) / a_safe, (-c) / denom_in)
    d_outside = tl.where(k < 0.0, c / denom_out, inf_v)
    d_q_reg = tl.where((disc >= 0.0) & (a > 0.0), tl.where(c < 0.0, d_inside, d_outside), inf_v)

    d_q = tl.where(is_coinc_q, d_q_coinc, d_q_reg)
    d_q = tl.where(d_q > 0.0, d_q, inf_v)

    d = tl.where(is_quad, d_q, d)
    # Normal at hit point for quadrics
    d_hit = tl.where(d_q < inf_v, d_q, zero_v)
    hx = qx + d_hit * qux
    hy = qy + d_hit * quy
    hz = qz + d_hit * quz
    nx = tl.where(is_quad, hx, nx)
    ny = tl.where(is_quad, hy, ny)
    nz = tl.where(is_quad, hz, nz)

    return d, nx, ny, nz


@triton.jit
def _cell_contains_rpn(
    cidx, active,
    rx, ry, rz, ux, uy, uz,
    last_surf,
    cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
    surf_type_ptr, surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
    SENSE_TOL: tl.constexpr,
):
    """Evaluate a cell's boolean CSG region (RPN) using a 32-bit register bit-stack."""
    rstart = tl.load(cell_rpn_start_ptr + cidx, mask=active, other=0)
    rcount = tl.load(cell_rpn_count_ptr + cidx, mask=active, other=0)

    # Unbounded cell (rcount == 0) always contains the point
    stack = tl.where(rcount == 0, 1, 0).to(tl.int32)
    k = tl.zeros(rx.shape, dtype=tl.int32)

    cont = active & (k < rcount)
    while tl.sum(cont.to(tl.int32), axis=0) > 0:
        tok = tl.load(rpn_tokens_ptr + rstart + k, mask=cont, other=0)

        is_and = tok == OP_AND
        is_or = tok == OP_OR
        is_not = tok == OP_NOT
        is_hs = cont & (~is_and) & (~is_or) & (~is_not)

        # Halfspace evaluation
        sidx = tl.where(tok > 0, tok - 1, (-tok) - 1)
        sidx_safe = tl.where(is_hs, sidx, 0)
        stype = tl.load(surf_type_ptr + sidx_safe, mask=is_hs, other=0)
        c0 = tl.load(surf_c0_ptr + sidx_safe, mask=is_hs, other=0.0)
        c1 = tl.load(surf_c1_ptr + sidx_safe, mask=is_hs, other=0.0)
        c2 = tl.load(surf_c2_ptr + sidx_safe, mask=is_hs, other=0.0)
        c3 = tl.load(surf_c3_ptr + sidx_safe, mask=is_hs, other=0.0)

        on_last = sidx == last_surf
        pos_sense = _eval_surface_sense(
            stype, c0, c1, c2, c3, rx, ry, rz, ux, uy, uz, on_last, SENSE_TOL
        )
        hs_val = tl.where(tok > 0, pos_sense, ~pos_sense).to(tl.int32)

        # Bit-stack updates
        a_bit = stack & 1
        b_bit = (stack >> 1) & 1
        st_and = ((stack >> 2) << 1) | (a_bit & b_bit)
        st_or = ((stack >> 2) << 1) | (a_bit | b_bit)
        st_not = stack ^ 1
        st_push = (stack << 1) | hs_val

        new_stack = tl.where(
            is_and, st_and,
            tl.where(is_or, st_or, tl.where(is_not, st_not, st_push))
        )
        stack = tl.where(cont, new_stack, stack)
        k = k + 1
        cont = active & (k < rcount)

    return active & ((stack & 1) != 0)


@triton.jit
def _locate_and_distance(
    rx, ry, rz, ux, uy, uz,
    active, last_surf,
    root_universe_idx,
    # Geometry tables
    surf_type_ptr, surf_bc_ptr, surf_albedo_ptr,
    surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
    cell_fill_type_ptr, cell_fill_idx_ptr,
    cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
    cell_surf_start_ptr, cell_surf_count_ptr, cell_surfs_ptr,
    cell_tx_ptr, cell_ty_ptr, cell_tz_ptr,
    univ_cell_start_ptr, univ_cell_count_ptr, univ_cells_ptr,
    lat_nx_ptr, lat_ny_ptr, lat_nz_ptr, lat_is_3d_ptr,
    lat_llx_ptr, lat_lly_ptr, lat_llz_ptr,
    lat_px_ptr, lat_py_ptr, lat_pz_ptr,
    lat_outer_ptr, lat_offset_ptr, lat_univs_ptr,
    MAX_LEVELS: tl.constexpr,
    INF_DIST: tl.constexpr,
    COINC_TOL: tl.constexpr,
    SENSE_TOL: tl.constexpr,
    REL_TOL: tl.constexpr,
):
    """Locate particle through CSG/Universe/RectLattice hierarchy and find distance to boundary.

    Returns
    -------
    found : bool vector
    mat_idx : int32 vector (-1 if void/lost)
    lowest_cell : int32 vector
    lowest_univ : int32 vector
    d_bound : float vector
    hit_is_lattice : bool vector
    hit_surf : int32 vector
    hit_bc : int32 vector
    hit_alb : float vector
    hit_nx, hit_ny, hit_nz : float vectors
    """
    F_DTYPE = rx.dtype
    inf_v = tl.full(rx.shape, INF_DIST, F_DTYPE)
    zero_v = tl.zeros_like(rx)
    one_v = tl.full(rx.shape, 1.0, F_DTYPE)

    loc_rx = rx
    loc_ry = ry
    loc_rz = rz
    curr_u = tl.full(rx.shape, root_universe_idx, tl.int32)
    still_desc = active

    found = tl.zeros(rx.shape, dtype=tl.int1)
    mat_idx = tl.full(rx.shape, -1, tl.int32)
    lowest_cell = tl.full(rx.shape, -1, tl.int32)
    lowest_univ = tl.full(rx.shape, root_universe_idx, tl.int32)

    d_min = inf_v
    hit_is_lat = tl.zeros(rx.shape, dtype=tl.int1)
    hit_surf = tl.full(rx.shape, -1, tl.int32)
    hit_bc = tl.full(rx.shape, BC_TRANSMISSION, tl.int32)
    hit_alb = one_v
    hit_nx = one_v
    hit_ny = zero_v
    hit_nz = zero_v

    lvl = 0
    while (lvl < MAX_LEVELS) & (tl.sum(still_desc.to(tl.int32), axis=0) > 0):
        u_start = tl.load(univ_cell_start_ptr + curr_u, mask=still_desc, other=0)
        u_count = tl.load(univ_cell_count_ptr + curr_u, mask=still_desc, other=0)

        found_c = tl.full(rx.shape, -1, tl.int32)
        ci = tl.zeros(rx.shape, dtype=tl.int32)
        search_m = still_desc & (found_c < 0) & (ci < u_count)
        while tl.sum(search_m.to(tl.int32), axis=0) > 0:
            cand_c = tl.load(univ_cells_ptr + u_start + ci, mask=search_m, other=0)
            in_c = _cell_contains_rpn(
                cand_c, search_m,
                loc_rx, loc_ry, loc_rz, ux, uy, uz,
                last_surf,
                cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
                surf_type_ptr, surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
                SENSE_TOL,
            )
            found_c = tl.where(in_c, cand_c, found_c)
            ci = ci + 1
            search_m = still_desc & (found_c < 0) & (ci < u_count)

        has_cell = still_desc & (found_c >= 0)
        c_safe = tl.where(has_cell, found_c, 0)

        # Check distance to surfaces of found_c at this coordinate level (strict < within cell)
        s_start = tl.load(cell_surf_start_ptr + c_safe, mask=has_cell, other=0)
        s_count = tl.load(cell_surf_count_ptr + c_safe, mask=has_cell, other=0)
        d_cell = inf_v
        c_surf = tl.full(rx.shape, -1, tl.int32)
        c_bc = tl.full(rx.shape, BC_TRANSMISSION, tl.int32)
        c_alb = one_v
        c_nx = one_v
        c_ny = zero_v
        c_nz = zero_v

        si = tl.zeros(rx.shape, dtype=tl.int32)
        surf_m = has_cell & (si < s_count)
        while tl.sum(surf_m.to(tl.int32), axis=0) > 0:
            sidx = tl.load(cell_surfs_ptr + s_start + si, mask=surf_m, other=0)
            stype = tl.load(surf_type_ptr + sidx, mask=surf_m, other=0)
            sbc = tl.load(surf_bc_ptr + sidx, mask=surf_m, other=0)
            salb = tl.load(surf_albedo_ptr + sidx, mask=surf_m, other=1.0)
            c0 = tl.load(surf_c0_ptr + sidx, mask=surf_m, other=0.0)
            c1 = tl.load(surf_c1_ptr + sidx, mask=surf_m, other=0.0)
            c2 = tl.load(surf_c2_ptr + sidx, mask=surf_m, other=0.0)
            c3 = tl.load(surf_c3_ptr + sidx, mask=surf_m, other=0.0)

            coinc_s = sidx == last_surf
            ds, snx, sny, snz = _surface_distance_and_normal(
                stype, c0, c1, c2, c3,
                loc_rx, loc_ry, loc_rz, ux, uy, uz,
                coinc_s, INF_DIST, SENSE_TOL,
            )
            c_better = surf_m & (ds < d_cell)
            d_cell = tl.where(c_better, ds, d_cell)
            c_surf = tl.where(c_better, sidx, c_surf)
            c_bc = tl.where(c_better, sbc, c_bc)
            c_alb = tl.where(c_better, salb, c_alb)
            c_nx = tl.where(c_better, snx, c_nx)
            c_ny = tl.where(c_better, sny, c_ny)
            c_nz = tl.where(c_better, snz, c_nz)

            si = si + 1
            surf_m = has_cell & (si < s_count)

        # Higher-level boundaries keep priority on ties across levels (abs + rel tolerance)
        tol_d = tl.maximum(tl.full(rx.shape, COINC_TOL, F_DTYPE), d_min * REL_TOL)
        better = has_cell & (d_cell < d_min - tol_d)
        d_min = tl.where(better, d_cell, d_min)
        hit_is_lat = tl.where(better, False, hit_is_lat)
        hit_surf = tl.where(better, c_surf, hit_surf)
        hit_bc = tl.where(better, c_bc, hit_bc)
        hit_alb = tl.where(better, c_alb, hit_alb)
        hit_nx = tl.where(better, c_nx, hit_nx)
        hit_ny = tl.where(better, c_ny, hit_ny)
        hit_nz = tl.where(better, c_nz, hit_nz)

        # Inspect cell fill
        ftype = tl.load(cell_fill_type_ptr + c_safe, mask=has_cell, other=FILL_VOID)
        fidx = tl.load(cell_fill_idx_ptr + c_safe, mask=has_cell, other=-1)

        is_mat = has_cell & (ftype == FILL_MATERIAL)
        is_void = has_cell & (ftype == FILL_VOID)
        is_univ = has_cell & (ftype == FILL_UNIVERSE)
        is_lat = has_cell & (ftype == FILL_RECT_LATTICE)

        # Material or Void -> done descending
        done_here = is_mat | is_void
        found = tl.where(done_here, True, found)
        mat_idx = tl.where(is_mat, fidx, mat_idx)
        lowest_cell = tl.where(done_here, found_c, lowest_cell)
        lowest_univ = tl.where(done_here, curr_u, lowest_univ)

        # Apply cell translation for Universe / Lattice fills
        has_sub = is_univ | is_lat
        tx = tl.load(cell_tx_ptr + c_safe, mask=has_sub, other=0.0)
        ty = tl.load(cell_ty_ptr + c_safe, mask=has_sub, other=0.0)
        tz = tl.load(cell_tz_ptr + c_safe, mask=has_sub, other=0.0)
        loc_rx = tl.where(has_sub, loc_rx - tx, loc_rx)
        loc_ry = tl.where(has_sub, loc_ry - ty, loc_ry)
        loc_rz = tl.where(has_sub, loc_rz - tz, loc_rz)

        # Universe fill
        curr_u = tl.where(is_univ, fidx, curr_u)

        # RectLattice fill
        l_safe = tl.where(is_lat, fidx, 0)
        nx_l = tl.load(lat_nx_ptr + l_safe, mask=is_lat, other=1)
        ny_l = tl.load(lat_ny_ptr + l_safe, mask=is_lat, other=1)
        nz_l = tl.load(lat_nz_ptr + l_safe, mask=is_lat, other=1)
        l_3d = tl.load(lat_is_3d_ptr + l_safe, mask=is_lat, other=0) != 0
        llx = tl.load(lat_llx_ptr + l_safe, mask=is_lat, other=0.0)
        lly = tl.load(lat_lly_ptr + l_safe, mask=is_lat, other=0.0)
        llz = tl.load(lat_llz_ptr + l_safe, mask=is_lat, other=0.0)
        px = tl.load(lat_px_ptr + l_safe, mask=is_lat, other=1.0)
        py = tl.load(lat_py_ptr + l_safe, mask=is_lat, other=1.0)
        pz = tl.load(lat_pz_ptr + l_safe, mask=is_lat, other=1.0)
        l_outer = tl.load(lat_outer_ptr + l_safe, mask=is_lat, other=-1)
        l_off = tl.load(lat_offset_ptr + l_safe, mask=is_lat, other=0)

        # Physical-distance lattice coincidence (consistent across nested lattice pitches)
        # On exterior faces of lattices without an outer universe, never snap an interior
        # particle out of [0, n_l - 1]; clamp into the edge voxel so it hits the enclosing wall.
        no_out_lat = l_outer < 0

        fx = (loc_rx - llx) / px
        fx_r = tl.math.floor(fx + 0.5)
        coinc_x = tl.abs(loc_rx - (llx + fx_r * px)) < COINC_TOL
        coinc_x_int = coinc_x & ((~no_out_lat) | ((fx_r > 0.0) & (fx_r < nx_l.to(F_DTYPE))))
        ix = tl.where(
            coinc_x_int,
            tl.where(ux >= 0.0, fx_r.to(tl.int32), fx_r.to(tl.int32) - 1),
            tl.math.floor(fx).to(tl.int32),
        )
        ix = tl.where(no_out_lat & coinc_x, tl.maximum(0, tl.minimum(nx_l - 1, ix)), ix)

        fy = (loc_ry - lly) / py
        fy_r = tl.math.floor(fy + 0.5)
        coinc_y = tl.abs(loc_ry - (lly + fy_r * py)) < COINC_TOL
        coinc_y_int = coinc_y & ((~no_out_lat) | ((fy_r > 0.0) & (fy_r < ny_l.to(F_DTYPE))))
        iy = tl.where(
            coinc_y_int,
            tl.where(uy >= 0.0, fy_r.to(tl.int32), fy_r.to(tl.int32) - 1),
            tl.math.floor(fy).to(tl.int32),
        )
        iy = tl.where(no_out_lat & coinc_y, tl.maximum(0, tl.minimum(ny_l - 1, iy)), iy)

        fz = (loc_rz - llz) / pz
        fz_r = tl.math.floor(fz + 0.5)
        coinc_z = tl.abs(loc_rz - (llz + fz_r * pz)) < COINC_TOL
        coinc_z_int = coinc_z & ((~no_out_lat) | ((fz_r > 0.0) & (fz_r < nz_l.to(F_DTYPE))))
        iz_3d = tl.where(
            coinc_z_int,
            tl.where(uz >= 0.0, fz_r.to(tl.int32), fz_r.to(tl.int32) - 1),
            tl.math.floor(fz).to(tl.int32),
        )
        iz_3d = tl.where(no_out_lat & coinc_z, tl.maximum(0, tl.minimum(nz_l - 1, iz_3d)), iz_3d)
        iz = tl.where(l_3d, iz_3d, 0)

        valid_lat = (
            is_lat
            & (ix >= 0) & (ix < nx_l)
            & (iy >= 0) & (iy < ny_l)
            & (iz >= 0) & (iz < nz_l)
        )
        flat_idx = iz * (nx_l * ny_l) + iy * nx_l + ix
        lat_u = tl.load(lat_univs_ptr + l_off + flat_idx, mask=valid_lat, other=-1)
        lat_u = tl.where(valid_lat, lat_u, l_outer)

        # Local position inside lattice voxel (snap cleanly to +/-0.5*p on interior coincidence)
        new_rx = tl.where(
            coinc_x_int,
            tl.where(ux >= 0.0, -0.5 * px, 0.5 * px),
            loc_rx - (llx + (ix.to(F_DTYPE) + 0.5) * px),
        )
        new_rx = tl.where(no_out_lat & coinc_x, tl.maximum(-0.5 * px, tl.minimum(0.5 * px, new_rx)), new_rx)
        new_ry = tl.where(
            coinc_y_int,
            tl.where(uy >= 0.0, -0.5 * py, 0.5 * py),
            loc_ry - (lly + (iy.to(F_DTYPE) + 0.5) * py),
        )
        new_ry = tl.where(no_out_lat & coinc_y, tl.maximum(-0.5 * py, tl.minimum(0.5 * py, new_ry)), new_ry)
        new_rz_3d = tl.where(
            coinc_z_int,
            tl.where(uz >= 0.0, -0.5 * pz, 0.5 * pz),
            loc_rz - (llz + (iz.to(F_DTYPE) + 0.5) * pz),
        )
        new_rz_3d = tl.where(no_out_lat & coinc_z, tl.maximum(-0.5 * pz, tl.minimum(0.5 * pz, new_rz_3d)), new_rz_3d)
        new_rz = tl.where(l_3d, new_rz_3d, loc_rz)

        # Distance to oncoming lattice voxel faces (matches RectLattice::distance)
        x0_edge = tl.where(ux >= 0.0, 0.5 * px, -0.5 * px)
        y0_edge = tl.where(uy >= 0.0, 0.5 * py, -0.5 * py)
        z0_edge = tl.where(uz >= 0.0, 0.5 * pz, -0.5 * pz)

        dx_l = tl.where(ux != 0.0, (x0_edge - new_rx) / tl.where(ux != 0.0, ux, one_v), inf_v)
        dy_l = tl.where(uy != 0.0, (y0_edge - new_ry) / tl.where(uy != 0.0, uy, one_v), inf_v)
        dz_l = tl.where(
            l_3d & (uz != 0.0),
            (z0_edge - new_rz) / tl.where(uz != 0.0, uz, one_v),
            inf_v,
        )
        dx_l = tl.where(dx_l >= 0.0, dx_l, inf_v)
        dy_l = tl.where(dy_l >= 0.0, dy_l, inf_v)
        dz_l = tl.where(dz_l >= 0.0, dz_l, inf_v)

        # Suppress exiting exterior faces when lattice has no outer universe and an
        # enclosing higher-level boundary already exists (prevents FP32 tie-break theft)
        no_outer = (l_outer < 0) & (d_min < inf_v)
        exit_x = no_outer & (((ux < 0.0) & (ix == 0)) | ((ux > 0.0) & (ix == nx_l - 1)))
        exit_y = no_outer & (((uy < 0.0) & (iy == 0)) | ((uy > 0.0) & (iy == ny_l - 1)))
        exit_z = l_3d & no_outer & (((uz < 0.0) & (iz == 0)) | ((uz > 0.0) & (iz == nz_l - 1)))
        dx_l = tl.where(exit_x, inf_v, dx_l)
        dy_l = tl.where(exit_y, inf_v, dy_l)
        dz_l = tl.where(exit_z, inf_v, dz_l)

        d_lat = tl.minimum(dx_l, tl.minimum(dy_l, dz_l))

        # Tie-breaking: outer CSG surfaces / higher lattices keep priority on ties
        tol_lat = tl.maximum(tl.full(rx.shape, COINC_TOL, F_DTYPE), d_min * REL_TOL)
        lat_better = valid_lat & (d_lat < d_min - tol_lat)
        d_min = tl.where(lat_better, d_lat, d_min)
        hit_is_lat = tl.where(lat_better, True, hit_is_lat)
        hit_surf = tl.where(lat_better, -1, hit_surf)
        hit_bc = tl.where(lat_better, BC_TRANSMISSION, hit_bc)

        loc_rx = tl.where(valid_lat, new_rx, loc_rx)
        loc_ry = tl.where(valid_lat, new_ry, loc_ry)
        loc_rz = tl.where(valid_lat, new_rz, loc_rz)
        curr_u = tl.where(is_lat, lat_u, curr_u)

        # Continue descending only if we entered a valid sub-universe
        still_desc = (is_univ & (fidx >= 0)) | (is_lat & (lat_u >= 0))
        lvl += 1

    return (
        found, mat_idx, lowest_cell, lowest_univ,
        d_min, hit_is_lat, hit_surf, hit_bc, hit_alb,
        hit_nx, hit_ny, hit_nz,
    )


@triton.jit
def _score_value(sc_code, flux_val, sig_f, sig_nf, sig_a, sig_s, sig_t):
    """Map an OpenMC score code to its tally contribution (float64)."""
    val = flux_val
    val = tl.where(sc_code == SCORE_FISSION, flux_val * sig_f, val)
    val = tl.where(sc_code == SCORE_NU_FISSION, flux_val * sig_nf, val)
    val = tl.where(sc_code == SCORE_ABSORPTION, flux_val * sig_a, val)
    val = tl.where(sc_code == SCORE_SCATTER, flux_val * sig_s, val)
    val = tl.where(sc_code == SCORE_TOTAL, flux_val * sig_t, val)
    return val


@triton.jit
def _score_tallies_step(
    active, pid,
    r0x, r0y, r0z, ux, uy, uz, seg_d, flux_factor,
    g, mat_idx, cell_idx, univ_idx,
    sig_f, sig_nf, sig_a, sig_s, sig_t,
    # Tally tables
    batch_buf_ptr,
    tally_est_ptr, tally_buf_off_ptr, tally_nvals_ptr, tally_stripes_ptr,
    tally_nsc_ptr, tally_scs_ptr, tally_sc_codes_ptr,
    tally_midx_ptr, tally_mstr_ptr,
    tally_eidx_ptr, tally_estr_ptr,
    tally_cidx_ptr, tally_cstr_ptr,
    tally_matidx_ptr, tally_matstr_ptr,
    tally_uidx_ptr, tally_ustr_ptr,
    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
    mesh_zunb_ptr,
    energy_lut_ptr, cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
    EST_MATCH: tl.constexpr,
    N_TALLIES: tl.constexpr,
    N_GROUPS: tl.constexpr,
    N_CELLS: tl.constexpr,
    N_MATS: tl.constexpr,
    N_UNIVS: tl.constexpr,
    HAS_MESH: tl.constexpr,
    INF_DIST: tl.constexpr,
    COINC_TOL: tl.constexpr,
):
    """Score all active tallies matching EST_MATCH for one particle step."""
    F_DTYPE = r0x.dtype
    one_v = tl.full(r0x.shape, 1.0, F_DTYPE)
    inf_v = tl.full(r0x.shape, INF_DIST, F_DTYPE)

    ti = 0
    while ti < N_TALLIES:
        t_est = tl.load(tally_est_ptr + ti)
        if t_est == EST_MATCH:
            t_off = tl.load(tally_buf_off_ptr + ti)
            t_nvals = tl.load(tally_nvals_ptr + ti)
            t_stripes = tl.load(tally_stripes_ptr + ti)
            t_nsc = tl.load(tally_nsc_ptr + ti)
            t_scs = tl.load(tally_scs_ptr + ti)

            t_midx = tl.load(tally_midx_ptr + ti)
            t_mstr = tl.load(tally_mstr_ptr + ti)
            t_eidx = tl.load(tally_eidx_ptr + ti)
            t_estr = tl.load(tally_estr_ptr + ti)
            t_cidx = tl.load(tally_cidx_ptr + ti)
            t_cstr = tl.load(tally_cstr_ptr + ti)
            t_matidx = tl.load(tally_matidx_ptr + ti)
            t_matstr = tl.load(tally_matstr_ptr + ti)
            t_uidx = tl.load(tally_uidx_ptr + ti)
            t_ustr = tl.load(tally_ustr_ptr + ti)

            # Stripe offset to avoid cross-SM atomic contention on small tallies
            stripe_off = tl.where(t_stripes > 1, (pid % t_stripes) * t_nvals, 0)
            base_ptr_off = t_off + stripe_off

            valid = active
            base_fbin = tl.zeros(r0x.shape, dtype=tl.int32)

            if t_eidx >= 0:
                eb = tl.load(energy_lut_ptr + t_eidx * N_GROUPS + g, mask=valid, other=-1)
                valid = valid & (eb >= 0)
                base_fbin = base_fbin + tl.where(valid, eb * t_estr, 0)

            if t_cidx >= 0:
                cb = tl.load(cell_lut_ptr + t_cidx * N_CELLS + cell_idx, mask=valid & (cell_idx >= 0), other=-1)
                valid = valid & (cb >= 0)
                base_fbin = base_fbin + tl.where(valid, cb * t_cstr, 0)

            if t_matidx >= 0:
                mb = tl.load(mat_lut_ptr + t_matidx * N_MATS + mat_idx, mask=valid & (mat_idx >= 0), other=-1)
                valid = valid & (mb >= 0)
                base_fbin = base_fbin + tl.where(valid, mb * t_matstr, 0)

            if t_uidx >= 0:
                ub = tl.load(univ_lut_ptr + t_uidx * N_UNIVS + univ_idx, mask=valid & (univ_idx >= 0), other=-1)
                valid = valid & (ub >= 0)
                base_fbin = base_fbin + tl.where(valid, ub * t_ustr, 0)

            if t_midx >= 0:
                if HAS_MESH:
                    mnx = tl.load(mesh_nx_ptr + t_midx)
                    mny = tl.load(mesh_ny_ptr + t_midx)
                    mnz = tl.load(mesh_nz_ptr + t_midx)
                    llx = tl.load(mesh_llx_ptr + t_midx)
                    lly = tl.load(mesh_lly_ptr + t_midx)
                    llz = tl.load(mesh_llz_ptr + t_midx)
                    urx = tl.load(mesh_urx_ptr + t_midx)
                    ury = tl.load(mesh_ury_ptr + t_midx)
                    urz = tl.load(mesh_urz_ptr + t_midx)
                    iwx = tl.load(mesh_iwx_ptr + t_midx)
                    iwy = tl.load(mesh_iwy_ptr + t_midx)
                    iwz = tl.load(mesh_iwz_ptr + t_midx)
                    zunb = tl.load(mesh_zunb_ptr + t_midx) != 0

                    if EST_MATCH == EST_COLLISION:
                        # Point location at r_end = r0 + seg_d * u
                        px = r0x + seg_d * ux
                        py = r0y + seg_d * uy
                        pz = r0z + seg_d * uz
                        ix = tl.math.floor((px - llx) * iwx).to(tl.int32)
                        iy = tl.math.floor((py - lly) * iwy).to(tl.int32)
                        iz = tl.where(zunb, 0, tl.math.floor((pz - llz) * iwz).to(tl.int32))
                        in_m = (
                            valid
                            & (ix >= 0) & (ix < mnx)
                            & (iy >= 0) & (iy < mny)
                            & (iz >= 0) & (iz < mnz)
                        )
                        mbin = iz * (mnx * mny) + iy * mnx + ix
                        fbin = base_fbin + mbin * t_mstr
                        si = 0
                        while si < t_nsc:
                            sc = tl.load(tally_sc_codes_ptr + t_scs + si)
                            sval = _score_value(sc, flux_factor, sig_f, sig_nf, sig_a, sig_s, sig_t)
                            tl.atomic_add(batch_buf_ptr + base_ptr_off + fbin * t_nsc + si, sval, mask=in_m)
                            si += 1
                    else:
                        # Track-length 3D Amanatides-Woo DDA traversal
                        ux_s = tl.where(ux != 0.0, ux, one_v)
                        uy_s = tl.where(uy != 0.0, uy, one_v)
                        uz_s = tl.where(uz != 0.0, uz, one_v)

                        tx0 = tl.where(ux != 0.0, (llx - r0x) / ux_s, tl.where((r0x >= llx) & (r0x <= urx), -inf_v, inf_v))
                        tx1 = tl.where(ux != 0.0, (urx - r0x) / ux_s, tl.where((r0x >= llx) & (r0x <= urx), inf_v, -inf_v))
                        tx_lo = tl.minimum(tx0, tx1)
                        tx_hi = tl.maximum(tx0, tx1)

                        ty0 = tl.where(uy != 0.0, (lly - r0y) / uy_s, tl.where((r0y >= lly) & (r0y <= ury), -inf_v, inf_v))
                        ty1 = tl.where(uy != 0.0, (ury - r0y) / uy_s, tl.where((r0y >= lly) & (r0y <= ury), inf_v, -inf_v))
                        ty_lo = tl.minimum(ty0, ty1)
                        ty_hi = tl.maximum(ty0, ty1)

                        if zunb:
                            t_enter = tl.maximum(tl.zeros_like(seg_d), tl.maximum(tx_lo, ty_lo))
                            t_exit = tl.minimum(seg_d, tl.minimum(tx_hi, ty_hi))
                        else:
                            tz0 = tl.where(uz != 0.0, (llz - r0z) / uz_s, tl.where((r0z >= llz) & (r0z <= urz), -inf_v, inf_v))
                            tz1 = tl.where(uz != 0.0, (urz - r0z) / uz_s, tl.where((r0z >= llz) & (r0z <= urz), inf_v, -inf_v))
                            tz_lo = tl.minimum(tz0, tz1)
                            tz_hi = tl.maximum(tz0, tz1)
                            t_enter = tl.maximum(tl.zeros_like(seg_d), tl.maximum(tx_lo, tl.maximum(ty_lo, tz_lo)))
                            t_exit = tl.minimum(seg_d, tl.minimum(tx_hi, tl.minimum(ty_hi, tz_hi)))

                        dda_act = valid & (t_exit > t_enter + COINC_TOL)

                        t_cur = t_enter
                        px0 = r0x + t_cur * ux
                        py0 = r0y + t_cur * uy
                        pz0 = r0z + t_cur * uz

                        fx_m = (px0 - llx) * iwx
                        fx_r = tl.math.floor(fx_m + 0.5)
                        ix = tl.where(
                            tl.abs(fx_m - fx_r) < COINC_TOL,
                            tl.where(ux >= 0.0, fx_r.to(tl.int32), fx_r.to(tl.int32) - 1),
                            tl.math.floor(fx_m).to(tl.int32),
                        )
                        ix = tl.maximum(0, tl.minimum(mnx - 1, ix))

                        fy_m = (py0 - lly) * iwy
                        fy_r = tl.math.floor(fy_m + 0.5)
                        iy = tl.where(
                            tl.abs(fy_m - fy_r) < COINC_TOL,
                            tl.where(uy >= 0.0, fy_r.to(tl.int32), fy_r.to(tl.int32) - 1),
                            tl.math.floor(fy_m).to(tl.int32),
                        )
                        iy = tl.maximum(0, tl.minimum(mny - 1, iy))

                        if zunb:
                            iz = tl.zeros(r0x.shape, dtype=tl.int32)
                        else:
                            fz_m = (pz0 - llz) * iwz
                            fz_r = tl.math.floor(fz_m + 0.5)
                            iz = tl.where(
                                tl.abs(fz_m - fz_r) < COINC_TOL,
                                tl.where(uz >= 0.0, fz_r.to(tl.int32), fz_r.to(tl.int32) - 1),
                                tl.math.floor(fz_m).to(tl.int32),
                            )
                            iz = tl.maximum(0, tl.minimum(mnz - 1, iz))

                        step_x = tl.where(ux >= 0.0, 1, -1).to(tl.int32)
                        step_y = tl.where(uy >= 0.0, 1, -1).to(tl.int32)
                        step_z = tl.where(uz >= 0.0, 1, -1).to(tl.int32)

                        wx = 1.0 / iwx
                        wy = 1.0 / iwy
                        wz = 1.0 / iwz

                        dt_x = tl.where(ux != 0.0, tl.abs(wx / ux_s), inf_v)
                        dt_y = tl.where(uy != 0.0, tl.abs(wy / uy_s), inf_v)
                        dt_z = tl.where((~zunb) & (uz != 0.0), tl.abs(wz / uz_s), inf_v)

                        bx = llx + tl.where(ux >= 0.0, (ix + 1).to(F_DTYPE), ix.to(F_DTYPE)) * wx
                        by = lly + tl.where(uy >= 0.0, (iy + 1).to(F_DTYPE), iy.to(F_DTYPE)) * wy
                        bz = llz + tl.where(uz >= 0.0, (iz + 1).to(F_DTYPE), iz.to(F_DTYPE)) * wz

                        t_nx = tl.where(ux != 0.0, (bx - r0x) / ux_s, inf_v)
                        t_ny = tl.where(uy != 0.0, (by - r0y) / uy_s, inf_v)
                        t_nz = tl.where((~zunb) & (uz != 0.0), (bz - r0z) / uz_s, inf_v)

                        t_nx = tl.where(t_nx <= t_cur, t_cur + dt_x, t_nx)
                        t_ny = tl.where(t_ny <= t_cur, t_cur + dt_y, t_ny)
                        t_nz = tl.where(t_nz <= t_cur, t_cur + dt_z, t_nz)

                        dda_iter = 0
                        while tl.sum(dda_act.to(tl.int32), axis=0) > 0:
                            t_next = tl.minimum(t_exit, tl.minimum(t_nx, tl.minimum(t_ny, t_nz)))
                            sub_d = tl.maximum(tl.zeros_like(t_cur), t_next - t_cur)
                            sub_flux = flux_factor * sub_d.to(tl.float64)

                            in_bounds = (
                                dda_act
                                & (ix >= 0) & (ix < mnx)
                                & (iy >= 0) & (iy < mny)
                                & (iz >= 0) & (iz < mnz)
                                & (sub_d > 0.0)
                            )
                            mbin = iz * (mnx * mny) + iy * mnx + ix
                            fbin = base_fbin + mbin * t_mstr

                            si = 0
                            while si < t_nsc:
                                sc = tl.load(tally_sc_codes_ptr + t_scs + si)
                                sval = _score_value(sc, sub_flux, sig_f, sig_nf, sig_a, sig_s, sig_t)
                                tl.atomic_add(batch_buf_ptr + base_ptr_off + fbin * t_nsc + si, sval, mask=in_bounds)
                                si += 1

                            t_cur = t_next
                            step_x_now = t_nx <= t_next + COINC_TOL
                            step_y_now = (~step_x_now) & (t_ny <= t_next + COINC_TOL)
                            step_z_now = (~step_x_now) & (~step_y_now) & (t_nz <= t_next + COINC_TOL)

                            ix = tl.where(dda_act & step_x_now, ix + step_x, ix)
                            t_nx = tl.where(dda_act & step_x_now, t_nx + dt_x, t_nx)
                            iy = tl.where(dda_act & step_y_now, iy + step_y, iy)
                            t_ny = tl.where(dda_act & step_y_now, t_ny + dt_y, t_ny)
                            iz = tl.where(dda_act & step_z_now, iz + step_z, iz)
                            t_nz = tl.where(dda_act & step_z_now, t_nz + dt_z, t_nz)

                            dda_iter += 1
                            dda_act = (
                                dda_act
                                & (dda_iter < 256)
                                & (t_cur < t_exit - COINC_TOL)
                                & (ix >= 0) & (ix < mnx)
                                & (iy >= 0) & (iy < mny)
                                & (iz >= 0) & (iz < mnz)
                            )
            else:
                # Non-mesh tally: direct striped atomic_add (or block reduction for single-bin global)
                if EST_MATCH == EST_TRACKLENGTH:
                    eff_flux = flux_factor * seg_d.to(tl.float64)
                else:
                    eff_flux = flux_factor
                is_global_only = (t_eidx < 0) & (t_cidx < 0) & (t_matidx < 0) & (t_uidx < 0)
                si = 0
                while si < t_nsc:
                    sc = tl.load(tally_sc_codes_ptr + t_scs + si)
                    sval = _score_value(sc, eff_flux, sig_f, sig_nf, sig_a, sig_s, sig_t)
                    if is_global_only:
                        bsum = tl.sum(tl.where(valid, sval, 0.0), axis=0)
                        tl.atomic_add(batch_buf_ptr + base_ptr_off + si, bsum)
                    else:
                        tl.atomic_add(batch_buf_ptr + base_ptr_off + base_fbin * t_nsc + si, sval, mask=valid)
                    si += 1
        ti += 1


@triton.jit(do_not_specialize=["n_particles", "base_seed", "gen_id"])
def seed_rng_kernel(rng_ptr, n_particles, base_seed, gen_id, BLOCK: tl.constexpr):
    """Initialize independent 64-bit RNG states on GPU via SplitMix64."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_particles
    c1 = tl.full([], 0x9E3779B97F4A7C15, tl.uint64)
    c2 = tl.full([], 0xBF58476D1CE4E5B9, tl.uint64)
    c3 = tl.full([], 0x94D049BB133111EB, tl.uint64)
    z = (
        offs.to(tl.uint64)
        + tl.full([], base_seed, tl.uint64) * c1
        + (tl.full([], gen_id, tl.uint64) + tl.full([], 1, tl.uint64)) * c2
    )
    z = (z ^ (z >> tl.full([], 30, tl.uint64))) * c2
    z = (z ^ (z >> tl.full([], 27, tl.uint64))) * c3
    z = z ^ (z >> tl.full([], 31, tl.uint64))
    tl.store(rng_ptr + offs, z, mask=mask)


@triton.jit(do_not_specialize=["n_points", "root_universe_idx"])
def find_cell_batch_kernel(
    rx_ptr, ry_ptr, rz_ptr, ux_ptr, uy_ptr, uz_ptr,
    out_cell_ptr, out_mat_ptr, out_found_ptr,
    n_points, root_universe_idx,
    surf_type_ptr, surf_bc_ptr, surf_albedo_ptr,
    surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
    cell_fill_type_ptr, cell_fill_idx_ptr,
    cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
    cell_surf_start_ptr, cell_surf_count_ptr, cell_surfs_ptr,
    cell_tx_ptr, cell_ty_ptr, cell_tz_ptr,
    univ_cell_start_ptr, univ_cell_count_ptr, univ_cells_ptr,
    lat_nx_ptr, lat_ny_ptr, lat_nz_ptr, lat_is_3d_ptr,
    lat_llx_ptr, lat_lly_ptr, lat_llz_ptr,
    lat_px_ptr, lat_py_ptr, lat_pz_ptr,
    lat_outer_ptr, lat_offset_ptr, lat_univs_ptr,
    MAX_LEVELS: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Locate cell and material for a batch of 3D points (for geometry verification)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_points

    rx = tl.load(rx_ptr + offs, mask=mask, other=0.0)
    ry = tl.load(ry_ptr + offs, mask=mask, other=0.0)
    rz = tl.load(rz_ptr + offs, mask=mask, other=0.0)
    ux = tl.load(ux_ptr + offs, mask=mask, other=1.0)
    uy = tl.load(uy_ptr + offs, mask=mask, other=0.0)
    uz = tl.load(uz_ptr + offs, mask=mask, other=0.0)

    INF_DIST: tl.constexpr = 1.0e30 if USE_FP64 else 1.0e20
    COINC_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 1.0e-5
    SENSE_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 0.0
    REL_TOL: tl.constexpr = 1.0e-12 if USE_FP64 else 1.0e-5
    last_surf = tl.full([BLOCK], -1, tl.int32)

    found, mat_idx, lowest_cell, _, _, _, _, _, _, _, _, _ = _locate_and_distance(
        rx, ry, rz, ux, uy, uz,
        mask, last_surf, root_universe_idx,
        surf_type_ptr, surf_bc_ptr, surf_albedo_ptr,
        surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
        cell_fill_type_ptr, cell_fill_idx_ptr,
        cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
        cell_surf_start_ptr, cell_surf_count_ptr, cell_surfs_ptr,
        cell_tx_ptr, cell_ty_ptr, cell_tz_ptr,
        univ_cell_start_ptr, univ_cell_count_ptr, univ_cells_ptr,
        lat_nx_ptr, lat_ny_ptr, lat_nz_ptr, lat_is_3d_ptr,
        lat_llx_ptr, lat_lly_ptr, lat_llz_ptr,
        lat_px_ptr, lat_py_ptr, lat_pz_ptr,
        lat_outer_ptr, lat_offset_ptr, lat_univs_ptr,
        MAX_LEVELS, INF_DIST, COINC_TOL, SENSE_TOL, REL_TOL,
    )
    tl.store(out_cell_ptr + offs, lowest_cell, mask=mask)
    tl.store(out_mat_ptr + offs, mat_idx, mask=mask)
    tl.store(out_found_ptr + offs, found.to(tl.int32), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_particles", "bx0", "by0", "bz0", "bx1", "by1", "bz1",
        "only_fissionable", "root_universe_idx",
    ]
)
def init_box_source_kernel(
    rx_ptr, ry_ptr, rz_ptr, ux_ptr, uy_ptr, uz_ptr, g_ptr, wgt_ptr, rng_ptr,
    n_particles,
    bx0, by0, bz0, bx1, by1, bz1,
    only_fissionable,
    root_universe_idx,
    # Geometry tables
    surf_type_ptr, surf_bc_ptr, surf_albedo_ptr,
    surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
    cell_fill_type_ptr, cell_fill_idx_ptr,
    cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
    cell_surf_start_ptr, cell_surf_count_ptr, cell_surfs_ptr,
    cell_tx_ptr, cell_ty_ptr, cell_tz_ptr,
    univ_cell_start_ptr, univ_cell_count_ptr, univ_cells_ptr,
    lat_nx_ptr, lat_ny_ptr, lat_nz_ptr, lat_is_3d_ptr,
    lat_llx_ptr, lat_lly_ptr, lat_llz_ptr,
    lat_px_ptr, lat_py_ptr, lat_pz_ptr,
    lat_outer_ptr, lat_offset_ptr, lat_univs_ptr,
    xs_fissionable_ptr, xs_chi_cdf_ptr,
    N_GROUPS: tl.constexpr,
    MAX_LEVELS: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Sample initial uniform Box source (with optional fissionable constraint) on GPU."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_particles

    F_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    INF_DIST: tl.constexpr = 1.0e30 if USE_FP64 else 1.0e20
    COINC_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 1.0e-5
    SENSE_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 0.0
    REL_TOL: tl.constexpr = 1.0e-12 if USE_FP64 else 1.0e-5
    TWO_PI: tl.constexpr = 6.283185307179586

    rng = tl.load(rng_ptr + offs, mask=mask, other=tl.full([], 1, tl.uint64))

    rx = tl.zeros([BLOCK], dtype=F_DTYPE)
    ry = tl.zeros([BLOCK], dtype=F_DTYPE)
    rz = tl.zeros([BLOCK], dtype=F_DTYPE)
    mat_accepted = tl.zeros([BLOCK], dtype=tl.int32)
    need = mask
    last_surf = tl.full([BLOCK], -1, tl.int32)
    dummy_ux = tl.full([BLOCK], 1.0, F_DTYPE)
    dummy_uy = tl.zeros([BLOCK], dtype=F_DTYPE)
    dummy_uz = tl.zeros([BLOCK], dtype=F_DTYPE)

    tries = 0
    while (tl.sum(need.to(tl.int32), axis=0) > 0) & (tries < 256):
        rng, u1 = _pcg64_next(rng, USE_FP64)
        rng, u2 = _pcg64_next(rng, USE_FP64)
        rng, u3 = _pcg64_next(rng, USE_FP64)
        cx = bx0 + u1 * (bx1 - bx0)
        cy = by0 + u2 * (by1 - by0)
        cz = bz0 + u3 * (bz1 - bz0)

        found, midx, _, _, _, _, _, _, _, _, _, _ = _locate_and_distance(
            cx, cy, cz, dummy_ux, dummy_uy, dummy_uz,
            need, last_surf, root_universe_idx,
            surf_type_ptr, surf_bc_ptr, surf_albedo_ptr,
            surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
            cell_fill_type_ptr, cell_fill_idx_ptr,
            cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
            cell_surf_start_ptr, cell_surf_count_ptr, cell_surfs_ptr,
            cell_tx_ptr, cell_ty_ptr, cell_tz_ptr,
            univ_cell_start_ptr, univ_cell_count_ptr, univ_cells_ptr,
            lat_nx_ptr, lat_ny_ptr, lat_nz_ptr, lat_is_3d_ptr,
            lat_llx_ptr, lat_lly_ptr, lat_llz_ptr,
            lat_px_ptr, lat_py_ptr, lat_pz_ptr,
            lat_outer_ptr, lat_offset_ptr, lat_univs_ptr,
            MAX_LEVELS, INF_DIST, COINC_TOL, SENSE_TOL, REL_TOL,
        )

        if only_fissionable != 0:
            is_fiss = tl.load(xs_fissionable_ptr + tl.maximum(midx, 0), mask=need & found & (midx >= 0), other=0) != 0
            accept = need & found & (midx >= 0) & is_fiss
        else:
            accept = need & found

        rx = tl.where(accept, cx, rx)
        ry = tl.where(accept, cy, ry)
        rz = tl.where(accept, cz, rz)
        mat_accepted = tl.where(accept, tl.maximum(midx, 0), mat_accepted)
        need = need & (~accept)
        tries += 1

    # Isotropic direction
    rng, xi_mu = _pcg64_next(rng, USE_FP64)
    rng, xi_phi = _pcg64_next(rng, USE_FP64)
    mu = 2.0 * xi_mu - 1.0
    sin_t = tl.math.sqrt(tl.maximum(tl.zeros([BLOCK], dtype=F_DTYPE), 1.0 - mu * mu))
    phi = TWO_PI * xi_phi
    ux = mu
    uy = sin_t * tl.math.cos(phi)
    uz = sin_t * tl.math.sin(phi)

    # Sample initial energy group from material fission spectrum chi (or group 0 if non-fissionable)
    rng, xi_g = _pcg64_next(rng, USE_FP64)
    g_out = tl.zeros([BLOCK], dtype=tl.int32)
    if only_fissionable != 0:
        g_found = tl.zeros([BLOCK], dtype=tl.int1)
        for gg in tl.static_range(N_GROUPS):
            cdf_v = tl.load(
                xs_chi_cdf_ptr + mat_accepted * (N_GROUPS * N_GROUPS) + gg,
                mask=mask, other=1.0,
            )
            hit = (~g_found) & (xi_g <= cdf_v)
            g_out = tl.where(hit, gg, g_out)
            g_found = g_found | hit

    tl.store(rx_ptr + offs, rx, mask=mask)
    tl.store(ry_ptr + offs, ry, mask=mask)
    tl.store(rz_ptr + offs, rz, mask=mask)
    tl.store(ux_ptr + offs, ux, mask=mask)
    tl.store(uy_ptr + offs, uy, mask=mask)
    tl.store(uz_ptr + offs, uz, mask=mask)
    tl.store(g_ptr + offs, g_out, mask=mask)
    tl.store(wgt_ptr + offs, tl.full([BLOCK], 1.0, F_DTYPE), mask=mask)
    tl.store(rng_ptr + offs, rng, mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_active", "keff_scalar", "max_particle_events",
        "root_universe_idx", "fiss_capacity",
    ]
)
def transport_chunk_kernel(
    # Active particle indirection
    active_idx_ptr, n_active,
    # Particle SoA state
    rx_ptr, ry_ptr, rz_ptr,
    ux_ptr, uy_ptr, uz_ptr,
    g_ptr, wgt_ptr, rng_ptr,
    alive_ptr, last_surf_ptr, n_events_ptr,
    # Simulation parameters
    keff_scalar, max_particle_events,
    root_universe_idx,
    # Global batch tallies [4]: k_col, k_abs, k_tl, leak (float64)
    global_batch_ptr,
    # Diagnostics [2]: lost_count, max_event_kills (int32)
    diag_ptr,
    # Fission bank
    fiss_rx_ptr, fiss_ry_ptr, fiss_rz_ptr,
    fiss_ux_ptr, fiss_uy_ptr, fiss_uz_ptr,
    fiss_g_ptr, fiss_wgt_ptr,
    fiss_count_ptr, fiss_capacity,
    # Geometry tables
    surf_type_ptr, surf_bc_ptr, surf_albedo_ptr,
    surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
    cell_fill_type_ptr, cell_fill_idx_ptr,
    cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
    cell_surf_start_ptr, cell_surf_count_ptr, cell_surfs_ptr,
    cell_tx_ptr, cell_ty_ptr, cell_tz_ptr,
    univ_cell_start_ptr, univ_cell_count_ptr, univ_cells_ptr,
    lat_nx_ptr, lat_ny_ptr, lat_nz_ptr, lat_is_3d_ptr,
    lat_llx_ptr, lat_lly_ptr, lat_llz_ptr,
    lat_px_ptr, lat_py_ptr, lat_pz_ptr,
    lat_outer_ptr, lat_offset_ptr, lat_univs_ptr,
    # MGXS tables
    xs_total_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr, xs_scatt_ptr,
    xs_wmult_ptr, xs_fissionable_ptr, xs_scatt_cdf_ptr, xs_chi_cdf_ptr,
    # Tally tables
    batch_buf_ptr,
    tally_est_ptr, tally_buf_off_ptr, tally_nvals_ptr, tally_stripes_ptr,
    tally_nsc_ptr, tally_scs_ptr, tally_sc_codes_ptr,
    tally_midx_ptr, tally_mstr_ptr,
    tally_eidx_ptr, tally_estr_ptr,
    tally_cidx_ptr, tally_cstr_ptr,
    tally_matidx_ptr, tally_matstr_ptr,
    tally_uidx_ptr, tally_ustr_ptr,
    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
    mesh_zunb_ptr,
    energy_lut_ptr, cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
    # Compile-time constants
    N_GROUPS: tl.constexpr,
    N_CELLS: tl.constexpr,
    N_MATS: tl.constexpr,
    N_UNIVS: tl.constexpr,
    N_TALLIES: tl.constexpr,
    MAX_LEVELS: tl.constexpr,
    STEPS_PER_CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_FP64: tl.constexpr,
    IS_EIGENVALUE: tl.constexpr,
    SCORE_TALLIES: tl.constexpr,
    HAS_MESH: tl.constexpr,
    HAS_COLL_TALLY: tl.constexpr,
    SURVIVAL_BIASING: tl.constexpr,
):
    """Chunked event-based multi-group transport kernel (register-resident across steps)."""
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    in_range = lane < n_active
    pidx = tl.load(active_idx_ptr + lane, mask=in_range, other=0)

    F_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    INF_DIST: tl.constexpr = 1.0e30 if USE_FP64 else 1.0e20
    COINC_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 1.0e-5
    SENSE_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 0.0
    REL_TOL: tl.constexpr = 1.0e-12 if USE_FP64 else 1.0e-5
    REFL_BUMP: tl.constexpr = 0.0 if USE_FP64 else 1.0e-5
    TWO_PI: tl.constexpr = 6.283185307179586

    # Load particle state into registers
    rx = tl.load(rx_ptr + pidx, mask=in_range, other=0.0)
    ry = tl.load(ry_ptr + pidx, mask=in_range, other=0.0)
    rz = tl.load(rz_ptr + pidx, mask=in_range, other=0.0)
    ux = tl.load(ux_ptr + pidx, mask=in_range, other=1.0)
    uy = tl.load(uy_ptr + pidx, mask=in_range, other=0.0)
    uz = tl.load(uz_ptr + pidx, mask=in_range, other=0.0)
    g = tl.load(g_ptr + pidx, mask=in_range, other=0)
    wgt = tl.load(wgt_ptr + pidx, mask=in_range, other=0.0)
    rng = tl.load(rng_ptr + pidx, mask=in_range, other=tl.full([], 1, tl.uint64))
    alive = in_range & (tl.load(alive_ptr + pidx, mask=in_range, other=0) != 0)
    last_surf = tl.load(last_surf_ptr + pidx, mask=in_range, other=-1)
    n_events = tl.load(n_events_ptr + pidx, mask=in_range, other=0)

    # Per-thread FP64 accumulators for global tallies
    acc_kcol = tl.zeros([BLOCK], dtype=tl.float64)
    acc_kabs = tl.zeros([BLOCK], dtype=tl.float64)
    acc_ktl = tl.zeros([BLOCK], dtype=tl.float64)
    acc_leak = tl.zeros([BLOCK], dtype=tl.float64)
    acc_lost = tl.zeros([BLOCK], dtype=tl.int32)
    acc_maxev = tl.zeros([BLOCK], dtype=tl.int32)

    inv_keff = (1.0 / keff_scalar)
    zero_f = tl.zeros([BLOCK], dtype=F_DTYPE)
    one_f = tl.full([BLOCK], 1.0, F_DTYPE)
    inf_f = tl.full([BLOCK], INF_DIST, F_DTYPE)

    step = 0
    while (step < STEPS_PER_CHUNK) & (tl.sum(alive.to(tl.int32), axis=0) > 0):
        # 1. Locate cell & compute distance to boundary
        (
            found, mat_idx, lowest_cell, lowest_univ,
            d_bound, hit_is_lat, hit_surf, hit_bc, hit_alb,
            hit_nx, hit_ny, hit_nz,
        ) = _locate_and_distance(
            rx, ry, rz, ux, uy, uz,
            alive, last_surf, root_universe_idx,
            surf_type_ptr, surf_bc_ptr, surf_albedo_ptr,
            surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
            cell_fill_type_ptr, cell_fill_idx_ptr,
            cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
            cell_surf_start_ptr, cell_surf_count_ptr, cell_surfs_ptr,
            cell_tx_ptr, cell_ty_ptr, cell_tz_ptr,
            univ_cell_start_ptr, univ_cell_count_ptr, univ_cells_ptr,
            lat_nx_ptr, lat_ny_ptr, lat_nz_ptr, lat_is_3d_ptr,
            lat_llx_ptr, lat_lly_ptr, lat_llz_ptr,
            lat_px_ptr, lat_py_ptr, lat_pz_ptr,
            lat_outer_ptr, lat_offset_ptr, lat_univs_ptr,
            MAX_LEVELS, INF_DIST, COINC_TOL, SENSE_TOL, REL_TOL,
        )

        # Mark lost particles
        lost_now = alive & (~found)
        acc_lost = acc_lost + lost_now.to(tl.int32)
        alive = alive & found

        # 2. Fetch macroscopic XS for (mat_idx, g)
        has_mat = alive & (mat_idx >= 0)
        xs_idx = tl.where(has_mat, mat_idx * N_GROUPS + g, 0)
        sig_t = tl.load(xs_total_ptr + xs_idx, mask=has_mat, other=0.0)
        sig_a = tl.load(xs_abs_ptr + xs_idx, mask=has_mat, other=0.0)
        sig_f = tl.load(xs_fiss_ptr + xs_idx, mask=has_mat, other=0.0)
        sig_nf = tl.load(xs_nufiss_ptr + xs_idx, mask=has_mat, other=0.0)
        sig_s = tl.load(xs_scatt_ptr + xs_idx, mask=has_mat, other=0.0)

        # 3. Sample distance to collision
        rng, xi_d = _pcg64_next(rng, USE_FP64)
        sig_t_pos = has_mat & (sig_t > 0.0)
        d_coll = tl.where(
            sig_t_pos,
            -tl.math.log(xi_d) / tl.where(sig_t_pos, sig_t, one_f),
            inf_f,
        )

        is_boundary = alive & (d_bound <= d_coll)
        is_collision = alive & (~is_boundary)
        d_step = tl.where(is_boundary, d_bound, d_coll)

        # 4. Track-length estimators (global k_tl + user tallies)
        wgt64 = wgt.to(tl.float64)
        d64 = d_step.to(tl.float64)
        sig_t64 = sig_t.to(tl.float64)
        sig_a64 = sig_a.to(tl.float64)
        sig_f64 = sig_f.to(tl.float64)
        sig_nf64 = sig_nf.to(tl.float64)
        sig_s64 = sig_s.to(tl.float64)

        if IS_EIGENVALUE:
            acc_ktl = tl.where(has_mat, acc_ktl + wgt64 * d64 * sig_nf64, acc_ktl)

        if SCORE_TALLIES:
            _score_tallies_step(
                has_mat, pid,
                rx, ry, rz, ux, uy, uz, d_step, wgt64,
                g, mat_idx, lowest_cell, lowest_univ,
                sig_f64, sig_nf64, sig_a64, sig_s64, sig_t64,
                batch_buf_ptr,
                tally_est_ptr, tally_buf_off_ptr, tally_nvals_ptr, tally_stripes_ptr,
                tally_nsc_ptr, tally_scs_ptr, tally_sc_codes_ptr,
                tally_midx_ptr, tally_mstr_ptr,
                tally_eidx_ptr, tally_estr_ptr,
                tally_cidx_ptr, tally_cstr_ptr,
                tally_matidx_ptr, tally_matstr_ptr,
                tally_uidx_ptr, tally_ustr_ptr,
                mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
                mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
                mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
                mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
                mesh_zunb_ptr,
                energy_lut_ptr, cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
                EST_TRACKLENGTH, N_TALLIES, N_GROUPS, N_CELLS, N_MATS, N_UNIVS,
                HAS_MESH, INF_DIST, COINC_TOL,
            )

        # Surface normal projection (used by FP32 collision guard & reflective/white BCs)
        n2 = hit_nx * hit_nx + hit_ny * hit_ny + hit_nz * hit_nz
        n2_s = tl.where(n2 > 0.0, n2, one_f)
        un_dot = ux * hit_nx + uy * hit_ny + uz * hit_nz

        # 5. Advance position (exact distance in FP64; in FP32 guard near-boundary collisions
        # so r + d_coll * u never rounds to f(r) == 0 on a CSG surface)
        if not USE_FP64:
            u_n_hat = tl.abs(un_dot) / tl.math.sqrt(n2_s)
            guard_d = 1.0e-5 / tl.maximum(u_n_hat, 1.0e-3)
            d_coll_safe = tl.where(
                is_collision & (~hit_is_lat) & (d_bound < inf_f),
                tl.minimum(d_step, tl.maximum(zero_f, d_bound - guard_d)),
                d_step,
            )
            is_rw_pre = is_boundary & ((hit_bc == BC_REFLECTIVE) | (hit_bc == BC_WHITE))
            d_adv = tl.where(
                is_collision,
                d_coll_safe,
                tl.where(is_rw_pre, tl.maximum(zero_f, d_step - 5.0e-6), d_step),
            )
        else:
            d_adv = d_step
        r0x = rx
        r0y = ry
        r0z = rz
        rx = tl.where(alive, rx + d_adv * ux, rx)
        ry = tl.where(alive, ry + d_adv * uy, ry)
        rz = tl.where(alive, rz + d_adv * uz, rz)

        # 6A. Handle boundary crossings
        is_vac = is_boundary & (hit_bc == BC_VACUUM)
        is_refl = is_boundary & (hit_bc == BC_REFLECTIVE)
        is_white = is_boundary & (hit_bc == BC_WHITE)
        is_trans = is_boundary & (hit_bc == BC_TRANSMISSION)

        acc_leak = tl.where(is_vac, acc_leak + wgt64, acc_leak)
        alive = alive & (~is_vac)

        # Reflective BC: u' = u - 2*(u.n)/(n.n)*n, renormalized
        scale_r = 2.0 * un_dot / n2_s
        rux = ux - scale_r * hit_nx
        ruy = uy - scale_r * hit_ny
        ruz = uz - scale_r * hit_nz
        rnorm = tl.math.sqrt(tl.maximum(rux * rux + ruy * ruy + ruz * ruz, 1.0e-30))
        ux = tl.where(is_refl, rux / rnorm, ux)
        uy = tl.where(is_refl, ruy / rnorm, uy)
        uz = tl.where(is_refl, ruz / rnorm, uz)
        wgt = tl.where(is_refl, wgt * hit_alb, wgt)

        # White BC: cosine-distributed diffuse reflection into inward hemisphere
        if tl.sum(is_white.to(tl.int32), axis=0) > 0:
            rng, xw1 = _pcg64_next(rng, USE_FP64)
            rng, xw2 = _pcg64_next(rng, USE_FP64)
            nnorm = tl.math.sqrt(n2_s)
            wnx = hit_nx / nnorm
            wny = hit_ny / nnorm
            wnz = hit_nz / nnorm
            # Inward normal opposite to incoming u.n
            flip = tl.where(un_dot >= 0.0, -one_f, one_f)
            wnx = wnx * flip
            wny = wny * flip
            wnz = wnz * flip
            mu_w = tl.math.sqrt(xw1)
            sin_w = tl.math.sqrt(tl.maximum(zero_f, 1.0 - xw1))
            phi_w = TWO_PI * xw2
            cphi = tl.math.cos(phi_w)
            sphi = tl.math.sin(phi_w)
            # Construct orthonormal basis around (wnx, wny, wnz)
            use_x = tl.abs(wnx) < 0.9
            tx = tl.where(use_x, one_f, zero_f)
            ty = tl.where(use_x, zero_f, one_f)
            tz = zero_f
            # b1 = normalize(t x n)
            b1x = ty * wnz - tz * wny
            b1y = tz * wnx - tx * wnz
            b1z = tx * wny - ty * wnx
            b1n = tl.math.sqrt(tl.maximum(b1x * b1x + b1y * b1y + b1z * b1z, 1.0e-30))
            b1x = b1x / b1n
            b1y = b1y / b1n
            b1z = b1z / b1n
            # b2 = n x b1
            b2x = wny * b1z - wnz * b1y
            b2y = wnz * b1x - wnx * b1z
            b2z = wnx * b1y - wny * b1x
            wux = mu_w * wnx + sin_w * (cphi * b1x + sphi * b2x)
            wuy = mu_w * wny + sin_w * (cphi * b1y + sphi * b2y)
            wuz = mu_w * wnz + sin_w * (cphi * b1z + sphi * b2z)
            ux = tl.where(is_white, wux, ux)
            uy = tl.where(is_white, wuy, uy)
            uz = tl.where(is_white, wuz, uz)
            wgt = tl.where(is_white, wgt * hit_alb, wgt)

        # In FP32, nudge reflected particles slightly along inward normal so a short
        # subsequent collision never leaves r 1 ULP outside a reflective boundary.
        if not USE_FP64:
            is_rw = is_refl | is_white
            inv_nn = 1.0 / tl.math.sqrt(n2_s)
            in_sign = tl.where(un_dot >= 0.0, -one_f, one_f)
            rx = tl.where(is_rw, rx + REFL_BUMP * in_sign * hit_nx * inv_nn, rx)
            ry = tl.where(is_rw, ry + REFL_BUMP * in_sign * hit_ny * inv_nn, ry)
            rz = tl.where(is_rw, rz + REFL_BUMP * in_sign * hit_nz * inv_nn, rz)

        # Update last_surf: keep hit_surf for CSG surface crossings, clear on lattice or collision
        last_surf = tl.where(
            alive,
            tl.where(is_boundary & (~hit_is_lat), hit_surf, -1),
            last_surf,
        )

        # 6B. Handle collisions
        if tl.sum(is_collision.to(tl.int32), axis=0) > 0:
            sig_t64_s = tl.where(sig_t64 > 0.0, sig_t64, 1.0)
            sig_a64_s = tl.where(sig_a64 > 0.0, sig_a64, 1.0)

            if IS_EIGENVALUE:
                acc_kcol = tl.where(is_collision, acc_kcol + wgt64 * sig_nf64 / sig_t64_s, acc_kcol)

            if SCORE_TALLIES and HAS_COLL_TALLY:
                coll_flux = wgt64 / sig_t64_s
                _score_tallies_step(
                    is_collision, pid,
                    r0x, r0y, r0z, ux, uy, uz, d_step, coll_flux,
                    g, mat_idx, lowest_cell, lowest_univ,
                    sig_f64, sig_nf64, sig_a64, sig_s64, sig_t64,
                    batch_buf_ptr,
                    tally_est_ptr, tally_buf_off_ptr, tally_nvals_ptr, tally_stripes_ptr,
                    tally_nsc_ptr, tally_scs_ptr, tally_sc_codes_ptr,
                    tally_midx_ptr, tally_mstr_ptr,
                    tally_eidx_ptr, tally_estr_ptr,
                    tally_cidx_ptr, tally_cstr_ptr,
                    tally_matidx_ptr, tally_matstr_ptr,
                    tally_uidx_ptr, tally_ustr_ptr,
                    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
                    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
                    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
                    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
                    mesh_zunb_ptr,
                    energy_lut_ptr, cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
                    EST_COLLISION, N_TALLIES, N_GROUPS, N_CELLS, N_MATS, N_UNIVS,
                    HAS_MESH, INF_DIST, COINC_TOL,
                )

            # Fission bank generation (eigenvalue mode)
            if IS_EIGENVALUE:
                is_fiss_coll = is_collision & (sig_nf > 0.0)
                nu_t = tl.where(
                    is_fiss_coll,
                    (wgt64 * inv_keff) * (sig_nf64 / sig_t64_s),
                    0.0,
                )
                nu_floor = tl.math.floor(nu_t).to(tl.int32)
                rng, xi_nu = _pcg64_next(rng, USE_FP64)
                nu = tl.where(
                    is_fiss_coll,
                    nu_floor + (xi_nu.to(tl.float64) <= (nu_t - nu_floor.to(tl.float64))).to(tl.int32),
                    0,
                )

                # Block-level reservation in fission bank (1 atomic_add per block!)
                block_nu = tl.sum(nu, axis=0)
                if block_nu > 0:
                    base_slot = tl.atomic_add(fiss_count_ptr, block_nu)
                    local_off = tl.cumsum(nu, axis=0) - nu
                    slot_start = base_slot + local_off

                    # Emit sites iteratively up to max(nu) in block
                    k_site = 0
                    emit_m = k_site < nu
                    while tl.sum(emit_m.to(tl.int32), axis=0) > 0:
                        slot = slot_start + k_site
                        can_store = emit_m & (slot < fiss_capacity)

                        rng, xfm = _pcg64_next(rng, USE_FP64)
                        rng, xfp = _pcg64_next(rng, USE_FP64)
                        rng, xfg = _pcg64_next(rng, USE_FP64)

                        fmu = 2.0 * xfm - 1.0
                        fsin = tl.math.sqrt(tl.maximum(zero_f, 1.0 - fmu * fmu))
                        fphi = TWO_PI * xfp
                        fux = fmu
                        fuy = fsin * tl.math.cos(fphi)
                        fuz = fsin * tl.math.sin(fphi)

                        # Sample outgoing fission group from chi_cdf[mat, g, :]
                        fg_out = tl.zeros([BLOCK], dtype=tl.int32)
                        fg_done = tl.zeros([BLOCK], dtype=tl.int1)
                        chi_row = tl.where(can_store, (mat_idx * N_GROUPS + g) * N_GROUPS, 0)
                        for gg in tl.static_range(N_GROUPS):
                            ccdf = tl.load(xs_chi_cdf_ptr + chi_row + gg, mask=can_store, other=1.0)
                            hit_g = (~fg_done) & (xfg <= ccdf)
                            fg_out = tl.where(hit_g, gg, fg_out)
                            fg_done = fg_done | hit_g

                        tl.store(fiss_rx_ptr + slot, rx, mask=can_store)
                        tl.store(fiss_ry_ptr + slot, ry, mask=can_store)
                        tl.store(fiss_rz_ptr + slot, rz, mask=can_store)
                        tl.store(fiss_ux_ptr + slot, fux, mask=can_store)
                        tl.store(fiss_uy_ptr + slot, fuy, mask=can_store)
                        tl.store(fiss_uz_ptr + slot, fuz, mask=can_store)
                        tl.store(fiss_g_ptr + slot, fg_out, mask=can_store)
                        tl.store(fiss_wgt_ptr + slot, one_f, mask=can_store)

                        k_site += 1
                        emit_m = k_site < nu

            # Absorption (analog vs survival biasing)
            if SURVIVAL_BIASING:
                wgt_abs = tl.where(is_collision & (sig_a > 0.0), wgt64 * sig_a64 / sig_t64_s, 0.0)
                if IS_EIGENVALUE:
                    acc_kabs = tl.where(
                        is_collision & (sig_a > 0.0),
                        acc_kabs + wgt_abs * sig_nf64 / sig_a64_s,
                        acc_kabs,
                    )
                wgt = tl.where(is_collision & (sig_a > 0.0), (wgt64 - wgt_abs).to(F_DTYPE), wgt)
                # Russian roulette (OpenMC defaults: cutoff=0.25, survive=1.0)
                do_rr = is_collision & (wgt < 0.25)
                rng, xi_rr = _pcg64_next(rng, USE_FP64)
                surv_rr = xi_rr < wgt
                wgt = tl.where(do_rr, tl.where(surv_rr, one_f, zero_f), wgt)
                alive = tl.where(do_rr, surv_rr, alive)
                still_coll = is_collision & alive
            else:
                rng, xi_abs = _pcg64_next(rng, USE_FP64)
                absorbed = is_collision & (sig_a > 0.0) & (sig_a > xi_abs * sig_t)
                if IS_EIGENVALUE:
                    acc_kabs = tl.where(
                        absorbed,
                        acc_kabs + wgt64 * sig_nf64 / sig_a64_s,
                        acc_kabs,
                    )
                alive = alive & (~absorbed)
                still_coll = is_collision & (~absorbed)

            # Scattering (outgoing group from scatter_cdf + isotropic outgoing direction)
            if tl.sum(still_coll.to(tl.int32), axis=0) > 0:
                rng, xi_sg = _pcg64_next(rng, USE_FP64)
                rng, xi_sm = _pcg64_next(rng, USE_FP64)
                rng, xi_sp = _pcg64_next(rng, USE_FP64)

                wmult = tl.load(xs_wmult_ptr + xs_idx, mask=still_coll, other=1.0)
                wgt = tl.where(still_coll, wgt * wmult, wgt)

                sg_out = g
                sg_done = tl.zeros([BLOCK], dtype=tl.int1)
                sc_row = tl.where(still_coll, (mat_idx * N_GROUPS + g) * N_GROUPS, 0)
                for gg in tl.static_range(N_GROUPS):
                    scdf = tl.load(xs_scatt_cdf_ptr + sc_row + gg, mask=still_coll, other=1.0)
                    hit_s = (~sg_done) & (xi_sg <= scdf)
                    sg_out = tl.where(hit_s, gg, sg_out)
                    sg_done = sg_done | hit_s
                g = tl.where(still_coll, sg_out, g)

                smu = 2.0 * xi_sm - 1.0
                ssin = tl.math.sqrt(tl.maximum(zero_f, 1.0 - smu * smu))
                sphi = TWO_PI * xi_sp
                ux = tl.where(still_coll, smu, ux)
                uy = tl.where(still_coll, ssin * tl.math.cos(sphi), uy)
                uz = tl.where(still_coll, ssin * tl.math.sin(sphi), uz)

        # Event limit safety check (matches OpenMC max_particle_events)
        n_events = tl.where(alive, n_events + 1, n_events)
        over_lim = alive & (n_events >= max_particle_events)
        acc_maxev = acc_maxev + over_lim.to(tl.int32)
        alive = alive & (~over_lim)

        step += 1

    # Write particle state back to global memory
    tl.store(rx_ptr + pidx, rx, mask=in_range)
    tl.store(ry_ptr + pidx, ry, mask=in_range)
    tl.store(rz_ptr + pidx, rz, mask=in_range)
    tl.store(ux_ptr + pidx, ux, mask=in_range)
    tl.store(uy_ptr + pidx, uy, mask=in_range)
    tl.store(uz_ptr + pidx, uz, mask=in_range)
    tl.store(g_ptr + pidx, g, mask=in_range)
    tl.store(wgt_ptr + pidx, wgt, mask=in_range)
    tl.store(rng_ptr + pidx, rng, mask=in_range)
    tl.store(alive_ptr + pidx, alive.to(tl.int8), mask=in_range)
    tl.store(last_surf_ptr + pidx, last_surf, mask=in_range)
    tl.store(n_events_ptr + pidx, n_events, mask=in_range)

    # Block-level reduction for global tallies (1 atomic_add per block!)
    if IS_EIGENVALUE:
        tl.atomic_add(global_batch_ptr + 0, tl.sum(acc_kcol, axis=0))
        tl.atomic_add(global_batch_ptr + 1, tl.sum(acc_kabs, axis=0))
        tl.atomic_add(global_batch_ptr + 2, tl.sum(acc_ktl, axis=0))
    tl.atomic_add(global_batch_ptr + 3, tl.sum(acc_leak, axis=0))

    blost = tl.sum(acc_lost, axis=0)
    bmaxev = tl.sum(acc_maxev, axis=0)
    if blost > 0:
        tl.atomic_add(diag_ptr + 0, blost)
    if bmaxev > 0:
        tl.atomic_add(diag_ptr + 1, bmaxev)
