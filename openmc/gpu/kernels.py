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
def _splitmix64_seed(pidx, pid_offset, base_seed, gen_id):
    """Derive independent 64-bit PCG seed via SplitMix64 (supports multi-GPU pid_offset)."""
    c1 = tl.full([], 0x9E3779B97F4A7C15, tl.uint64)
    c2 = tl.full([], 0xBF58476D1CE4E5B9, tl.uint64)
    c3 = tl.full([], 0x94D049BB133111EB, tl.uint64)
    gid = pidx.to(tl.uint64) + tl.full([], pid_offset, tl.uint64)
    z = (
        gid
        + tl.full([], base_seed, tl.uint64) * c1
        + (tl.full([], gen_id, tl.uint64) + tl.full([], 1, tl.uint64)) * c2
    )
    z = (z ^ (z >> tl.full([], 30, tl.uint64))) * c2
    z = (z ^ (z >> tl.full([], 27, tl.uint64))) * c3
    z = z ^ (z >> tl.full([], 31, tl.uint64))
    return z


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
def _safe_inv(u, INF_DIST: tl.constexpr):
    """Compute 1/u safely (returning INF_DIST when u == 0)."""
    one_v = tl.full(u.shape, 1.0, u.dtype)
    inf_v = tl.full(u.shape, INF_DIST, u.dtype)
    return tl.where(u != 0.0, one_v / tl.where(u != 0.0, u, one_v), inf_v)


@triton.jit
def _sample_isotropic_dir(xi_mu, xi_phi, USE_FP64: tl.constexpr):
    """Sample an isotropic unit vector using fast SFU trig renormalized to full precision."""
    F_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    TWO_PI_F32: tl.constexpr = 6.283185307179586
    zero_v = tl.zeros(xi_mu.shape, dtype=F_DTYPE)
    mu = 2.0 * xi_mu - 1.0
    sin_t = tl.math.sqrt(tl.maximum(zero_v, 1.0 - mu * mu))
    phi32 = (TWO_PI_F32 * xi_phi).to(tl.float32)
    c = tl.math.cos(phi32).to(F_DTYPE)
    s = tl.math.sin(phi32).to(F_DTYPE)
    if USE_FP64:
        # Renormalize (c, s) in FP64 so ux^2 + uy^2 + uz^2 == 1.0 to 53-bit precision
        inv_cs = 1.0 / tl.math.sqrt(c * c + s * s)
        c = c * inv_cs
        s = s * inv_cs
    return mu, sin_t * c, sin_t * s


@triton.jit
def _eval_surface_sense(
    stype, c0, c1, c2, c3,
    rx, ry, rz, ux, uy, uz,
    on_last_surf,
    SENSE_TOL: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
):
    """Evaluate surface f(r) and return boolean sense (True if f > 0, using u.n on coincidence)."""
    zero_v = tl.zeros_like(rx)
    one_v = tl.full(rx.shape, 1.0, rx.dtype)
    f = zero_v
    nx = one_v
    ny = zero_v
    nz = zero_v

    if HAS_XPLANE:
        is_xp = stype == SURF_XPLANE
        f = tl.where(is_xp, rx - c0, f)
        nx = tl.where(is_xp, one_v, nx)
        ny = tl.where(is_xp, zero_v, ny)
        nz = tl.where(is_xp, zero_v, nz)

    if HAS_YPLANE:
        is_yp = stype == SURF_YPLANE
        f = tl.where(is_yp, ry - c0, f)
        nx = tl.where(is_yp, zero_v, nx)
        ny = tl.where(is_yp, one_v, ny)
        nz = tl.where(is_yp, zero_v, nz)

    if HAS_ZPLANE:
        is_zp = stype == SURF_ZPLANE
        f = tl.where(is_zp, rz - c0, f)
        nx = tl.where(is_zp, zero_v, nx)
        ny = tl.where(is_zp, zero_v, ny)
        nz = tl.where(is_zp, one_v, nz)

    if HAS_PLANE:
        is_pl = stype == SURF_PLANE
        f = tl.where(is_pl, c0 * rx + c1 * ry + c2 * rz - c3, f)
        nx = tl.where(is_pl, c0, nx)
        ny = tl.where(is_pl, c1, ny)
        nz = tl.where(is_pl, c2, nz)

    if HAS_XCYL:
        is_xc = stype == SURF_XCYL
        dy_xc = ry - c0
        dz_xc = rz - c1
        f = tl.where(is_xc, dy_xc * dy_xc + dz_xc * dz_xc - c2, f)
        nx = tl.where(is_xc, zero_v, nx)
        ny = tl.where(is_xc, dy_xc, ny)
        nz = tl.where(is_xc, dz_xc, nz)

    if HAS_YCYL:
        is_yc = stype == SURF_YCYL
        dx_yc = rx - c0
        dz_yc = rz - c1
        f = tl.where(is_yc, dx_yc * dx_yc + dz_yc * dz_yc - c2, f)
        nx = tl.where(is_yc, dx_yc, nx)
        ny = tl.where(is_yc, zero_v, ny)
        nz = tl.where(is_yc, dz_yc, nz)

    if HAS_ZCYL:
        is_zc = stype == SURF_ZCYL
        dx_zc = rx - c0
        dy_zc = ry - c1
        f = tl.where(is_zc, dx_zc * dx_zc + dy_zc * dy_zc - c2, f)
        nx = tl.where(is_zc, dx_zc, nx)
        ny = tl.where(is_zc, dy_zc, ny)
        nz = tl.where(is_zc, zero_v, nz)

    if HAS_SPHERE:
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
    inv_ux, inv_uy, inv_uz,
    coincident,
    INF_DIST: tl.constexpr,
    SENSE_TOL: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
):
    """Compute distance to surface along ray (r, u) and surface normal at hit point.

    Uses precomputed inv_ux/inv_uy/inv_uz to avoid FP64 divisions on axis-aligned planes,
    and prunes unused surface types at Triton compile time.
    """
    inf_v = tl.full(rx.shape, INF_DIST, rx.dtype)
    zero_v = tl.zeros_like(rx)
    one_v = tl.full(rx.shape, 1.0, rx.dtype)

    d = inf_v
    nx = one_v
    ny = zero_v
    nz = zero_v

    if HAS_XPLANE:
        is_xp = stype == SURF_XPLANE
        f_xp = c0 - rx
        valid_xp = is_xp & (~coincident) & (tl.abs(f_xp) > SENSE_TOL) & (ux != 0.0)
        d_xp = tl.where(valid_xp, f_xp * inv_ux, inf_v)
        d_xp = tl.where(d_xp > 0.0, d_xp, inf_v)
        d = tl.where(is_xp, d_xp, d)
        nx = tl.where(is_xp, one_v, nx)
        ny = tl.where(is_xp, zero_v, ny)
        nz = tl.where(is_xp, zero_v, nz)

    if HAS_YPLANE:
        is_yp = stype == SURF_YPLANE
        f_yp = c0 - ry
        valid_yp = is_yp & (~coincident) & (tl.abs(f_yp) > SENSE_TOL) & (uy != 0.0)
        d_yp = tl.where(valid_yp, f_yp * inv_uy, inf_v)
        d_yp = tl.where(d_yp > 0.0, d_yp, inf_v)
        d = tl.where(is_yp, d_yp, d)
        nx = tl.where(is_yp, zero_v, nx)
        ny = tl.where(is_yp, one_v, ny)
        nz = tl.where(is_yp, zero_v, nz)

    if HAS_ZPLANE:
        is_zp = stype == SURF_ZPLANE
        f_zp = c0 - rz
        valid_zp = is_zp & (~coincident) & (tl.abs(f_zp) > SENSE_TOL) & (uz != 0.0)
        d_zp = tl.where(valid_zp, f_zp * inv_uz, inf_v)
        d_zp = tl.where(d_zp > 0.0, d_zp, inf_v)
        d = tl.where(is_zp, d_zp, d)
        nx = tl.where(is_zp, zero_v, nx)
        ny = tl.where(is_zp, zero_v, ny)
        nz = tl.where(is_zp, one_v, nz)

    if HAS_PLANE:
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

    if HAS_QUAD:
        is_xc = (stype == SURF_XCYL) if HAS_XCYL else tl.zeros(rx.shape, dtype=tl.int1)
        is_yc = (stype == SURF_YCYL) if HAS_YCYL else tl.zeros(rx.shape, dtype=tl.int1)
        is_zc = (stype == SURF_ZCYL) if HAS_ZCYL else tl.zeros(rx.shape, dtype=tl.int1)
        is_sp = (stype == SURF_SPHERE) if HAS_SPHERE else tl.zeros(rx.shape, dtype=tl.int1)
        is_quad = is_xc | is_yc | is_zc | is_sp

        # Skip expensive FP64 sqrt/div when no lane in block is testing a quadric
        if tl.sum(is_quad.to(tl.int32), axis=0) > 0:
            qx = tl.where(is_xc, zero_v, rx - c0)
            qy = tl.where(is_xc, ry - c0, tl.where(is_yc, zero_v, ry - c1))
            qz = tl.where(is_zc, zero_v, tl.where(is_sp, rz - c2, rz - c1))

            qux = tl.where(is_xc, zero_v, ux)
            quy = tl.where(is_yc, zero_v, uy)
            quz = tl.where(is_zc, zero_v, uz)

            r2 = tl.where(is_sp, c3, c2) if HAS_SPHERE else c2
            a = qux * qux + quy * quy + quz * quz
            k = qx * qux + qy * quy + qz * quz
            c = qx * qx + qy * qy + qz * qz - r2

            a_safe = tl.where(a > 0.0, a, one_v)
            is_coinc_q = coincident | (tl.abs(c) <= SENSE_TOL)

            d_q_coinc = tl.where((k < 0.0) & (a > 0.0), (-2.0 * k) / a_safe, inf_v)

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
            d_hit = tl.where(d_q < inf_v, d_q, zero_v)
            nx = tl.where(is_quad, qx + d_hit * qux, nx)
            ny = tl.where(is_quad, qy + d_hit * quy, ny)
            nz = tl.where(is_quad, qz + d_hit * quz, nz)

    return d, nx, ny, nz


@triton.jit
def _cell_contains_rpn(
    cidx, active,
    rx, ry, rz, ux, uy, uz,
    last_surf,
    cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
    surf_type_ptr, surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
    SENSE_TOL: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
):
    """Evaluate a cell's boolean CSG region (RPN) using a 32-bit register bit-stack."""
    rstart = tl.load(cell_rpn_start_ptr + cidx, mask=active, other=0)
    rcount = tl.load(cell_rpn_count_ptr + cidx, mask=active, other=0)

    stack = tl.where(rcount == 0, 1, 0).to(tl.int32)
    k = tl.zeros(rx.shape, dtype=tl.int32)

    cont = active & (k < rcount)
    while tl.sum(cont.to(tl.int32), axis=0) > 0:
        tok = tl.load(rpn_tokens_ptr + rstart + k, mask=cont, other=0)

        is_and = tok == OP_AND
        is_or = tok == OP_OR
        is_not = tok == OP_NOT
        is_hs = cont & (~is_and) & (~is_or) & (~is_not)

        sidx = tl.where(tok > 0, tok - 1, (-tok) - 1)
        sidx_safe = tl.where(is_hs, sidx, 0)
        stype = tl.load(surf_type_ptr + sidx_safe, mask=is_hs, other=0)
        c0 = tl.load(surf_c0_ptr + sidx_safe, mask=is_hs, other=0.0)
        c1 = tl.load(surf_c1_ptr + sidx_safe, mask=is_hs, other=0.0)
        c2 = tl.load(surf_c2_ptr + sidx_safe, mask=is_hs, other=0.0)
        c3 = tl.load(surf_c3_ptr + sidx_safe, mask=is_hs, other=0.0)

        on_last = sidx == last_surf
        pos_sense = _eval_surface_sense(
            stype, c0, c1, c2, c3, rx, ry, rz, ux, uy, uz, on_last, SENSE_TOL,
            HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
            HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE,
        )
        hs_val = tl.where(tok > 0, pos_sense, ~pos_sense).to(tl.int32)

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
    inv_ux, inv_uy, inv_uz,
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
    surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
    MAX_LEVELS: tl.constexpr,
    INF_DIST: tl.constexpr,
    COINC_TOL: tl.constexpr,
    SENSE_TOL: tl.constexpr,
    REL_TOL: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
    HAS_LATTICE: tl.constexpr,
    HAS_TRANSLATION: tl.constexpr,
    HAS_NEIGHBOR_LIST: tl.constexpr,
):
    """Locate particle through CSG/Universe/RectLattice hierarchy and find distance to boundary."""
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
        if HAS_NEIGHBOR_LIST:
            try_nb = still_desc & (last_surf >= 0)
            if tl.sum(try_nb.to(tl.int32), axis=0) > 0:
                ls_safe = tl.where(try_nb, last_surf, 0)
                nb_start = tl.load(surf_nb_start_ptr + ls_safe, mask=try_nb, other=0)
                nb_count = tl.load(surf_nb_count_ptr + ls_safe, mask=try_nb, other=0)
                ni = tl.zeros(rx.shape, dtype=tl.int32)
                nb_m = try_nb & (found_c < 0) & (ni < nb_count)
                while tl.sum(nb_m.to(tl.int32), axis=0) > 0:
                    cand_u = tl.load(surf_nb_univs_ptr + nb_start + ni, mask=nb_m, other=-1)
                    cand_c = tl.load(surf_nb_cells_ptr + nb_start + ni, mask=nb_m, other=0)
                    eval_m = nb_m & (cand_u == curr_u)
                    in_c = _cell_contains_rpn(
                        cand_c, eval_m,
                        loc_rx, loc_ry, loc_rz, ux, uy, uz,
                        last_surf,
                        cell_rpn_start_ptr, cell_rpn_count_ptr, rpn_tokens_ptr,
                        surf_type_ptr, surf_c0_ptr, surf_c1_ptr, surf_c2_ptr, surf_c3_ptr,
                        SENSE_TOL,
                        HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
                        HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE,
                    )
                    found_c = tl.where(in_c, cand_c, found_c)
                    ni = ni + 1
                    nb_m = try_nb & (found_c < 0) & (ni < nb_count)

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
                HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
                HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE,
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
                inv_ux, inv_uy, inv_uz,
                coinc_s, INF_DIST, SENSE_TOL,
                HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
                HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE, HAS_QUAD,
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
        is_lat = (has_cell & (ftype == FILL_RECT_LATTICE)) if HAS_LATTICE else tl.zeros(rx.shape, dtype=tl.int1)

        done_here = is_mat | is_void
        found = tl.where(done_here, True, found)
        mat_idx = tl.where(is_mat, fidx, mat_idx)
        lowest_cell = tl.where(done_here, found_c, lowest_cell)
        lowest_univ = tl.where(done_here, curr_u, lowest_univ)

        if HAS_TRANSLATION:
            has_sub = is_univ | is_lat
            tx = tl.load(cell_tx_ptr + c_safe, mask=has_sub, other=0.0)
            ty = tl.load(cell_ty_ptr + c_safe, mask=has_sub, other=0.0)
            tz = tl.load(cell_tz_ptr + c_safe, mask=has_sub, other=0.0)
            loc_rx = tl.where(has_sub, loc_rx - tx, loc_rx)
            loc_ry = tl.where(has_sub, loc_ry - ty, loc_ry)
            loc_rz = tl.where(has_sub, loc_rz - tz, loc_rz)

        curr_u = tl.where(is_univ, fidx, curr_u)

        if HAS_LATTICE:
            lat_u = tl.full(rx.shape, -1, tl.int32)
            if tl.sum(is_lat.to(tl.int32), axis=0) > 0:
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

                # Distance to oncoming lattice voxel faces using precomputed inv_u
                x0_edge = tl.where(ux >= 0.0, 0.5 * px, -0.5 * px)
                y0_edge = tl.where(uy >= 0.0, 0.5 * py, -0.5 * py)
                z0_edge = tl.where(uz >= 0.0, 0.5 * pz, -0.5 * pz)

                dx_l = tl.where(ux != 0.0, (x0_edge - new_rx) * inv_ux, inf_v)
                dy_l = tl.where(uy != 0.0, (y0_edge - new_ry) * inv_uy, inf_v)
                dz_l = tl.where(l_3d & (uz != 0.0), (z0_edge - new_rz) * inv_uz, inf_v)
                dx_l = tl.where(dx_l >= 0.0, dx_l, inf_v)
                dy_l = tl.where(dy_l >= 0.0, dy_l, inf_v)
                dz_l = tl.where(dz_l >= 0.0, dz_l, inf_v)

                no_outer = (l_outer < 0) & (d_min < inf_v)
                exit_x = no_outer & (((ux < 0.0) & (ix == 0)) | ((ux > 0.0) & (ix == nx_l - 1)))
                exit_y = no_outer & (((uy < 0.0) & (iy == 0)) | ((uy > 0.0) & (iy == ny_l - 1)))
                exit_z = l_3d & no_outer & (((uz < 0.0) & (iz == 0)) | ((uz > 0.0) & (iz == nz_l - 1)))
                dx_l = tl.where(exit_x, inf_v, dx_l)
                dy_l = tl.where(exit_y, inf_v, dy_l)
                dz_l = tl.where(exit_z, inf_v, dz_l)

                d_lat = tl.minimum(dx_l, tl.minimum(dy_l, dz_l))

                in_lat_tile = is_lat & (lat_u >= 0)
                tol_lat = tl.maximum(tl.full(rx.shape, COINC_TOL, F_DTYPE), d_min * REL_TOL)
                lat_better = in_lat_tile & (d_lat < d_min - tol_lat)
                d_min = tl.where(lat_better, d_lat, d_min)
                hit_is_lat = tl.where(lat_better, True, hit_is_lat)
                hit_surf = tl.where(lat_better, -1, hit_surf)
                hit_bc = tl.where(lat_better, BC_TRANSMISSION, hit_bc)

                loc_rx = tl.where(in_lat_tile, new_rx, loc_rx)
                loc_ry = tl.where(in_lat_tile, new_ry, loc_ry)
                loc_rz = tl.where(in_lat_tile, new_rz, loc_rz)
                curr_u = tl.where(is_lat, lat_u, curr_u)

            still_desc = (is_univ & (fidx >= 0)) | (is_lat & (lat_u >= 0))
        else:
            still_desc = is_univ & (fidx >= 0)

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
    r0x, r0y, r0z, ux, uy, uz,
    inv_ux, inv_uy, inv_uz,
    seg_d, flux_factor,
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
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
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
    """Score all active tallies matching EST_MATCH with single-voxel fast path,
    zero-value atomic masking, and uniform-bin block reductions."""
    F_DTYPE = r0x.dtype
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
                    wx = tl.load(mesh_wx_ptr + t_midx)
                    wy = tl.load(mesh_wy_ptr + t_midx)
                    wz = tl.load(mesh_wz_ptr + t_midx)
                    iwx = tl.load(mesh_iwx_ptr + t_midx)
                    iwy = tl.load(mesh_iwy_ptr + t_midx)
                    iwz = tl.load(mesh_iwz_ptr + t_midx)
                    zunb = tl.load(mesh_zunb_ptr + t_midx) != 0

                    if EST_MATCH == EST_COLLISION:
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
                            tl.atomic_add(
                                batch_buf_ptr + base_ptr_off + fbin * t_nsc + si,
                                sval,
                                mask=in_m & (sval != 0.0),
                            )
                            si += 1
                    else:
                        # Track-length RegularMesh: single-voxel fast path first!
                        r1x = r0x + seg_d * ux
                        r1y = r0y + seg_d * uy
                        r1z = r0z + seg_d * uz

                        fx0 = (r0x - llx) * iwx
                        fx0_r = tl.math.floor(fx0 + 0.5)
                        ix0 = tl.where(
                            tl.abs(r0x - (llx + fx0_r * wx)) < COINC_TOL,
                            tl.where(ux >= 0.0, fx0_r.to(tl.int32), fx0_r.to(tl.int32) - 1),
                            tl.math.floor(fx0).to(tl.int32),
                        )
                        fx1 = (r1x - llx) * iwx
                        fx1_r = tl.math.floor(fx1 + 0.5)
                        ix1 = tl.where(
                            tl.abs(r1x - (llx + fx1_r * wx)) < COINC_TOL,
                            tl.where(ux >= 0.0, fx1_r.to(tl.int32) - 1, fx1_r.to(tl.int32)),
                            tl.math.floor(fx1).to(tl.int32),
                        )

                        fy0 = (r0y - lly) * iwy
                        fy0_r = tl.math.floor(fy0 + 0.5)
                        iy0 = tl.where(
                            tl.abs(r0y - (lly + fy0_r * wy)) < COINC_TOL,
                            tl.where(uy >= 0.0, fy0_r.to(tl.int32), fy0_r.to(tl.int32) - 1),
                            tl.math.floor(fy0).to(tl.int32),
                        )
                        fy1 = (r1y - lly) * iwy
                        fy1_r = tl.math.floor(fy1 + 0.5)
                        iy1 = tl.where(
                            tl.abs(r1y - (lly + fy1_r * wy)) < COINC_TOL,
                            tl.where(uy >= 0.0, fy1_r.to(tl.int32) - 1, fy1_r.to(tl.int32)),
                            tl.math.floor(fy1).to(tl.int32),
                        )

                        if zunb:
                            iz0 = tl.zeros(r0x.shape, dtype=tl.int32)
                            iz1 = iz0
                        else:
                            fz0 = (r0z - llz) * iwz
                            fz0_r = tl.math.floor(fz0 + 0.5)
                            iz0 = tl.where(
                                tl.abs(r0z - (llz + fz0_r * wz)) < COINC_TOL,
                                tl.where(uz >= 0.0, fz0_r.to(tl.int32), fz0_r.to(tl.int32) - 1),
                                tl.math.floor(fz0).to(tl.int32),
                            )
                            fz1 = (r1z - llz) * iwz
                            fz1_r = tl.math.floor(fz1 + 0.5)
                            iz1 = tl.where(
                                tl.abs(r1z - (llz + fz1_r * wz)) < COINC_TOL,
                                tl.where(uz >= 0.0, fz1_r.to(tl.int32) - 1, fz1_r.to(tl.int32)),
                                tl.math.floor(fz1).to(tl.int32),
                            )

                        single_vox = (
                            valid
                            & (seg_d > 0.0)
                            & (ix0 == ix1) & (iy0 == iy1) & (iz0 == iz1)
                            & (ix0 >= 0) & (ix0 < mnx)
                            & (iy0 >= 0) & (iy0 < mny)
                            & (iz0 >= 0) & (iz0 < mnz)
                        )
                        if tl.sum(single_vox.to(tl.int32), axis=0) > 0:
                            sv_flux = flux_factor * seg_d.to(tl.float64)
                            sv_mbin = iz0 * (mnx * mny) + iy0 * mnx + ix0
                            sv_fbin = base_fbin + sv_mbin * t_mstr
                            si = 0
                            while si < t_nsc:
                                sc = tl.load(tally_sc_codes_ptr + t_scs + si)
                                sval = _score_value(sc, sv_flux, sig_f, sig_nf, sig_a, sig_s, sig_t)
                                tl.atomic_add(
                                    batch_buf_ptr + base_ptr_off + sv_fbin * t_nsc + si,
                                    sval,
                                    mask=single_vox & (sval != 0.0),
                                )
                                si += 1

                        # Multi-voxel / partial-outside fallback: 3D Amanatides-Woo DDA
                        need_dda = valid & (~single_vox) & (seg_d > 0.0)
                        if tl.sum(need_dda.to(tl.int32), axis=0) > 0:
                            tx0 = tl.where(ux != 0.0, (llx - r0x) * inv_ux, tl.where((r0x >= llx) & (r0x <= urx), -inf_v, inf_v))
                            tx1 = tl.where(ux != 0.0, (urx - r0x) * inv_ux, tl.where((r0x >= llx) & (r0x <= urx), inf_v, -inf_v))
                            tx_lo = tl.minimum(tx0, tx1)
                            tx_hi = tl.maximum(tx0, tx1)

                            ty0 = tl.where(uy != 0.0, (lly - r0y) * inv_uy, tl.where((r0y >= lly) & (r0y <= ury), -inf_v, inf_v))
                            ty1 = tl.where(uy != 0.0, (ury - r0y) * inv_uy, tl.where((r0y >= lly) & (r0y <= ury), inf_v, -inf_v))
                            ty_lo = tl.minimum(ty0, ty1)
                            ty_hi = tl.maximum(ty0, ty1)

                            if zunb:
                                t_enter = tl.maximum(tl.zeros_like(seg_d), tl.maximum(tx_lo, ty_lo))
                                t_exit = tl.minimum(seg_d, tl.minimum(tx_hi, ty_hi))
                            else:
                                tz0 = tl.where(uz != 0.0, (llz - r0z) * inv_uz, tl.where((r0z >= llz) & (r0z <= urz), -inf_v, inf_v))
                                tz1 = tl.where(uz != 0.0, (urz - r0z) * inv_uz, tl.where((r0z >= llz) & (r0z <= urz), inf_v, -inf_v))
                                tz_lo = tl.minimum(tz0, tz1)
                                tz_hi = tl.maximum(tz0, tz1)
                                t_enter = tl.maximum(tl.zeros_like(seg_d), tl.maximum(tx_lo, tl.maximum(ty_lo, tz_lo)))
                                t_exit = tl.minimum(seg_d, tl.minimum(tx_hi, tl.minimum(ty_hi, tz_hi)))

                            dda_act = need_dda & (t_exit > t_enter + COINC_TOL)
                            if tl.sum(dda_act.to(tl.int32), axis=0) > 0:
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

                                dt_x = tl.where(ux != 0.0, tl.abs(wx * inv_ux), inf_v)
                                dt_y = tl.where(uy != 0.0, tl.abs(wy * inv_uy), inf_v)
                                dt_z = tl.where((~zunb) & (uz != 0.0), tl.abs(wz * inv_uz), inf_v)

                                bx = llx + tl.where(ux >= 0.0, (ix + 1).to(F_DTYPE), ix.to(F_DTYPE)) * wx
                                by = lly + tl.where(uy >= 0.0, (iy + 1).to(F_DTYPE), iy.to(F_DTYPE)) * wy
                                bz = llz + tl.where(uz >= 0.0, (iz + 1).to(F_DTYPE), iz.to(F_DTYPE)) * wz

                                t_nx = tl.where(ux != 0.0, (bx - r0x) * inv_ux, inf_v)
                                t_ny = tl.where(uy != 0.0, (by - r0y) * inv_uy, inf_v)
                                t_nz = tl.where((~zunb) & (uz != 0.0), (bz - r0z) * inv_uz, inf_v)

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
                                        tl.atomic_add(
                                            batch_buf_ptr + base_ptr_off + fbin * t_nsc + si,
                                            sval,
                                            mask=in_bounds & (sval != 0.0),
                                        )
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
                                        & (dda_iter < (mnx + mny + mnz + 4))
                                        & (t_cur < t_exit - COINC_TOL)
                                        & (ix >= 0) & (ix < mnx)
                                        & (iy >= 0) & (iy < mny)
                                        & (iz >= 0) & (iz < mnz)
                                    )
            else:
                # Non-mesh tally: block-reduce whenever all valid lanes share the same bin
                if EST_MATCH == EST_TRACKLENGTH:
                    eff_flux = flux_factor * seg_d.to(tl.float64)
                else:
                    eff_flux = flux_factor
                min_b = tl.min(tl.where(valid, base_fbin, 2147483647), axis=0)
                max_b = tl.max(tl.where(valid, base_fbin, -1), axis=0)
                uniform_bin = (min_b == max_b) & (min_b >= 0)
                si = 0
                while si < t_nsc:
                    sc = tl.load(tally_sc_codes_ptr + t_scs + si)
                    sval = _score_value(sc, eff_flux, sig_f, sig_nf, sig_a, sig_s, sig_t)
                    if uniform_bin:
                        bsum = tl.sum(tl.where(valid, sval, 0.0), axis=0)
                        if bsum != 0.0:
                            tl.atomic_add(batch_buf_ptr + base_ptr_off + min_b * t_nsc + si, bsum)
                    else:
                        tl.atomic_add(
                            batch_buf_ptr + base_ptr_off + base_fbin * t_nsc + si,
                            sval,
                            mask=valid & (sval != 0.0),
                        )
                    si += 1
        ti += 1


@triton.jit
def _transport_step(
    pid,
    rx, ry, rz,
    ux, uy, uz,
    inv_ux, inv_uy, inv_uz,
    g, wgt, rng, alive, last_surf, n_events,
    acc_kcol, acc_kabs, acc_ktl, acc_leak, acc_lost, acc_maxev,
    inv_keff, max_particle_events, root_universe_idx,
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
    surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
    # MGXS tables
    xs_total_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr, xs_scatt_ptr,
    xs_wmult_ptr, xs_scatt_cdf_ptr, xs_chi_cdf_ptr,
    xs_inv_total_ptr, xs_inv_total64_ptr, xs_kcol_ratio_ptr, xs_kabs_ratio_ptr, xs_abs_prob_ptr,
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
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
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
    BLOCK: tl.constexpr,
    USE_FP64: tl.constexpr,
    IS_EIGENVALUE: tl.constexpr,
    SCORE_TALLIES: tl.constexpr,
    HAS_MESH: tl.constexpr,
    HAS_COLL_TALLY: tl.constexpr,
    SURVIVAL_BIASING: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
    HAS_LATTICE: tl.constexpr,
    HAS_TRANSLATION: tl.constexpr,
    HAS_NEIGHBOR_LIST: tl.constexpr,
    HAS_WHITE_BC: tl.constexpr,
    INF_DIST: tl.constexpr,
    COINC_TOL: tl.constexpr,
    SENSE_TOL: tl.constexpr,
    REL_TOL: tl.constexpr,
    REFL_BUMP: tl.constexpr,
):
    """Execute one full multi-group Monte Carlo transport event for a block of particles."""
    F_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    TWO_PI: tl.constexpr = 6.283185307179586
    zero_f = tl.zeros([BLOCK], dtype=F_DTYPE)
    one_f = tl.full([BLOCK], 1.0, F_DTYPE)
    inf_f = tl.full([BLOCK], INF_DIST, F_DTYPE)

    # 1. Locate cell & compute distance to boundary
    (
        found, mat_idx, lowest_cell, lowest_univ,
        d_bound, hit_is_lat, hit_surf, hit_bc, hit_alb,
        hit_nx, hit_ny, hit_nz,
    ) = _locate_and_distance(
        rx, ry, rz, ux, uy, uz,
        inv_ux, inv_uy, inv_uz,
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
        surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
        MAX_LEVELS, INF_DIST, COINC_TOL, SENSE_TOL, REL_TOL,
        HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
        HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE, HAS_QUAD,
        HAS_LATTICE, HAS_TRANSLATION, HAS_NEIGHBOR_LIST,
    )

    lost_now = alive & (~found)
    acc_lost = acc_lost + lost_now.to(tl.int32)
    alive = alive & found

    # 2. Fetch macroscopic XS & precomputed reciprocals for (mat_idx, g)
    has_mat = alive & (mat_idx >= 0)
    xs_idx = tl.where(has_mat, mat_idx * N_GROUPS + g, 0)
    sig_t = tl.load(xs_total_ptr + xs_idx, mask=has_mat, other=0.0)
    inv_sig_t = tl.load(xs_inv_total_ptr + xs_idx, mask=has_mat, other=0.0)
    sig_a = tl.load(xs_abs_ptr + xs_idx, mask=has_mat, other=0.0)
    sig_f = tl.load(xs_fiss_ptr + xs_idx, mask=has_mat, other=0.0)
    sig_nf = tl.load(xs_nufiss_ptr + xs_idx, mask=has_mat, other=0.0)
    sig_s = tl.load(xs_scatt_ptr + xs_idx, mask=has_mat, other=0.0)

    # 3. Sample distance to collision (division-free using precomputed 1 / sig_t)
    rng, xi_d = _pcg64_next(rng, USE_FP64)
    sig_t_pos = has_mat & (sig_t > 0.0)
    d_coll = tl.where(sig_t_pos, -tl.math.log(xi_d) * inv_sig_t, inf_f)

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
            alive, pid,
            rx, ry, rz, ux, uy, uz,
            inv_ux, inv_uy, inv_uz,
            d_step, wgt64,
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
            mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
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

    # 5. Advance position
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
    is_white = (is_boundary & (hit_bc == BC_WHITE)) if HAS_WHITE_BC else tl.zeros([BLOCK], dtype=tl.int1)

    acc_leak = tl.where(is_vac, acc_leak + wgt64, acc_leak)
    alive = alive & (~is_vac)

    # Reflective BC
    if tl.sum(is_refl.to(tl.int32), axis=0) > 0:
        scale_r = 2.0 * un_dot / n2_s
        rux = ux - scale_r * hit_nx
        ruy = uy - scale_r * hit_ny
        ruz = uz - scale_r * hit_nz
        rnorm = tl.math.sqrt(tl.maximum(rux * rux + ruy * ruy + ruz * ruz, 1.0e-30))
        ux = tl.where(is_refl, rux / rnorm, ux)
        uy = tl.where(is_refl, ruy / rnorm, uy)
        uz = tl.where(is_refl, ruz / rnorm, uz)
        wgt = tl.where(is_refl, wgt * hit_alb, wgt)

    # White BC (compile-time pruned if model has no white boundaries)
    if HAS_WHITE_BC:
        if tl.sum(is_white.to(tl.int32), axis=0) > 0:
            rng, xw1 = _pcg64_next(rng, USE_FP64)
            rng, xw2 = _pcg64_next(rng, USE_FP64)
            nnorm = tl.math.sqrt(n2_s)
            wnx = hit_nx / nnorm
            wny = hit_ny / nnorm
            wnz = hit_nz / nnorm
            flip = tl.where(un_dot >= 0.0, -one_f, one_f)
            wnx = wnx * flip
            wny = wny * flip
            wnz = wnz * flip
            mu_w = tl.math.sqrt(xw1)
            sin_w = tl.math.sqrt(tl.maximum(zero_f, 1.0 - xw1))
            phi_w = TWO_PI * xw2
            cphi = tl.math.cos(phi_w)
            sphi = tl.math.sin(phi_w)
            use_x = tl.abs(wnx) < 0.9
            tx = tl.where(use_x, one_f, zero_f)
            ty = tl.where(use_x, zero_f, one_f)
            tz = zero_f
            b1x = ty * wnz - tz * wny
            b1y = tz * wnx - tx * wnz
            b1z = tx * wny - ty * wnx
            b1n = tl.math.sqrt(tl.maximum(b1x * b1x + b1y * b1y + b1z * b1z, 1.0e-30))
            b1x = b1x / b1n
            b1y = b1y / b1n
            b1z = b1z / b1n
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

    # FP32 post-reflection inward safety nudge
    if not USE_FP64:
        is_rw = is_refl | is_white
        if tl.sum(is_rw.to(tl.int32), axis=0) > 0:
            inv_nn = 1.0 / tl.math.sqrt(n2_s)
            in_sign = tl.where(un_dot >= 0.0, -one_f, one_f)
            rx = tl.where(is_rw, rx + REFL_BUMP * in_sign * hit_nx * inv_nn, rx)
            ry = tl.where(is_rw, ry + REFL_BUMP * in_sign * hit_ny * inv_nn, ry)
            rz = tl.where(is_rw, rz + REFL_BUMP * in_sign * hit_nz * inv_nn, rz)

    last_surf = tl.where(
        alive,
        tl.where(is_boundary & (~hit_is_lat), hit_surf, -1),
        last_surf,
    )

    # 6B. Handle collisions (division-free using precomputed XS ratios)
    still_coll = tl.zeros([BLOCK], dtype=tl.int1)
    if tl.sum(is_collision.to(tl.int32), axis=0) > 0:
        kcol_r = tl.load(xs_kcol_ratio_ptr + xs_idx, mask=is_collision, other=0.0)
        kabs_r = tl.load(xs_kabs_ratio_ptr + xs_idx, mask=is_collision, other=0.0)
        abs_p = tl.load(xs_abs_prob_ptr + xs_idx, mask=is_collision, other=0.0)

        if IS_EIGENVALUE:
            acc_kcol = tl.where(is_collision, acc_kcol + wgt64 * kcol_r, acc_kcol)

        if SCORE_TALLIES and HAS_COLL_TALLY:
            inv_st64 = tl.load(xs_inv_total64_ptr + xs_idx, mask=is_collision, other=0.0)
            coll_flux = wgt64 * inv_st64
            _score_tallies_step(
                is_collision, pid,
                r0x, r0y, r0z, ux, uy, uz,
                inv_ux, inv_uy, inv_uz,
                d_step, coll_flux,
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
                mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
                mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
                mesh_zunb_ptr,
                energy_lut_ptr, cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
                EST_COLLISION, N_TALLIES, N_GROUPS, N_CELLS, N_MATS, N_UNIVS,
                HAS_MESH, INF_DIST, COINC_TOL,
            )

        # Fission bank generation
        if IS_EIGENVALUE:
            is_fiss_coll = is_collision & (sig_nf > 0.0)
            nu_t = tl.where(is_fiss_coll, (wgt64 * inv_keff) * kcol_r, 0.0)
            nu_floor = tl.math.floor(nu_t).to(tl.int32)
            rng, xi_nu = _pcg64_next(rng, USE_FP64)
            nu = tl.where(
                is_fiss_coll,
                nu_floor + (xi_nu.to(tl.float64) <= (nu_t - nu_floor.to(tl.float64))).to(tl.int32),
                0,
            )

            block_nu = tl.sum(nu, axis=0)
            if block_nu > 0:
                base_slot = tl.atomic_add(fiss_count_ptr, block_nu)
                local_off = tl.cumsum(nu, axis=0) - nu
                slot_start = base_slot + local_off

                k_site = 0
                emit_m = k_site < nu
                while tl.sum(emit_m.to(tl.int32), axis=0) > 0:
                    slot = slot_start + k_site
                    can_store = emit_m & (slot < fiss_capacity)

                    rng, xfm = _pcg64_next(rng, USE_FP64)
                    rng, xfp = _pcg64_next(rng, USE_FP64)
                    rng, xfg = _pcg64_next(rng, USE_FP64)

                    fux, fuy, fuz = _sample_isotropic_dir(xfm, xfp, USE_FP64)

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

        # Absorption
        if SURVIVAL_BIASING:
            wgt_abs = tl.where(is_collision & (sig_a > 0.0), wgt64 * abs_p, 0.0)
            if IS_EIGENVALUE:
                acc_kabs = tl.where(
                    is_collision & (sig_a > 0.0),
                    acc_kabs + wgt_abs * kabs_r,
                    acc_kabs,
                )
            wgt = tl.where(is_collision & (sig_a > 0.0), (wgt64 - wgt_abs).to(F_DTYPE), wgt)
            do_rr = is_collision & (wgt < 0.25)
            rng, xi_rr = _pcg64_next(rng, USE_FP64)
            surv_rr = xi_rr < wgt
            wgt = tl.where(do_rr, tl.where(surv_rr, one_f, zero_f), wgt)
            alive = tl.where(do_rr, surv_rr, alive)
            still_coll = is_collision & alive
        else:
            rng, xi_abs = _pcg64_next(rng, USE_FP64)
            absorbed = is_collision & (sig_a > 0.0) & (xi_abs.to(tl.float64) < abs_p)
            if IS_EIGENVALUE:
                acc_kabs = tl.where(absorbed, acc_kabs + wgt64 * kabs_r, acc_kabs)
            alive = alive & (~absorbed)
            still_coll = is_collision & (~absorbed)

        # Scattering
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

            sux, suy, suz = _sample_isotropic_dir(xi_sm, xi_sp, USE_FP64)
            ux = tl.where(still_coll, sux, ux)
            uy = tl.where(still_coll, suy, uy)
            uz = tl.where(still_coll, suz, uz)

    # Refresh reciprocal directions only for lanes whose direction changed
    dir_changed = (is_refl | is_white | still_coll) & alive
    if tl.sum(dir_changed.to(tl.int32), axis=0) > 0:
        inv_ux = tl.where(dir_changed, _safe_inv(ux, INF_DIST), inv_ux)
        inv_uy = tl.where(dir_changed, _safe_inv(uy, INF_DIST), inv_uy)
        inv_uz = tl.where(dir_changed, _safe_inv(uz, INF_DIST), inv_uz)

    # Event limit safety check
    n_events = tl.where(alive, n_events + 1, n_events)
    over_lim = alive & (n_events >= max_particle_events)
    acc_maxev = acc_maxev + over_lim.to(tl.int32)
    alive = alive & (~over_lim)

    return (
        rx, ry, rz,
        ux, uy, uz,
        inv_ux, inv_uy, inv_uz,
        g, wgt, rng, alive, last_surf, n_events,
        acc_kcol, acc_kabs, acc_ktl, acc_leak, acc_lost, acc_maxev,
    )


@triton.jit(do_not_specialize=["n_particles", "pid_offset", "base_seed", "gen_id"])
def seed_rng_kernel(rng_ptr, n_particles, pid_offset, base_seed, gen_id, BLOCK: tl.constexpr):
    """Initialize independent 64-bit RNG states on GPU via SplitMix64."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_particles
    z = _splitmix64_seed(offs, pid_offset, base_seed, gen_id)
    tl.store(rng_ptr + offs, z, mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_dst", "n_avail", "teeth_offset", "teeth_distance",
        "global_dst_start", "bank_prefix_start", "dst_write_offset",
    ]
)
def comb_fission_bank_kernel(
    fiss_rx_ptr, fiss_ry_ptr, fiss_rz_ptr,
    fiss_ux_ptr, fiss_uy_ptr, fiss_uz_ptr,
    fiss_g_ptr, fiss_wgt_ptr,
    dst_rx_ptr, dst_ry_ptr, dst_rz_ptr,
    dst_ux_ptr, dst_uy_ptr, dst_uz_ptr,
    dst_g_ptr, dst_wgt_ptr,
    n_dst, n_avail,
    teeth_offset, teeth_distance,
    global_dst_start, bank_prefix_start, dst_write_offset,
    BLOCK: tl.constexpr,
):
    """Fused single-launch GPU Uniform Combing kernel (single-GPU & multi-GPU slices)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_dst

    gi = (offs.to(tl.int64) + tl.full([], global_dst_start, tl.int64)).to(tl.float64)
    teeth = teeth_offset + gi * teeth_distance
    local_idx = tl.math.floor(teeth).to(tl.int64) - tl.full([], bank_prefix_start, tl.int64)
    max_i = tl.full([], n_avail - 1, tl.int64)
    zero_i = tl.full([], 0, tl.int64)
    local_idx = tl.maximum(zero_i, tl.minimum(max_i, local_idx))

    dst_offs = offs.to(tl.int64) + tl.full([], dst_write_offset, tl.int64)
    tl.store(dst_rx_ptr + dst_offs, tl.load(fiss_rx_ptr + local_idx, mask=mask, other=0.0), mask=mask)
    tl.store(dst_ry_ptr + dst_offs, tl.load(fiss_ry_ptr + local_idx, mask=mask, other=0.0), mask=mask)
    tl.store(dst_rz_ptr + dst_offs, tl.load(fiss_rz_ptr + local_idx, mask=mask, other=0.0), mask=mask)
    tl.store(dst_ux_ptr + dst_offs, tl.load(fiss_ux_ptr + local_idx, mask=mask, other=1.0), mask=mask)
    tl.store(dst_uy_ptr + dst_offs, tl.load(fiss_uy_ptr + local_idx, mask=mask, other=0.0), mask=mask)
    tl.store(dst_uz_ptr + dst_offs, tl.load(fiss_uz_ptr + local_idx, mask=mask, other=0.0), mask=mask)
    tl.store(dst_g_ptr + dst_offs, tl.load(fiss_g_ptr + local_idx, mask=mask, other=0), mask=mask)
    tl.store(dst_wgt_ptr + dst_offs, tl.load(fiss_wgt_ptr + local_idx, mask=mask, other=1.0), mask=mask)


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
    surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
    MAX_LEVELS: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_FP64: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
    HAS_LATTICE: tl.constexpr,
    HAS_TRANSLATION: tl.constexpr,
    HAS_NEIGHBOR_LIST: tl.constexpr,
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

    inv_ux = _safe_inv(ux, INF_DIST)
    inv_uy = _safe_inv(uy, INF_DIST)
    inv_uz = _safe_inv(uz, INF_DIST)

    found, mat_idx, lowest_cell, _, _, _, _, _, _, _, _, _ = _locate_and_distance(
        rx, ry, rz, ux, uy, uz,
        inv_ux, inv_uy, inv_uz,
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
        surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
        MAX_LEVELS, INF_DIST, COINC_TOL, SENSE_TOL, REL_TOL,
        HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
        HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE, HAS_QUAD,
        HAS_LATTICE, HAS_TRANSLATION, HAS_NEIGHBOR_LIST,
    )
    tl.store(out_cell_ptr + offs, lowest_cell, mask=mask)
    tl.store(out_mat_ptr + offs, mat_idx, mask=mask)
    tl.store(out_found_ptr + offs, found.to(tl.int32), mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_particles", "bx0", "by0", "bz0", "bx1", "by1", "bz1",
        "only_fissionable", "has_domain_mask", "use_src_energy_cdf",
        "root_universe_idx",
    ]
)
def init_box_source_kernel(
    rx_ptr, ry_ptr, rz_ptr, ux_ptr, uy_ptr, uz_ptr, g_ptr, wgt_ptr, rng_ptr,
    n_particles,
    bx0, by0, bz0, bx1, by1, bz1,
    only_fissionable,
    has_domain_mask, domain_cell_mask_ptr,
    use_src_energy_cdf, src_energy_cdf_ptr,
    root_universe_idx,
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
    surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
    xs_fissionable_ptr, xs_chi_cdf_ptr,
    N_GROUPS: tl.constexpr,
    MAX_LEVELS: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_FP64: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
    HAS_LATTICE: tl.constexpr,
    HAS_TRANSLATION: tl.constexpr,
    HAS_NEIGHBOR_LIST: tl.constexpr,
):
    """Sample initial uniform Box/Point source (with optional fissionable/domain constraints & energy CDF)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_particles

    F_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32
    INF_DIST: tl.constexpr = 1.0e30 if USE_FP64 else 1.0e20
    COINC_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 1.0e-5
    SENSE_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 0.0
    REL_TOL: tl.constexpr = 1.0e-12 if USE_FP64 else 1.0e-5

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
    dummy_iux = tl.full([BLOCK], 1.0, F_DTYPE)
    dummy_iuy = tl.full([BLOCK], INF_DIST, F_DTYPE)
    dummy_iuz = tl.full([BLOCK], INF_DIST, F_DTYPE)

    tries = 0
    while (tl.sum(need.to(tl.int32), axis=0) > 0) & (tries < 1024):
        rng, u1 = _pcg64_next(rng, USE_FP64)
        rng, u2 = _pcg64_next(rng, USE_FP64)
        rng, u3 = _pcg64_next(rng, USE_FP64)
        cx = bx0 + u1 * (bx1 - bx0)
        cy = by0 + u2 * (by1 - by0)
        cz = bz0 + u3 * (bz1 - bz0)

        found, midx, lcell, _, _, _, _, _, _, _, _, _ = _locate_and_distance(
            cx, cy, cz, dummy_ux, dummy_uy, dummy_uz,
            dummy_iux, dummy_iuy, dummy_iuz,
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
            surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
            MAX_LEVELS, INF_DIST, COINC_TOL, SENSE_TOL, REL_TOL,
            HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
            HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE, HAS_QUAD,
            HAS_LATTICE, HAS_TRANSLATION, HAS_NEIGHBOR_LIST,
        )

        if only_fissionable != 0:
            is_fiss = tl.load(xs_fissionable_ptr + tl.maximum(midx, 0), mask=need & found & (midx >= 0), other=0) != 0
            accept = need & found & (midx >= 0) & is_fiss
        else:
            accept = need & found

        if has_domain_mask != 0:
            in_dom = tl.load(
                domain_cell_mask_ptr + tl.maximum(lcell, 0),
                mask=need & found & (lcell >= 0),
                other=0,
            ) != 0
            accept = accept & in_dom

        rx = tl.where(accept, cx, rx)
        ry = tl.where(accept, cy, ry)
        rz = tl.where(accept, cz, rz)
        mat_accepted = tl.where(accept, tl.maximum(midx, 0), mat_accepted)
        need = need & (~accept)
        tries += 1

    rng, xi_mu = _pcg64_next(rng, USE_FP64)
    rng, xi_phi = _pcg64_next(rng, USE_FP64)
    ux, uy, uz = _sample_isotropic_dir(xi_mu, xi_phi, USE_FP64)

    rng, xi_g = _pcg64_next(rng, USE_FP64)
    g_out = tl.zeros([BLOCK], dtype=tl.int32)
    if use_src_energy_cdf != 0:
        g_found = tl.zeros([BLOCK], dtype=tl.int1)
        for gg in tl.static_range(N_GROUPS):
            cdf_v = tl.load(src_energy_cdf_ptr + gg)
            hit = (~g_found) & (xi_g.to(tl.float64) <= cdf_v)
            g_out = tl.where(hit, gg, g_out)
            g_found = g_found | hit
    elif only_fissionable != 0:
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
    active_idx_ptr, n_active,
    rx_ptr, ry_ptr, rz_ptr,
    ux_ptr, uy_ptr, uz_ptr,
    g_ptr, wgt_ptr, rng_ptr,
    alive_ptr, last_surf_ptr, n_events_ptr,
    keff_scalar, max_particle_events,
    root_universe_idx,
    global_batch_ptr,
    diag_ptr,
    fiss_rx_ptr, fiss_ry_ptr, fiss_rz_ptr,
    fiss_ux_ptr, fiss_uy_ptr, fiss_uz_ptr,
    fiss_g_ptr, fiss_wgt_ptr,
    fiss_count_ptr, fiss_capacity,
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
    surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
    xs_total_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr, xs_scatt_ptr,
    xs_wmult_ptr, xs_scatt_cdf_ptr, xs_chi_cdf_ptr,
    xs_inv_total_ptr, xs_inv_total64_ptr, xs_kcol_ratio_ptr, xs_kabs_ratio_ptr, xs_abs_prob_ptr,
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
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
    mesh_zunb_ptr,
    energy_lut_ptr, cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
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
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
    HAS_LATTICE: tl.constexpr,
    HAS_TRANSLATION: tl.constexpr,
    HAS_NEIGHBOR_LIST: tl.constexpr,
    HAS_WHITE_BC: tl.constexpr,
):
    """Chunked event-based multi-group transport kernel (register-resident across steps)."""
    pid = tl.program_id(0)
    lane = pid * BLOCK + tl.arange(0, BLOCK)
    in_range = lane < n_active
    pidx = tl.load(active_idx_ptr + lane, mask=in_range, other=0)

    INF_DIST: tl.constexpr = 1.0e30 if USE_FP64 else 1.0e20
    COINC_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 1.0e-5
    SENSE_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 0.0
    REL_TOL: tl.constexpr = 1.0e-12 if USE_FP64 else 1.0e-5
    REFL_BUMP: tl.constexpr = 0.0 if USE_FP64 else 1.0e-5

    rx = tl.load(rx_ptr + pidx, mask=in_range, other=0.0)
    ry = tl.load(ry_ptr + pidx, mask=in_range, other=0.0)
    rz = tl.load(rz_ptr + pidx, mask=in_range, other=0.0)
    ux = tl.load(ux_ptr + pidx, mask=in_range, other=1.0)
    uy = tl.load(uy_ptr + pidx, mask=in_range, other=0.0)
    uz = tl.load(uz_ptr + pidx, mask=in_range, other=0.0)
    inv_ux = _safe_inv(ux, INF_DIST)
    inv_uy = _safe_inv(uy, INF_DIST)
    inv_uz = _safe_inv(uz, INF_DIST)
    g = tl.load(g_ptr + pidx, mask=in_range, other=0)
    wgt = tl.load(wgt_ptr + pidx, mask=in_range, other=0.0)
    rng = tl.load(rng_ptr + pidx, mask=in_range, other=tl.full([], 1, tl.uint64))
    alive = in_range & (tl.load(alive_ptr + pidx, mask=in_range, other=0) != 0)
    last_surf = tl.load(last_surf_ptr + pidx, mask=in_range, other=-1)
    n_events = tl.load(n_events_ptr + pidx, mask=in_range, other=0)

    acc_kcol = tl.zeros([BLOCK], dtype=tl.float64)
    acc_kabs = tl.zeros([BLOCK], dtype=tl.float64)
    acc_ktl = tl.zeros([BLOCK], dtype=tl.float64)
    acc_leak = tl.zeros([BLOCK], dtype=tl.float64)
    acc_lost = tl.zeros([BLOCK], dtype=tl.int32)
    acc_maxev = tl.zeros([BLOCK], dtype=tl.int32)
    inv_keff = 1.0 / keff_scalar

    step = 0
    while (step < STEPS_PER_CHUNK) & (tl.sum(alive.to(tl.int32), axis=0) > 0):
        (
            rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
            g, wgt, rng, alive, last_surf, n_events,
            acc_kcol, acc_kabs, acc_ktl, acc_leak, acc_lost, acc_maxev,
        ) = _transport_step(
            pid,
            rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
            g, wgt, rng, alive, last_surf, n_events,
            acc_kcol, acc_kabs, acc_ktl, acc_leak, acc_lost, acc_maxev,
            inv_keff, max_particle_events, root_universe_idx,
            fiss_rx_ptr, fiss_ry_ptr, fiss_rz_ptr,
            fiss_ux_ptr, fiss_uy_ptr, fiss_uz_ptr,
            fiss_g_ptr, fiss_wgt_ptr, fiss_count_ptr, fiss_capacity,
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
            surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
            xs_total_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr, xs_scatt_ptr,
            xs_wmult_ptr, xs_scatt_cdf_ptr, xs_chi_cdf_ptr,
            xs_inv_total_ptr, xs_inv_total64_ptr, xs_kcol_ratio_ptr, xs_kabs_ratio_ptr, xs_abs_prob_ptr,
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
            mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
            mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
            mesh_zunb_ptr,
            energy_lut_ptr, cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
            N_GROUPS, N_CELLS, N_MATS, N_UNIVS, N_TALLIES, MAX_LEVELS,
            BLOCK, USE_FP64, IS_EIGENVALUE, SCORE_TALLIES, HAS_MESH,
            HAS_COLL_TALLY, SURVIVAL_BIASING,
            HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
            HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE, HAS_QUAD,
            HAS_LATTICE, HAS_TRANSLATION, HAS_NEIGHBOR_LIST, HAS_WHITE_BC,
            INF_DIST, COINC_TOL, SENSE_TOL, REL_TOL, REFL_BUMP,
        )
        step += 1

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


@triton.jit(
    do_not_specialize=[
        "n_particles", "pid_offset", "base_seed", "gen_id",
        "keff_scalar", "max_particle_events", "root_universe_idx", "fiss_capacity",
    ]
)
def transport_persistent_kernel(
    # Persistent work-stealing queue & source bank (read-only)
    work_counter_ptr, n_particles, pid_offset, base_seed, gen_id,
    src_rx_ptr, src_ry_ptr, src_rz_ptr,
    src_ux_ptr, src_uy_ptr, src_uz_ptr,
    src_g_ptr, src_wgt_ptr,
    # Simulation parameters
    keff_scalar, max_particle_events,
    root_universe_idx,
    # Global batch tallies & diagnostics
    global_batch_ptr,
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
    surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
    # MGXS tables
    xs_total_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr, xs_scatt_ptr,
    xs_wmult_ptr, xs_scatt_cdf_ptr, xs_chi_cdf_ptr,
    xs_inv_total_ptr, xs_inv_total64_ptr, xs_kcol_ratio_ptr, xs_kabs_ratio_ptr, xs_abs_prob_ptr,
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
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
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
    BLOCK: tl.constexpr,
    REFILL_THRESH: tl.constexpr,
    USE_FP64: tl.constexpr,
    IS_EIGENVALUE: tl.constexpr,
    SCORE_TALLIES: tl.constexpr,
    HAS_MESH: tl.constexpr,
    HAS_COLL_TALLY: tl.constexpr,
    SURVIVAL_BIASING: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
    HAS_LATTICE: tl.constexpr,
    HAS_TRANSLATION: tl.constexpr,
    HAS_NEIGHBOR_LIST: tl.constexpr,
    HAS_WHITE_BC: tl.constexpr,
):
    """Persistent single-launch work-stealing transport kernel.

    Particles live entirely in registers from birth to death with zero HBM state
    writebacks and zero host-device syncs per generation. Dead lanes refill dynamically
    from the global atomic work queue to keep all SMs saturated (ideal for 132-SM H200).
    """
    pid = tl.program_id(0)

    INF_DIST: tl.constexpr = 1.0e30 if USE_FP64 else 1.0e20
    COINC_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 1.0e-5
    SENSE_TOL: tl.constexpr = 1.0e-10 if USE_FP64 else 0.0
    REL_TOL: tl.constexpr = 1.0e-12 if USE_FP64 else 1.0e-5
    REFL_BUMP: tl.constexpr = 0.0 if USE_FP64 else 1.0e-5

    # Grab initial chunk of BLOCK particles from work queue
    base = tl.atomic_add(work_counter_ptr, BLOCK)
    next_hint = base + BLOCK
    pidx = base + tl.arange(0, BLOCK)
    alive = pidx < n_particles
    any_processed = tl.sum(alive.to(tl.int32), axis=0) > 0

    safe_pidx = tl.where(alive, pidx, 0)
    rx = tl.load(src_rx_ptr + safe_pidx, mask=alive, other=0.0)
    ry = tl.load(src_ry_ptr + safe_pidx, mask=alive, other=0.0)
    rz = tl.load(src_rz_ptr + safe_pidx, mask=alive, other=0.0)
    ux = tl.load(src_ux_ptr + safe_pidx, mask=alive, other=1.0)
    uy = tl.load(src_uy_ptr + safe_pidx, mask=alive, other=0.0)
    uz = tl.load(src_uz_ptr + safe_pidx, mask=alive, other=0.0)
    inv_ux = _safe_inv(ux, INF_DIST)
    inv_uy = _safe_inv(uy, INF_DIST)
    inv_uz = _safe_inv(uz, INF_DIST)
    g = tl.load(src_g_ptr + safe_pidx, mask=alive, other=0)
    wgt = tl.load(src_wgt_ptr + safe_pidx, mask=alive, other=0.0)
    rng = _splitmix64_seed(safe_pidx, pid_offset, base_seed, gen_id)
    last_surf = tl.full([BLOCK], -1, tl.int32)
    n_events = tl.zeros([BLOCK], dtype=tl.int32)

    acc_kcol = tl.zeros([BLOCK], dtype=tl.float64)
    acc_kabs = tl.zeros([BLOCK], dtype=tl.float64)
    acc_ktl = tl.zeros([BLOCK], dtype=tl.float64)
    acc_leak = tl.zeros([BLOCK], dtype=tl.float64)
    acc_lost = tl.zeros([BLOCK], dtype=tl.int32)
    acc_maxev = tl.zeros([BLOCK], dtype=tl.int32)
    inv_keff = 1.0 / keff_scalar

    while tl.sum(alive.to(tl.int32), axis=0) > 0:
        (
            rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
            g, wgt, rng, alive, last_surf, n_events,
            acc_kcol, acc_kabs, acc_ktl, acc_leak, acc_lost, acc_maxev,
        ) = _transport_step(
            pid,
            rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
            g, wgt, rng, alive, last_surf, n_events,
            acc_kcol, acc_kabs, acc_ktl, acc_leak, acc_lost, acc_maxev,
            inv_keff, max_particle_events, root_universe_idx,
            fiss_rx_ptr, fiss_ry_ptr, fiss_rz_ptr,
            fiss_ux_ptr, fiss_uy_ptr, fiss_uz_ptr,
            fiss_g_ptr, fiss_wgt_ptr, fiss_count_ptr, fiss_capacity,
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
            surf_nb_start_ptr, surf_nb_count_ptr, surf_nb_cells_ptr, surf_nb_univs_ptr,
            xs_total_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr, xs_scatt_ptr,
            xs_wmult_ptr, xs_scatt_cdf_ptr, xs_chi_cdf_ptr,
            xs_inv_total_ptr, xs_inv_total64_ptr, xs_kcol_ratio_ptr, xs_kabs_ratio_ptr, xs_abs_prob_ptr,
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
            mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
            mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
            mesh_zunb_ptr,
            energy_lut_ptr, cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
            N_GROUPS, N_CELLS, N_MATS, N_UNIVS, N_TALLIES, MAX_LEVELS,
            BLOCK, USE_FP64, IS_EIGENVALUE, SCORE_TALLIES, HAS_MESH,
            HAS_COLL_TALLY, SURVIVAL_BIASING,
            HAS_XPLANE, HAS_YPLANE, HAS_ZPLANE, HAS_PLANE,
            HAS_XCYL, HAS_YCYL, HAS_ZCYL, HAS_SPHERE, HAS_QUAD,
            HAS_LATTICE, HAS_TRANSLATION, HAS_NEIGHBOR_LIST, HAS_WHITE_BC,
            INF_DIST, COINC_TOL, SENSE_TOL, REL_TOL, REFL_BUMP,
        )

        # Dynamic lane refill: replace dead lanes immediately from the global queue
        dead_mask = ~alive
        n_dead = tl.sum(dead_mask.to(tl.int32), axis=0)
        if (n_dead >= REFILL_THRESH) & (next_hint < n_particles):
            grab_base = tl.atomic_add(work_counter_ptr, n_dead)
            next_hint = grab_base + n_dead
            dead_rank = tl.cumsum(dead_mask.to(tl.int32), axis=0) - 1
            new_pidx = grab_base + dead_rank
            do_refill = dead_mask & (new_pidx < n_particles)
            if tl.sum(do_refill.to(tl.int32), axis=0) > 0:
                safe_new = tl.where(do_refill, new_pidx, 0)
                nrx = tl.load(src_rx_ptr + safe_new, mask=do_refill, other=0.0)
                nry = tl.load(src_ry_ptr + safe_new, mask=do_refill, other=0.0)
                nrz = tl.load(src_rz_ptr + safe_new, mask=do_refill, other=0.0)
                nux = tl.load(src_ux_ptr + safe_new, mask=do_refill, other=1.0)
                nuy = tl.load(src_uy_ptr + safe_new, mask=do_refill, other=0.0)
                nuz = tl.load(src_uz_ptr + safe_new, mask=do_refill, other=0.0)
                ng = tl.load(src_g_ptr + safe_new, mask=do_refill, other=0)
                nwgt = tl.load(src_wgt_ptr + safe_new, mask=do_refill, other=0.0)
                nrng = _splitmix64_seed(safe_new, pid_offset, base_seed, gen_id)

                rx = tl.where(do_refill, nrx, rx)
                ry = tl.where(do_refill, nry, ry)
                rz = tl.where(do_refill, nrz, rz)
                ux = tl.where(do_refill, nux, ux)
                uy = tl.where(do_refill, nuy, uy)
                uz = tl.where(do_refill, nuz, uz)
                inv_ux = tl.where(do_refill, _safe_inv(nux, INF_DIST), inv_ux)
                inv_uy = tl.where(do_refill, _safe_inv(nuy, INF_DIST), inv_uy)
                inv_uz = tl.where(do_refill, _safe_inv(nuz, INF_DIST), inv_uz)
                g = tl.where(do_refill, ng, g)
                wgt = tl.where(do_refill, nwgt, wgt)
                rng = tl.where(do_refill, nrng, rng)
                last_surf = tl.where(do_refill, -1, last_surf)
                n_events = tl.where(do_refill, 0, n_events)
                alive = alive | do_refill

    if any_processed:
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
