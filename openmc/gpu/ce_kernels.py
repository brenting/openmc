"""Pure-Python Triton GPU kernels for OpenMC Continuous-Energy (CE) neutron transport."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .kernels import (
    BC_REFLECTIVE,
    BC_TRANSMISSION,
    BC_VACUUM,
    BC_WHITE,
    EST_COLLISION,
    EST_TRACKLENGTH,
    FILL_MATERIAL,
    FILL_VOID,
    SCORE_ABSORPTION,
    SCORE_FISSION,
    SCORE_FLUX,
    SCORE_NU_FISSION,
    SCORE_SCATTER,
    SCORE_TOTAL,
    _locate_and_distance,
    _pcg64_next,
    _safe_inv,
    _sample_isotropic_dir,
    _splitmix64_seed,
)

from .tallies_ir import (
    EST_SURFACE as _EST_SURFACE,
    SCORE_CURRENT as _SCORE_CURRENT,
    SCORE_HEATING_LOCAL as _SCORE_HEATING_LOCAL,
    SCORE_KAPPA_FISSION as _SCORE_KAPPA_FISSION,
)

EST_SURFACE = tl.constexpr(_EST_SURFACE)
SCORE_HEATING_LOCAL = tl.constexpr(_SCORE_HEATING_LOCAL)
SCORE_KAPPA_FISSION = tl.constexpr(_SCORE_KAPPA_FISSION)
SCORE_CURRENT = tl.constexpr(_SCORE_CURRENT)

# Particle state codes between advance & collision kernels
STATE_ACTIVE = tl.constexpr(0)
STATE_COLLIDE = tl.constexpr(1)
STATE_DEAD = tl.constexpr(2)

# Hash table size (must match ce_xs_ir.N_HASH)
N_HASH = tl.constexpr(4096)

# Function1D & interpolation codes (must match ce_xs_ir.py)
FUNC_POLY = tl.constexpr(0)
FUNC_TAB1D = tl.constexpr(1)

INTERP_HIST = tl.constexpr(1)
INTERP_LIN_LIN = tl.constexpr(2)
INTERP_LIN_LOG = tl.constexpr(3)
INTERP_LOG_LIN = tl.constexpr(4)
INTERP_LOG_LOG = tl.constexpr(5)

# Secondary distribution codes
DIST_UNCORR = tl.constexpr(0)
DIST_KALBACH_MANN = tl.constexpr(1)
DIST_CORRELATED = tl.constexpr(2)
DIST_NBODY = tl.constexpr(3)

# Uncorrelated energy distribution codes
EDIST_NONE = tl.constexpr(0)
EDIST_LEVEL = tl.constexpr(1)
EDIST_CONTINUOUS = tl.constexpr(2)
EDIST_MAXWELL = tl.constexpr(3)
EDIST_EVAPORATION = tl.constexpr(4)
EDIST_WATT = tl.constexpr(5)

# Mesh type codes (must match tallies_ir.py)
MESH_NONE = tl.constexpr(0)
MESH_REGULAR = tl.constexpr(1)
MESH_CYLINDRICAL = tl.constexpr(2)

# Source energy distribution codes
SRC_E_DISCRETE = tl.constexpr(0)
SRC_E_WATT = tl.constexpr(1)
SRC_E_MAXWELL = tl.constexpr(2)
SRC_E_UNIFORM = tl.constexpr(3)

# S(alpha, beta) elastic scattering types (must match ce_xs_ir.py)
SAB_EL_NONE = tl.constexpr(0)
SAB_EL_COHERENT = tl.constexpr(1)
SAB_EL_INCOHERENT = tl.constexpr(2)

PI_F64 = tl.constexpr(3.141592653589793)
TWO_PI_F64 = tl.constexpr(6.283185307179586)
SQRT_PI_F64 = tl.constexpr(1.7724538509055159)


# ==============================================================================
# Core Math, Grid Search, and Function Evaluation Helpers
# ==============================================================================


@triton.jit
def _ce_rotate_angle(ux, uy, uz, mu, xi_phi):
    """Rotate unit vector (ux, uy, uz) by polar cosine mu and uniform azimuthal xi_phi."""
    zero_v = tl.zeros_like(ux)
    mu_c = tl.minimum(tl.maximum(mu, -1.0), 1.0)
    phi = TWO_PI_F64 * xi_phi
    c = libdevice.cos(phi)
    s = libdevice.sin(phi)
    sin_t = tl.math.sqrt(tl.maximum(zero_v, 1.0 - mu_c * mu_c))
    a_sq = tl.maximum(zero_v, 1.0 - uz * uz)
    a = tl.math.sqrt(a_sq)
    use_gen = a > 1.0e-10
    inv_a = tl.where(use_gen, 1.0 / tl.where(use_gen, a, 1.0), 0.0)

    nx_gen = mu_c * ux + sin_t * (ux * uz * c - uy * s) * inv_a
    ny_gen = mu_c * uy + sin_t * (uy * uz * c + ux * s) * inv_a
    nz_gen = mu_c * uz - sin_t * a * c

    nx_z = sin_t * c
    ny_z = sin_t * s
    nz_z = tl.where(uz >= 0.0, mu_c, -mu_c)

    nx = tl.where(use_gen, nx_gen, nx_z)
    ny = tl.where(use_gen, ny_gen, ny_z)
    nz = tl.where(use_gen, nz_gen, nz_z)

    inv_n = 1.0 / tl.math.sqrt(tl.maximum(nx * nx + ny * ny + nz * nz, 1.0e-30))
    return nx * inv_n, ny * inv_n, nz * inv_n


@triton.jit
def _ce_bsearch_grid(arr_ptr, start, count, val, active):
    """Binary search sorted array arr[start : start + count] for largest i in [0, count-2] with arr[i] <= val."""
    lo = tl.zeros(val.shape, dtype=tl.int32)
    hi = tl.maximum(count - 1, 1)
    # 20 iterations handles up to 1M grid points; terminates early when converged
    step = 0
    go = active & (hi - lo > 1)
    while (step < 24) & (tl.sum(go.to(tl.int32), axis=0) > 0):
        mid = (lo + hi) >> 1
        v_mid = tl.load(arr_ptr + start + mid, mask=go, other=0.0)
        lo = tl.where(go & (v_mid <= val), mid, lo)
        hi = tl.where(go & (v_mid > val), mid, hi)
        go = active & (hi - lo > 1)
        step = step + 1
    return lo


@triton.jit
def _ce_lower_bound_index(arr_ptr, start, count, val, active):
    """Match OpenMC lower_bound_index: returns 0 if val <= arr[0], else largest i in [0, count-2] with arr[i] < val."""
    lo = tl.zeros(val.shape, dtype=tl.int32)
    hi = tl.maximum(count - 1, 1)
    step = 0
    go = active & (hi - lo > 1)
    while (step < 24) & (tl.sum(go.to(tl.int32), axis=0) > 0):
        mid = (lo + hi) >> 1
        v_mid = tl.load(arr_ptr + start + mid, mask=go, other=0.0)
        lo = tl.where(go & (v_mid < val), mid, lo)
        hi = tl.where(go & (v_mid >= val), mid, hi)
        go = active & (hi - lo > 1)
        step = step + 1
    return lo


@triton.jit
def _ce_eval_interp(x0, x1, y0, y1, x, interp_code):
    """Evaluate 1D interpolation between (x0, y0) and (x1, y1) according to ENDF code."""
    dx = x1 - x0
    safe_dx = tl.where(dx > 0.0, dx, 1.0)
    r_lin = tl.where(dx > 0.0, (x - x0) / safe_dx, 0.0)
    r_lin = tl.minimum(tl.maximum(r_lin, 0.0), 1.0)

    res = y0 + r_lin * (y1 - y0)  # INTERP_LIN_LIN default
    res = tl.where(interp_code == INTERP_HIST, y0, res)

    need_logx = (interp_code == INTERP_LIN_LOG) | (interp_code == INTERP_LOG_LOG)
    if tl.sum(need_logx.to(tl.int32), axis=0) > 0:
        lx0 = tl.math.log(tl.maximum(x0, 1.0e-300))
        lx1 = tl.math.log(tl.maximum(x1, 1.0e-300))
        lx = tl.math.log(tl.maximum(x, 1.0e-300))
        dlx = lx1 - lx0
        r_log = tl.where(dlx > 0.0, (lx - lx0) / tl.where(dlx > 0.0, dlx, 1.0), 0.0)
        r_log = tl.minimum(tl.maximum(r_log, 0.0), 1.0)
        res_llog = y0 + r_log * (y1 - y0)
        res = tl.where(interp_code == INTERP_LIN_LOG, res_llog, res)

        pos_y = (y0 > 0.0) & (y1 > 0.0)
        ly0 = tl.math.log(tl.maximum(y0, 1.0e-300))
        ly1 = tl.math.log(tl.maximum(y1, 1.0e-300))
        res_loglog = tl.where(pos_y, tl.math.exp(ly0 + r_log * (ly1 - ly0)), res_llog)
        res = tl.where(interp_code == INTERP_LOG_LOG, res_loglog, res)

    need_logy = interp_code == INTERP_LOG_LIN
    if tl.sum(need_logy.to(tl.int32), axis=0) > 0:
        pos_y = (y0 > 0.0) & (y1 > 0.0)
        ly0 = tl.math.log(tl.maximum(y0, 1.0e-300))
        ly1 = tl.math.log(tl.maximum(y1, 1.0e-300))
        res_loglin = tl.where(pos_y, tl.math.exp(ly0 + r_lin * (ly1 - ly0)), y0 + r_lin * (y1 - y0))
        res = tl.where(need_logy, res_loglin, res)

    return res


@triton.jit
def _ce_eval_func1d(
    func_idx, E, active,
    func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr,
    func_x_ptr, func_y_ptr,
):
    """Evaluate a compiled Function1D (Polynomial or Tabulated1D) at energy E."""
    valid = active & (func_idx >= 0)
    f_safe = tl.where(valid, func_idx, 0)
    ftype = tl.load(func_type_ptr + f_safe, mask=valid, other=FUNC_POLY)
    finterp = tl.load(func_interp_ptr + f_safe, mask=valid, other=INTERP_LIN_LIN)
    fstart = tl.load(func_start_ptr + f_safe, mask=valid, other=0)
    fcount = tl.load(func_count_ptr + f_safe, mask=valid, other=1)

    out = tl.zeros_like(E)

    # Polynomial branch (Horner's method)
    is_poly = valid & (ftype == FUNC_POLY)
    if tl.sum(is_poly.to(tl.int32), axis=0) > 0:
        k = fcount - 1
        acc = tl.zeros_like(E)
        pm = is_poly & (k >= 0)
        while tl.sum(pm.to(tl.int32), axis=0) > 0:
            c = tl.load(func_y_ptr + fstart + tl.where(pm, k, 0), mask=pm, other=0.0)
            acc = tl.where(pm, acc * E + c, acc)
            k = k - 1
            pm = is_poly & (k >= 0)
        out = tl.where(is_poly, acc, out)

    # Tabulated1D branch
    is_tab = valid & (ftype == FUNC_TAB1D)
    if tl.sum(is_tab.to(tl.int32), axis=0) > 0:
        x_first = tl.load(func_x_ptr + fstart, mask=is_tab, other=0.0)
        x_last = tl.load(func_x_ptr + fstart + tl.maximum(fcount - 1, 0), mask=is_tab, other=1.0)
        y_first = tl.load(func_y_ptr + fstart, mask=is_tab, other=0.0)
        y_last = tl.load(func_y_ptr + fstart + tl.maximum(fcount - 1, 0), mask=is_tab, other=0.0)

        in_range = is_tab & (E > x_first) & (E < x_last) & (fcount > 1)
        idx = _ce_bsearch_grid(func_x_ptr, fstart, fcount, E, in_range)
        x0 = tl.load(func_x_ptr + fstart + idx, mask=in_range, other=0.0)
        x1 = tl.load(func_x_ptr + fstart + idx + 1, mask=in_range, other=1.0)
        y0 = tl.load(func_y_ptr + fstart + idx, mask=in_range, other=0.0)
        y1 = tl.load(func_y_ptr + fstart + idx + 1, mask=in_range, other=0.0)
        val_in = _ce_eval_interp(x0, x1, y0, y1, E, finterp)

        val_tab = tl.where(E <= x_first, y_first, tl.where(E >= x_last, y_last, val_in))
        out = tl.where(is_tab, val_tab, out)

    return out


@triton.jit
def _ce_eval_efunc(
    ef_idx, E, active,
    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr,
    efunc_e_ptr, efunc_y_ptr,
):
    """Evaluate EnergyFunctionFilter multiplier (returns 0.0 outside table bounds, matching OpenMC)."""
    valid = active & (ef_idx >= 0)
    ef_safe = tl.where(valid, ef_idx, 0)
    start = tl.load(efunc_start_ptr + ef_safe, mask=valid, other=0)
    count = tl.load(efunc_count_ptr + ef_safe, mask=valid, other=2)
    interp = tl.load(efunc_interp_ptr + ef_safe, mask=valid, other=INTERP_LIN_LIN)

    e_lo = tl.load(efunc_e_ptr + start, mask=valid, other=0.0)
    e_hi = tl.load(efunc_e_ptr + start + tl.maximum(count - 1, 0), mask=valid, other=1.0)
    in_b = valid & (E >= e_lo) & (E <= e_hi) & (count > 1)
    idx = _ce_bsearch_grid(efunc_e_ptr, start, count, E, in_b)
    x0 = tl.load(efunc_e_ptr + start + idx, mask=in_b, other=0.0)
    x1 = tl.load(efunc_e_ptr + start + idx + 1, mask=in_b, other=1.0)
    y0 = tl.load(efunc_y_ptr + start + idx, mask=in_b, other=0.0)
    y1 = tl.load(efunc_y_ptr + start + idx + 1, mask=in_b, other=0.0)
    val = _ce_eval_interp(x0, x1, y0, y1, E, interp)
    # Match OpenMC EnergyFunctionFilter::get_all_bins: returns 0 outside [e_lo, e_hi]
    return tl.where(in_b, val, 0.0)


@triton.jit
def _ce_eval_sab_xs(
    sab_idx, E, active,
    sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
):
    """Evaluate S(alpha, beta) inelastic microscopic cross section (lin-lin)."""
    s_safe = tl.where(active, sab_idx, 0)
    start = tl.load(sab_e_start_ptr + s_safe, mask=active, other=0)
    count = tl.load(sab_e_count_ptr + s_safe, mask=active, other=2)
    e0_all = tl.load(sab_e_in_ptr + start, mask=active, other=0.0)
    e1_all = tl.load(sab_e_in_ptr + start + tl.maximum(count - 1, 0), mask=active, other=1.0)
    y0_all = tl.load(sab_xs_ptr + start, mask=active, other=0.0)
    y1_all = tl.load(sab_xs_ptr + start + tl.maximum(count - 1, 0), mask=active, other=0.0)

    in_r = active & (E > e0_all) & (E < e1_all) & (count > 1)
    idx = _ce_bsearch_grid(sab_e_in_ptr, start, count, E, in_r)
    x0 = tl.load(sab_e_in_ptr + start + idx, mask=in_r, other=0.0)
    x1 = tl.load(sab_e_in_ptr + start + idx + 1, mask=in_r, other=1.0)
    y0 = tl.load(sab_xs_ptr + start + idx, mask=in_r, other=0.0)
    y1 = tl.load(sab_xs_ptr + start + idx + 1, mask=in_r, other=0.0)
    r = (E - x0) / tl.where(x1 > x0, x1 - x0, 1.0)
    val_in = y0 + r * (y1 - y0)
    val = tl.where(E <= e0_all, y0_all, tl.where(E >= e1_all, y1_all, val_in))
    return tl.where(active, val, 0.0)


@triton.jit
def _ce_eval_sab_el_xs(
    sab_idx, E, active,
    sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
    sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
):
    """Evaluate S(alpha, beta) coherent or incoherent elastic microscopic cross section."""
    s_safe = tl.where(active, sab_idx, 0)
    el_t = tl.load(sab_el_type_ptr + s_safe, mask=active, other=0)
    out = tl.zeros_like(E)

    is_coh = active & (el_t == SAB_EL_COHERENT)
    if tl.sum(is_coh.to(tl.int32), axis=0) > 0:
        st = tl.load(sab_el_start_ptr + s_safe, mask=is_coh, other=0)
        cnt = tl.load(sab_el_count_ptr + s_safe, mask=is_coh, other=1)
        e0 = tl.load(sab_el_e_ptr + st, mask=is_coh, other=1.0e30)
        above = is_coh & (E >= e0) & (cnt > 0)
        e_last = tl.load(sab_el_e_ptr + st + tl.maximum(cnt - 1, 0), mask=above, other=1.0e30)
        in_r = above & (E > e0) & (E <= e_last) & (cnt > 1)
        idx_in = _ce_lower_bound_index(sab_el_e_ptr, st, cnt, E, in_r)
        i_bragg = tl.where(E > e_last, cnt - 1, tl.where(E <= e0, 0, idx_in))
        sf = tl.load(sab_el_s_ptr + st + tl.where(above, i_bragg, 0), mask=above, other=0.0)
        out = tl.where(above, sf / tl.where(above, E, 1.0), out)

    is_inc = active & (el_t == SAB_EL_INCOHERENT)
    if tl.sum(is_inc.to(tl.int32), axis=0) > 0:
        bxs = tl.load(sab_el_bound_ptr + s_safe, mask=is_inc, other=0.0)
        dw = tl.load(sab_el_dw_ptr + s_safe, mask=is_inc, other=0.0)
        x = 2.0 * E * dw
        xs_i = tl.where(
            x < 1.0e-8,
            bxs * (1.0 - x),
            0.5 * bxs * (1.0 - tl.math.exp(-2.0 * x)) / tl.where(x >= 1.0e-8, x, 1.0),
        )
        out = tl.where(is_inc, xs_i, out)

    return tl.where(active, out, 0.0)


@triton.jit
def _ce_urr_prn(urr_seed, nidx):
    """Deterministic uniform (0, 1) PRN for URR ptable lookup given (urr_seed, nidx)."""
    c1 = tl.full([], 0x9E3779B97F4A7C15, tl.uint64)
    c2 = tl.full([], 0xBF58476D1CE4E5B9, tl.uint64)
    c3 = tl.full([], 0x94D049BB133111EB, tl.uint64)
    z = urr_seed ^ ((nidx.to(tl.uint64) + tl.full([], 1, tl.uint64)) * c1)
    z = (z ^ (z >> tl.full([], 30, tl.uint64))) * c2
    z = (z ^ (z >> tl.full([], 27, tl.uint64))) * c3
    z = z ^ (z >> tl.full([], 31, tl.uint64))
    u = z.to(tl.float64) * 5.421010862427522e-20
    u = tl.where(u <= 0.0, 5.421010862427522e-20, u)
    u = tl.where(u >= 1.0, 1.0 - 1.1102230246251565e-16, u)
    return u


@triton.jit
def _ce_urr_cdf_index(cdf_ptr, row_start, n_cdf, r, active):
    """Find first k in [0, n_cdf - 1] with cdf[row_start + k] > r (matches upper_bound_index + 1)."""
    lo = tl.zeros(r.shape, dtype=tl.int32)
    hi = tl.maximum(n_cdf - 1, 0)
    step = 0
    go = active & (lo < hi)
    while (step < 10) & (tl.sum(go.to(tl.int32), axis=0) > 0):
        mid = (lo + hi) >> 1
        cm = tl.load(cdf_ptr + row_start + mid, mask=go, other=1.0)
        lo = tl.where(go & (cm <= r), mid + 1, lo)
        hi = tl.where(go & (cm > r), mid, hi)
        go = active & (lo < hi)
        step = step + 1
    return lo


@triton.jit
def _ce_eval_nuc_smooth_xs(
    n_safe, E, active,
    nuc_e_start_ptr, nuc_e_count_ptr,
    nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
    e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
):
    """Evaluate smooth microscopic XS and grid interpolation state for nuclide n_safe."""
    e_start = tl.load(nuc_e_start_ptr + n_safe, mask=active, other=0)
    e_count = tl.load(nuc_e_count_ptr + n_safe, mask=active, other=2)
    last = tl.maximum(e_count - 1, 1)

    e_lo = tl.load(e_grid_ptr + e_start, mask=active, other=1.0e-5)
    e_hi = tl.load(e_grid_ptr + e_start + last, mask=active, other=2.0e7)
    in_r = active & (E > e_lo) & (E < e_hi)

    # Log-energy hash bracket
    lmin = tl.load(nuc_log_e_min_ptr + n_safe, mask=in_r, other=-12.0)
    idlog = tl.load(nuc_inv_dlog_e_ptr + n_safe, mask=in_r, other=1.0)
    h_f = tl.math.floor((tl.math.log(tl.maximum(E, 1.0e-30)) - lmin) * idlog)
    h = tl.minimum(tl.maximum(h_f.to(tl.int32), 0), N_HASH - 1)
    h_base = n_safe * N_HASH
    lo = tl.load(nuc_hash_table_ptr + h_base + h, mask=in_r, other=0)
    h_next = tl.minimum(h + 1, N_HASH - 1)
    hi_cand = tl.load(nuc_hash_table_ptr + h_base + h_next, mask=in_r, other=last) + 1
    hi = tl.where(h < N_HASH - 1, tl.minimum(hi_cand, last), last)
    lo = tl.minimum(lo, last - 1)
    hi = tl.maximum(hi, lo + 1)

    # Guard in case floating-point rounding puts E slightly outside [e[lo], e[hi]]
    e_at_lo = tl.load(e_grid_ptr + e_start + lo, mask=in_r, other=0.0)
    lo = tl.where(in_r & (E < e_at_lo), 0, lo)
    e_at_hi = tl.load(e_grid_ptr + e_start + hi, mask=in_r, other=1.0e30)
    hi = tl.where(in_r & (E > e_at_hi), last, hi)

    # Binary search within narrow hash bracket
    go = in_r & (hi - lo > 1)
    step = 0
    while (step < 20) & (tl.sum(go.to(tl.int32), axis=0) > 0):
        mid = (lo + hi) >> 1
        em = tl.load(e_grid_ptr + e_start + mid, mask=go, other=0.0)
        lo = tl.where(go & (em <= E), mid, lo)
        hi = tl.where(go & (em > E), mid, hi)
        go = in_r & (hi - lo > 1)
        step = step + 1

    i_loc = tl.where(E <= e_lo, 0, tl.where(E >= e_hi, last - 1, lo))
    g0 = e_start + i_loc
    g1 = g0 + 1

    E0 = tl.load(e_grid_ptr + g0, mask=active, other=0.0)
    E1 = tl.load(e_grid_ptr + g1, mask=active, other=1.0)
    f = tl.where(
        E <= e_lo,
        0.0,
        tl.where(E >= e_hi, 1.0, (E - E0) / tl.where(E1 > E0, E1 - E0, 1.0)),
    )
    f = tl.minimum(tl.maximum(f, 0.0), 1.0)
    omf = 1.0 - f

    xs_t = omf * tl.load(xs_tot_ptr + g0, mask=active, other=0.0) + f * tl.load(xs_tot_ptr + g1, mask=active, other=0.0)
    xs_el = omf * tl.load(xs_el_ptr + g0, mask=active, other=0.0) + f * tl.load(xs_el_ptr + g1, mask=active, other=0.0)
    xs_abs = omf * tl.load(xs_abs_ptr + g0, mask=active, other=0.0) + f * tl.load(xs_abs_ptr + g1, mask=active, other=0.0)
    xs_fiss = omf * tl.load(xs_fiss_ptr + g0, mask=active, other=0.0) + f * tl.load(xs_fiss_ptr + g1, mask=active, other=0.0)
    xs_nuf = omf * tl.load(xs_nufiss_ptr + g0, mask=active, other=0.0) + f * tl.load(xs_nufiss_ptr + g1, mask=active, other=0.0)
    return xs_t, xs_el, xs_abs, xs_fiss, xs_nuf, i_loc, f, g0


@triton.jit
def _ce_sample_urr_xs(
    n_safe, u_safe, E, urr_seed, in_urr,
    i_loc, f, xs_el, xs_abs, xs_fiss, xs_nuf,
    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
    urr_tab_offset_ptr,
    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
):
    """Sample URR probability-table microscopic XS (u_t, u_el, u_abs, u_fi, u_nf) for in_urr lanes."""
    omf = 1.0 - f
    ue_st = tl.load(urr_e_start_ptr + u_safe, mask=in_urr, other=0)
    ue_cnt = tl.load(urr_e_count_ptr + u_safe, mask=in_urr, other=2)
    n_cdf = tl.load(urr_n_cdf_ptr + u_safe, mask=in_urr, other=1)
    u_interp = tl.load(urr_interp_ptr + u_safe, mask=in_urr, other=INTERP_LIN_LIN)
    u_mult = tl.load(urr_mult_smooth_ptr + u_safe, mask=in_urr, other=0) != 0
    t_off = tl.load(urr_tab_offset_ptr + u_safe, mask=in_urr, other=0)

    i_ue = _ce_lower_bound_index(urr_energy_ptr, ue_st, ue_cnt, E, in_urr)
    i_ue = tl.minimum(tl.maximum(i_ue, 0), tl.maximum(ue_cnt - 2, 0))
    ue0 = tl.load(urr_energy_ptr + ue_st + i_ue, mask=in_urr, other=1.0)
    ue1 = tl.load(urr_energy_ptr + ue_st + i_ue + 1, mask=in_urr, other=2.0)

    r_urr = _ce_urr_prn(urr_seed, n_safe)
    row0 = t_off + i_ue * n_cdf
    row1 = t_off + (i_ue + 1) * n_cdf
    i_low = _ce_urr_cdf_index(urr_cdf_ptr, row0, n_cdf, r_urr, in_urr)
    i_up = _ce_urr_cdf_index(urr_cdf_ptr, row1, n_cdf, r_urr, in_urr)

    idx0 = row0 + i_low
    idx1 = row1 + i_up
    el0 = tl.load(urr_el_ptr + idx0, mask=in_urr, other=0.0)
    el1 = tl.load(urr_el_ptr + idx1, mask=in_urr, other=0.0)
    fi0 = tl.load(urr_fiss_ptr + idx0, mask=in_urr, other=0.0)
    fi1 = tl.load(urr_fiss_ptr + idx1, mask=in_urr, other=0.0)
    ng0 = tl.load(urr_ng_ptr + idx0, mask=in_urr, other=0.0)
    ng1 = tl.load(urr_ng_ptr + idx1, mask=in_urr, other=0.0)

    is_loglog = u_interp == INTERP_LOG_LOG
    f_lin = (E - ue0) / tl.where(ue1 > ue0, ue1 - ue0, 1.0)
    ue0_pos = tl.maximum(ue0, 1.0e-300)
    f_log = tl.math.log(tl.maximum(E / ue0_pos, 1.0e-300)) / tl.where(
        ue1 > ue0, tl.math.log(tl.maximum(ue1 / ue0_pos, 1.0e-300)), 1.0
    )
    fu = tl.where(is_loglog, f_log, f_lin)
    omfu = 1.0 - fu

    u_el_lin = omfu * el0 + fu * el1
    u_fi_lin = omfu * fi0 + fu * fi1
    u_ng_lin = omfu * ng0 + fu * ng1

    u_el_log = tl.where(
        (el0 > 0.0) & (el1 > 0.0),
        tl.math.exp(omfu * tl.math.log(tl.maximum(el0, 1.0e-300)) + fu * tl.math.log(tl.maximum(el1, 1.0e-300))),
        0.0,
    )
    u_fi_log = tl.where(
        (fi0 > 0.0) & (fi1 > 0.0),
        tl.math.exp(omfu * tl.math.log(tl.maximum(fi0, 1.0e-300)) + fu * tl.math.log(tl.maximum(fi1, 1.0e-300))),
        0.0,
    )
    u_ng_log = tl.where(
        (ng0 > 0.0) & (ng1 > 0.0),
        tl.math.exp(omfu * tl.math.log(tl.maximum(ng0, 1.0e-300)) + fu * tl.math.log(tl.maximum(ng1, 1.0e-300))),
        0.0,
    )

    u_el = tl.where(is_loglog, u_el_log, u_el_lin)
    u_fi = tl.where(is_loglog, u_fi_log, u_fi_lin)
    u_ng = tl.where(is_loglog, u_ng_log, u_ng_lin)

    # Inelastic competition reaction (matches src/nuclide.cpp:951-963)
    u_inel = tl.zeros_like(E)
    ui_thr = tl.load(urr_inel_thresh_ptr + u_safe, mask=in_urr, other=-1)
    has_ui = in_urr & (ui_thr >= 0) & (i_loc >= ui_thr)
    if tl.sum(has_ui.to(tl.int32), axis=0) > 0:
        ui_st = tl.load(urr_inel_start_ptr + u_safe, mask=has_ui, other=0)
        ui_cnt = tl.load(urr_inel_count_ptr + u_safe, mask=has_ui, other=1)
        m0_u = has_ui & (i_loc - ui_thr < ui_cnt)
        m1_u = has_ui & (i_loc + 1 - ui_thr < ui_cnt)
        l0_u = tl.minimum(tl.maximum(i_loc - ui_thr, 0), tl.maximum(ui_cnt - 1, 0))
        l1_u = tl.minimum(tl.maximum(i_loc + 1 - ui_thr, 0), tl.maximum(ui_cnt - 1, 0))
        v0_u = tl.load(urr_inel_xs_ptr + ui_st + l0_u, mask=m0_u, other=0.0)
        v1_u = tl.load(urr_inel_xs_ptr + ui_st + l1_u, mask=m1_u, other=0.0)
        u_inel = tl.where(has_ui, omf * v0_u + f * v1_u, 0.0)

    # Multiply by smooth XS if multiply_smooth == 1 (matches src/nuclide.cpp:966-971)
    u_el = tl.where(u_mult, u_el * xs_el, u_el)
    u_ng = tl.where(u_mult, u_ng * tl.maximum(xs_abs - xs_fiss, 0.0), u_ng)
    u_fi = tl.where(u_mult, u_fi * xs_fiss, u_fi)

    u_el = tl.maximum(u_el, 0.0)
    u_fi = tl.maximum(u_fi, 0.0)
    u_ng = tl.maximum(u_ng, 0.0)

    nu_ratio = tl.where(xs_fiss > 0.0, xs_nuf / tl.where(xs_fiss > 0.0, xs_fiss, 1.0), 0.0)
    u_nf = nu_ratio * u_fi
    u_abs = u_ng + u_fi
    u_t = u_el + u_inel + u_abs
    return u_t, u_el, u_abs, u_fi, u_nf


@triton.jit
def _ce_eval_nuc_xs(
    nidx, E, urr_seed, active,
    nuc_e_start_ptr, nuc_e_count_ptr,
    nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
    e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
    nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr, keff_hl,
    nuc_urr_idx_ptr,
    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
    urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
    HAS_URR: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
):
    """Evaluate microscopic cross sections for nuclide nidx at energy E.

    Returns (xs_t, xs_el, xs_abs, xs_fiss, xs_nufiss, xs_hl, xs_kf, i_loc, f_interp).
    """
    n_safe = tl.where(active, nidx, 0)
    xs_t, xs_el, xs_abs, xs_fiss, xs_nuf, i_loc, f, g0 = _ce_eval_nuc_smooth_xs(
        n_safe, E, active,
        nuc_e_start_ptr, nuc_e_count_ptr,
        nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
        e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
    )
    g1 = g0 + 1
    omf = 1.0 - f

    if HAS_URR:
        u_idx = tl.load(nuc_urr_idx_ptr + n_safe, mask=active, other=-1)
        has_u = active & (u_idx >= 0)
        if tl.sum(has_u.to(tl.int32), axis=0) > 0:
            u_safe = tl.where(has_u, u_idx, 0)
            u_emin = tl.load(urr_e_min_ptr + u_safe, mask=has_u, other=0.0)
            u_emax = tl.load(urr_e_max_ptr + u_safe, mask=has_u, other=0.0)
            in_urr = has_u & (E > u_emin) & (E < u_emax)
            if tl.sum(in_urr.to(tl.int32), axis=0) > 0:
                u_t, u_el, u_abs, u_fi, u_nf = _ce_sample_urr_xs(
                    n_safe, u_safe, E, urr_seed, in_urr,
                    i_loc, f, xs_el, xs_abs, xs_fiss, xs_nuf,
                    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
                    urr_tab_offset_ptr,
                    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
                    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
                )
                xs_el = tl.where(in_urr, u_el, xs_el)
                xs_fiss = tl.where(in_urr, u_fi, xs_fiss)
                xs_abs = tl.where(in_urr, u_abs, xs_abs)
                xs_t = tl.where(in_urr, u_t, xs_t)
                xs_nuf = tl.where(in_urr, u_nf, xs_nuf)

    xs_kf = tl.zeros_like(E)
    if HAS_KAPPA_FISSION:
        fq = tl.load(nuc_fiss_q_ptr + n_safe, mask=active, other=0.0)
        xs_kf = fq * xs_fiss

    xs_hl = tl.zeros_like(E)
    if HAS_HEATING_LOCAL:
        hl901 = omf * tl.load(xs_hl_901_ptr + g0, mask=active, other=0.0) + f * tl.load(xs_hl_901_ptr + g1, mask=active, other=0.0)
        hl_q = omf * tl.load(xs_hl_qfiss_ptr + g0, mask=active, other=0.0) + f * tl.load(xs_hl_qfiss_ptr + g1, mask=active, other=0.0)
        # Eigenvalue kerma re-weighting (matches OpenMC tally_scoring.cpp:545-564):
        # xs = keff * (xs_901 - q_fiss * micro.fission) + q_fiss * micro.fission
        xs_hl = keff_hl * hl901 + (1.0 - keff_hl) * (hl_q * xs_fiss)

    return xs_t, xs_el, xs_abs, xs_fiss, xs_nuf, xs_hl, xs_kf, i_loc, f


@triton.jit
def _ce_eval_mat_xs(
    mat_idx, E, urr_seed, active, keff_hl,
    mat_nuc_start_ptr, mat_nuc_count_ptr,
    mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
    nuc_e_start_ptr, nuc_e_count_ptr,
    nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
    e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
    nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr,
    sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
    sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
    sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
    nuc_urr_idx_ptr,
    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
    urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
    HAS_SAB: tl.constexpr,
    HAS_SAB_EL: tl.constexpr,
    HAS_URR: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
):
    """Evaluate macroscopic cross sections (cm^-1) for material mat_idx at energy E."""
    valid = active & (mat_idx >= 0)
    m_safe = tl.where(valid, mat_idx, 0)
    n_start = tl.load(mat_nuc_start_ptr + m_safe, mask=valid, other=0)
    n_count = tl.load(mat_nuc_count_ptr + m_safe, mask=valid, other=0)

    sig_t = tl.zeros_like(E)
    sig_el = tl.zeros_like(E)
    sig_abs = tl.zeros_like(E)
    sig_fiss = tl.zeros_like(E)
    sig_nuf = tl.zeros_like(E)
    sig_hl = tl.zeros_like(E)
    sig_kf = tl.zeros_like(E)

    j = tl.zeros(E.shape, dtype=tl.int32)
    lm = valid & (j < n_count)
    while tl.sum(lm.to(tl.int32), axis=0) > 0:
        slot = n_start + j
        nidx = tl.load(mat_nuc_idx_ptr + slot, mask=lm, other=0)
        dens = tl.load(mat_nuc_dens_ptr + slot, mask=lm, other=0.0)
        xt, xel, xab, xfi, xnf, xhl, xkf, _, _ = _ce_eval_nuc_xs(
            nidx, E, urr_seed, lm,
            nuc_e_start_ptr, nuc_e_count_ptr,
            nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
            e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
            nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr, keff_hl,
            nuc_urr_idx_ptr,
            urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
            urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
            urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
            urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
            HAS_URR, HAS_KAPPA_FISSION, HAS_HEATING_LOCAL,
        )
        if HAS_SAB:
            sidx = tl.load(mat_nuc_sab_idx_ptr + slot, mask=lm, other=-1)
            use_sab = lm & (sidx >= 0)
            if tl.sum(use_sab.to(tl.int32), axis=0) > 0:
                s_safe = tl.where(use_sab, sidx, 0)
                s_emax = tl.load(sab_e_max_ptr + s_safe, mask=use_sab, other=0.0)
                do_sab = use_sab & (E < s_emax)
                if tl.sum(do_sab.to(tl.int32), axis=0) > 0:
                    sfrac = tl.load(mat_nuc_sab_frac_ptr + slot, mask=do_sab, other=0.0)
                    xs_sab = _ce_eval_sab_xs(
                        sidx, E, do_sab,
                        sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
                    )
                    if HAS_SAB_EL:
                        xs_sab = xs_sab + _ce_eval_sab_el_xs(
                            sidx, E, do_sab,
                            sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
                            sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
                        )
                    xt = tl.where(do_sab, xt - sfrac * xel + sfrac * xs_sab, xt)
                    xel = tl.where(do_sab, (1.0 - sfrac) * xel + sfrac * xs_sab, xel)

        sig_t = tl.where(lm, sig_t + dens * xt, sig_t)
        sig_el = tl.where(lm, sig_el + dens * xel, sig_el)
        sig_abs = tl.where(lm, sig_abs + dens * xab, sig_abs)
        sig_fiss = tl.where(lm, sig_fiss + dens * xfi, sig_fiss)
        sig_nuf = tl.where(lm, sig_nuf + dens * xnf, sig_nuf)
        if HAS_HEATING_LOCAL:
            sig_hl = tl.where(lm, sig_hl + dens * xhl, sig_hl)
        if HAS_KAPPA_FISSION:
            sig_kf = tl.where(lm, sig_kf + dens * xkf, sig_kf)
        j = j + 1
        lm = valid & (j < n_count)

    return sig_t, sig_el, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf


@triton.jit
def _ce_eval_mat_xs_fast(
    mat_idx, E, urr_seed, active, keff_hl,
    mat_has_macro_ptr, mat_e_start_ptr, mat_e_count_ptr,
    mat_log_e_min_ptr, mat_inv_dlog_e_ptr, mat_hash_table_ptr,
    mat_urr_emin_ptr, mat_urr_emax_ptr,
    mat_urr_start_ptr, mat_urr_count_ptr, mat_urr_nuc_idx_ptr, mat_urr_dens_ptr,
    mat_e_grid_ptr, mat_xs_tot_ptr, mat_xs_abs_ptr, mat_xs_fiss_ptr, mat_xs_nufiss_ptr,
    mat_xs_kf_ptr, mat_xs_hl_901_ptr, mat_xs_hl_kfiss_ptr,
    mat_nuc_start_ptr, mat_nuc_count_ptr,
    mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
    nuc_e_start_ptr, nuc_e_count_ptr,
    nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
    e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
    nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr,
    sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
    sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
    sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
    nuc_urr_idx_ptr,
    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
    urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
    HAS_MAT_MACRO: tl.constexpr,
    HAS_SAB: tl.constexpr,
    HAS_SAB_EL: tl.constexpr,
    HAS_URR: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
):
    """Evaluate macroscopic XS via 1-lookup unionized table + exact Delta-URR correction."""
    valid = active & (mat_idx >= 0)
    sig_t = tl.zeros_like(E)
    sig_abs = tl.zeros_like(E)
    sig_fiss = tl.zeros_like(E)
    sig_nuf = tl.zeros_like(E)
    sig_hl = tl.zeros_like(E)
    sig_kf = tl.zeros_like(E)

    if HAS_MAT_MACRO:
        m_safe = tl.where(valid, mat_idx, 0)
        use_fast = valid & (tl.load(mat_has_macro_ptr + m_safe, mask=valid, other=0) != 0)
        if tl.sum(use_fast.to(tl.int32), axis=0) > 0:
            mf_safe = tl.where(use_fast, mat_idx, 0)
            e_start = tl.load(mat_e_start_ptr + mf_safe, mask=use_fast, other=0)
            e_count = tl.load(mat_e_count_ptr + mf_safe, mask=use_fast, other=2)
            last = tl.maximum(e_count - 1, 1)

            e_lo = tl.load(mat_e_grid_ptr + e_start, mask=use_fast, other=1.0e-5)
            e_hi = tl.load(mat_e_grid_ptr + e_start + last, mask=use_fast, other=2.0e7)
            in_r = use_fast & (E > e_lo) & (E < e_hi)

            lmin = tl.load(mat_log_e_min_ptr + mf_safe, mask=in_r, other=-12.0)
            idlog = tl.load(mat_inv_dlog_e_ptr + mf_safe, mask=in_r, other=1.0)
            h_f = tl.math.floor((tl.math.log(tl.maximum(E, 1.0e-30)) - lmin) * idlog)
            h = tl.minimum(tl.maximum(h_f.to(tl.int32), 0), N_HASH - 1)
            h_base = mf_safe * N_HASH
            lo = tl.load(mat_hash_table_ptr + h_base + h, mask=in_r, other=0)
            h_next = tl.minimum(h + 1, N_HASH - 1)
            hi_cand = tl.load(mat_hash_table_ptr + h_base + h_next, mask=in_r, other=last) + 1
            hi = tl.where(h < N_HASH - 1, tl.minimum(hi_cand, last), last)
            lo = tl.minimum(lo, last - 1)
            hi = tl.maximum(hi, lo + 1)

            e_at_lo = tl.load(mat_e_grid_ptr + e_start + lo, mask=in_r, other=0.0)
            lo = tl.where(in_r & (E < e_at_lo), 0, lo)
            e_at_hi = tl.load(mat_e_grid_ptr + e_start + hi, mask=in_r, other=1.0e30)
            hi = tl.where(in_r & (E > e_at_hi), last, hi)

            go = in_r & (hi - lo > 1)
            step = 0
            while (step < 22) & (tl.sum(go.to(tl.int32), axis=0) > 0):
                mid = (lo + hi) >> 1
                em = tl.load(mat_e_grid_ptr + e_start + mid, mask=go, other=0.0)
                lo = tl.where(go & (em <= E), mid, lo)
                hi = tl.where(go & (em > E), mid, hi)
                go = in_r & (hi - lo > 1)
                step = step + 1

            i_loc = tl.where(E <= e_lo, 0, tl.where(E >= e_hi, last - 1, lo))
            g0 = e_start + i_loc
            g1 = g0 + 1
            E0 = tl.load(mat_e_grid_ptr + g0, mask=use_fast, other=0.0)
            E1 = tl.load(mat_e_grid_ptr + g1, mask=use_fast, other=1.0)
            f = tl.where(
                E <= e_lo,
                0.0,
                tl.where(E >= e_hi, 1.0, (E - E0) / tl.where(E1 > E0, E1 - E0, 1.0)),
            )
            f = tl.minimum(tl.maximum(f, 0.0), 1.0)
            omf = 1.0 - f

            st_f = omf * tl.load(mat_xs_tot_ptr + g0, mask=use_fast, other=0.0) + f * tl.load(mat_xs_tot_ptr + g1, mask=use_fast, other=0.0)
            sa_f = omf * tl.load(mat_xs_abs_ptr + g0, mask=use_fast, other=0.0) + f * tl.load(mat_xs_abs_ptr + g1, mask=use_fast, other=0.0)
            sf_f = omf * tl.load(mat_xs_fiss_ptr + g0, mask=use_fast, other=0.0) + f * tl.load(mat_xs_fiss_ptr + g1, mask=use_fast, other=0.0)
            snf_f = omf * tl.load(mat_xs_nufiss_ptr + g0, mask=use_fast, other=0.0) + f * tl.load(mat_xs_nufiss_ptr + g1, mask=use_fast, other=0.0)

            sig_t = tl.where(use_fast, st_f, sig_t)
            sig_abs = tl.where(use_fast, sa_f, sig_abs)
            sig_fiss = tl.where(use_fast, sf_f, sig_fiss)
            sig_nuf = tl.where(use_fast, snf_f, sig_nuf)
            if HAS_KAPPA_FISSION:
                skf_f = omf * tl.load(mat_xs_kf_ptr + g0, mask=use_fast, other=0.0) + f * tl.load(mat_xs_kf_ptr + g1, mask=use_fast, other=0.0)
                sig_kf = tl.where(use_fast, skf_f, sig_kf)
            if HAS_HEATING_LOCAL:
                hl901_f = omf * tl.load(mat_xs_hl_901_ptr + g0, mask=use_fast, other=0.0) + f * tl.load(mat_xs_hl_901_ptr + g1, mask=use_fast, other=0.0)
                hlkf_f = omf * tl.load(mat_xs_hl_kfiss_ptr + g0, mask=use_fast, other=0.0) + f * tl.load(mat_xs_hl_kfiss_ptr + g1, mask=use_fast, other=0.0)
                sig_hl = tl.where(use_fast, keff_hl * hl901_f + (1.0 - keff_hl) * hlkf_f, sig_hl)

            # Exact Delta-URR: adjust only the URR nuclides whose individual [emin, emax] contains E
            if HAS_URR:
                u_emin = tl.load(mat_urr_emin_ptr + mf_safe, mask=use_fast, other=1.0e30)
                u_emax = tl.load(mat_urr_emax_ptr + mf_safe, mask=use_fast, other=-1.0)
                in_urr_win = use_fast & (E > u_emin) & (E < u_emax)
                if tl.sum(in_urr_win.to(tl.int32), axis=0) > 0:
                    mu_start = tl.load(mat_urr_start_ptr + mf_safe, mask=in_urr_win, other=0)
                    mu_count = tl.load(mat_urr_count_ptr + mf_safe, mask=in_urr_win, other=0)
                    uj = tl.zeros(E.shape, dtype=tl.int32)
                    ulm = in_urr_win & (uj < mu_count)
                    while tl.sum(ulm.to(tl.int32), axis=0) > 0:
                        uslot = mu_start + uj
                        nidx_u = tl.load(mat_urr_nuc_idx_ptr + uslot, mask=ulm, other=0)
                        n_safe_u = tl.where(ulm, nidx_u, 0)
                        u_idx = tl.load(nuc_urr_idx_ptr + n_safe_u, mask=ulm, other=-1)
                        u_safe = tl.where(ulm & (u_idx >= 0), u_idx, 0)
                        nu_emin = tl.load(urr_e_min_ptr + u_safe, mask=ulm, other=1.0e30)
                        nu_emax = tl.load(urr_e_max_ptr + u_safe, mask=ulm, other=-1.0)
                        hit_u = ulm & (u_idx >= 0) & (E > nu_emin) & (E < nu_emax)
                        if tl.sum(hit_u.to(tl.int32), axis=0) > 0:
                            dens_u = tl.load(mat_urr_dens_ptr + uslot, mask=hit_u, other=0.0)
                            xs_t_sm, xs_el_sm, xs_abs_sm, xs_fiss_sm, xs_nuf_sm, il_u, f_u, g0_u = _ce_eval_nuc_smooth_xs(
                                n_safe_u, E, hit_u,
                                nuc_e_start_ptr, nuc_e_count_ptr,
                                nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
                                e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
                            )
                            u_t, _, u_abs, u_fi, u_nf = _ce_sample_urr_xs(
                                n_safe_u, u_safe, E, urr_seed, hit_u,
                                il_u, f_u, xs_el_sm, xs_abs_sm, xs_fiss_sm, xs_nuf_sm,
                                urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
                                urr_tab_offset_ptr,
                                urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
                                urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
                            )
                            d_fiss = u_fi - xs_fiss_sm
                            sig_t = tl.where(hit_u, sig_t + dens_u * (u_t - xs_t_sm), sig_t)
                            sig_abs = tl.where(hit_u, sig_abs + dens_u * (u_abs - xs_abs_sm), sig_abs)
                            sig_fiss = tl.where(hit_u, sig_fiss + dens_u * d_fiss, sig_fiss)
                            sig_nuf = tl.where(hit_u, sig_nuf + dens_u * (u_nf - xs_nuf_sm), sig_nuf)
                            if HAS_KAPPA_FISSION:
                                fq_u = tl.load(nuc_fiss_q_ptr + n_safe_u, mask=hit_u, other=0.0)
                                sig_kf = tl.where(hit_u, sig_kf + dens_u * fq_u * d_fiss, sig_kf)
                            if HAS_HEATING_LOCAL:
                                omf_u = 1.0 - f_u
                                hl_q_u = (
                                    omf_u * tl.load(xs_hl_qfiss_ptr + g0_u, mask=hit_u, other=0.0)
                                    + f_u * tl.load(xs_hl_qfiss_ptr + g0_u + 1, mask=hit_u, other=0.0)
                                )
                                sig_hl = tl.where(
                                    hit_u, sig_hl + dens_u * (1.0 - keff_hl) * hl_q_u * d_fiss, sig_hl
                                )
                        uj = uj + 1
                        ulm = in_urr_win & (uj < mu_count)
                    sig_t = tl.where(in_urr_win, tl.maximum(sig_t, 0.0), sig_t)
                    sig_abs = tl.where(in_urr_win, tl.maximum(sig_abs, 0.0), sig_abs)
                    sig_fiss = tl.where(in_urr_win, tl.maximum(sig_fiss, 0.0), sig_fiss)
                    sig_nuf = tl.where(in_urr_win, tl.maximum(sig_nuf, 0.0), sig_nuf)

        use_slow = valid & (~use_fast)
        if tl.sum(use_slow.to(tl.int32), axis=0) > 0:
            st_s, _, sa_s, sf_s, snf_s, shl_s, skf_s = _ce_eval_mat_xs(
                mat_idx, E, urr_seed, use_slow, keff_hl,
                mat_nuc_start_ptr, mat_nuc_count_ptr,
                mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
                nuc_e_start_ptr, nuc_e_count_ptr,
                nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
                e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
                nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr,
                sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
                sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
                sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
                nuc_urr_idx_ptr,
                urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
                urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
                urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
                urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
                HAS_SAB, HAS_SAB_EL, HAS_URR, HAS_KAPPA_FISSION, HAS_HEATING_LOCAL,
            )
            sig_t = tl.where(use_slow, st_s, sig_t)
            sig_abs = tl.where(use_slow, sa_s, sig_abs)
            sig_fiss = tl.where(use_slow, sf_s, sig_fiss)
            sig_nuf = tl.where(use_slow, snf_s, sig_nuf)
            if HAS_HEATING_LOCAL:
                sig_hl = tl.where(use_slow, shl_s, sig_hl)
            if HAS_KAPPA_FISSION:
                sig_kf = tl.where(use_slow, skf_s, sig_kf)
    else:
        sig_t, _, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf = _ce_eval_mat_xs(
            mat_idx, E, urr_seed, valid, keff_hl,
            mat_nuc_start_ptr, mat_nuc_count_ptr,
            mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
            nuc_e_start_ptr, nuc_e_count_ptr,
            nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
            e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
            nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr,
            sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
            sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
            sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
            nuc_urr_idx_ptr,
            urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
            urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
            urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
            urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
            HAS_SAB, HAS_SAB_EL, HAS_URR, HAS_KAPPA_FISSION, HAS_HEATING_LOCAL,
        )

    return sig_t, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf


# ==============================================================================
# Weight Windows Lookup and Splitting / Russian Roulette Helper
# ==============================================================================


@triton.jit
def _ce_ww_lookup(
    rx, ry, rz, E, active,
    ww_mesh_type: tl.constexpr,
    ww_n_mesh, ww_n_ebins,
    ww_reg_nx, ww_reg_ny, ww_reg_nz,
    ww_reg_llx, ww_reg_lly, ww_reg_llz,
    ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
    ww_reg_zunb: tl.constexpr,
    ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
    ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
    ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
    ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
):
    """Look up (lower, upper) weight window bounds at (rx, ry, rz, E). Returns (-1, -1) if outside."""
    zero_i = tl.zeros(rx.shape, dtype=tl.int32)
    mbin = tl.full(rx.shape, -1, tl.int32)
    if ww_mesh_type == MESH_REGULAR:
        ix = tl.math.floor((rx - ww_reg_llx) * ww_reg_iwx).to(tl.int32)
        iy = tl.math.floor((ry - ww_reg_lly) * ww_reg_iwy).to(tl.int32)
        if ww_reg_zunb:
            iz = zero_i
            in_z = tl.full(rx.shape, True, tl.int1)
        else:
            iz = tl.math.floor((rz - ww_reg_llz) * ww_reg_iwz).to(tl.int32)
            in_z = (iz >= 0) & (iz < ww_reg_nz)
        in_m = active & (ix >= 0) & (ix < ww_reg_nx) & (iy >= 0) & (iy < ww_reg_ny) & in_z
        mbin = tl.where(in_m, (iz * ww_reg_ny + iy) * ww_reg_nx + ix, -1)
    elif ww_mesh_type == MESH_CYLINDRICAL:
        dx = rx - ww_cyl_ox
        dy = ry - ww_cyl_oy
        dz = rz - ww_cyl_oz
        rad = tl.math.sqrt(dx * dx + dy * dy)
        r_min = tl.load(ww_cyl_r_ptr)
        r_max = tl.load(ww_cyl_r_ptr + ww_cyl_nr)
        z_min = tl.load(ww_cyl_z_ptr)
        z_max = tl.load(ww_cyl_z_ptr + ww_cyl_nz)
        in_rz = active & (rad >= r_min) & (rad <= r_max) & (dz >= z_min) & (dz <= z_max)

        ir = _ce_bsearch_grid(ww_cyl_r_ptr, zero_i, zero_i + (ww_cyl_nr + 1), rad, in_rz)
        ir = tl.minimum(tl.maximum(ir, 0), ww_cyl_nr - 1)
        iz = _ce_bsearch_grid(ww_cyl_z_ptr, zero_i, zero_i + (ww_cyl_nz + 1), dz, in_rz)
        iz = tl.minimum(tl.maximum(iz, 0), ww_cyl_nz - 1)

        if ww_cyl_nphi == 1:
            iphi = zero_i
            in_phi = in_rz
        else:
            phi = libdevice.atan2(dy, dx)
            phi = tl.where(phi < 0.0, phi + TWO_PI_F64, phi)
            p_min = tl.load(ww_cyl_phi_ptr)
            p_max = tl.load(ww_cyl_phi_ptr + ww_cyl_nphi)
            in_phi = in_rz & (phi >= p_min) & (phi <= p_max)
            iphi = _ce_bsearch_grid(ww_cyl_phi_ptr, zero_i, zero_i + (ww_cyl_nphi + 1), phi, in_phi)
            iphi = tl.minimum(tl.maximum(iphi, 0), ww_cyl_nphi - 1)

        mbin = tl.where(in_phi, (iz * ww_cyl_nphi + iphi) * ww_cyl_nr + ir, -1)

    in_m = active & (mbin >= 0)
    e_min = tl.load(ww_ebounds_ptr)
    e_max = tl.load(ww_ebounds_ptr + ww_n_ebins)
    in_e = in_m & (E >= e_min) & (E <= e_max)
    ebin = _ce_lower_bound_index(ww_ebounds_ptr, zero_i, zero_i + (ww_n_ebins + 1), E, in_e)
    ebin = tl.minimum(tl.maximum(ebin, 0), ww_n_ebins - 1)

    flat = ebin * ww_n_mesh + tl.where(in_e, mbin, 0)
    lb = tl.load(ww_lower_ptr + flat, mask=in_e, other=-1.0)
    ub = tl.load(ww_upper_ptr + flat, mask=in_e, other=-1.0)
    return tl.where(in_e, lb, -1.0), tl.where(in_e, ub, -1.0)


@triton.jit
def _ce_apply_ww(
    rx, ry, rz, ux, uy, uz, E, wgt, rng, cell, last_surf, active,
    ww_mesh_type: tl.constexpr,
    ww_n_mesh, ww_n_ebins,
    ww_reg_nx, ww_reg_ny, ww_reg_nz,
    ww_reg_llx, ww_reg_lly, ww_reg_llz,
    ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
    ww_reg_zunb: tl.constexpr,
    ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
    ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
    ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
    ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
    ww_survival_ratio, ww_max_split, ww_weight_cutoff,
    sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
    sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
    sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
    sec_count_ptr, sec_cap,
):
    """Apply OpenMC weight windows (splitting into secondary bank + Russian roulette)."""
    lb, ub = _ce_ww_lookup(
        rx, ry, rz, E, active,
        ww_mesh_type, ww_n_mesh, ww_n_ebins,
        ww_reg_nx, ww_reg_ny, ww_reg_nz,
        ww_reg_llx, ww_reg_lly, ww_reg_llz,
        ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
        ww_reg_zunb,
        ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
        ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
        ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
        ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
    )
    has_bounds = active & (lb > 0.0) & (ub > lb)
    alive = active

    # Splitting: wgt > ub
    do_split = has_bounds & (wgt > ub)
    if tl.sum(do_split.to(tl.int32), axis=0) > 0:
        n_sp_f = tl.math.ceil(wgt / tl.where(do_split, ub, 1.0))
        n_sp = tl.minimum(tl.maximum(n_sp_f.to(tl.int32), 2), ww_max_split)
        n_extra = tl.where(do_split, n_sp - 1, 0)
        new_w = tl.where(do_split, wgt / n_sp.to(tl.float64), wgt)
        wgt = new_w

        # Push n_extra clones to secondary bank with independent split RNG streams
        blk_extra = tl.sum(n_extra, axis=0)
        if blk_extra > 0:
            blk_base = tl.atomic_add(sec_count_ptr, blk_extra)
            base_slot = blk_base + tl.cumsum(n_extra, axis=0) - n_extra
            k = tl.zeros(rx.shape, dtype=tl.int32)
            km = do_split & (k < n_extra)
            while tl.sum(km.to(tl.int32), axis=0) > 0:
                rng, xi_s = _pcg64_next(rng, True)
                # Mix child RNG state so split clones diverge cleanly
                child_rng = rng ^ (
                    (k.to(tl.uint64) + tl.full([], 1, tl.uint64)) * tl.full([], 0x9E3779B97F4A7C15, tl.uint64)
                )
                slot = base_slot + k
                ok = km & (slot < sec_cap)
                tl.store(sec_rx_ptr + slot, rx, mask=ok)
                tl.store(sec_ry_ptr + slot, ry, mask=ok)
                tl.store(sec_rz_ptr + slot, rz, mask=ok)
                tl.store(sec_ux_ptr + slot, ux, mask=ok)
                tl.store(sec_uy_ptr + slot, uy, mask=ok)
                tl.store(sec_uz_ptr + slot, uz, mask=ok)
                tl.store(sec_E_ptr + slot, E, mask=ok)
                tl.store(sec_wgt_ptr + slot, new_w, mask=ok)
                tl.store(sec_rng_ptr + slot, child_rng, mask=ok)
                tl.store(sec_last_surf_ptr + slot, last_surf, mask=ok)
                k = k + 1
                km = do_split & (k < n_extra)

    # Russian roulette: wgt < lb
    do_rr = has_bounds & (wgt < lb)
    if tl.sum(do_rr.to(tl.int32), axis=0) > 0:
        below_cut = do_rr & (wgt < ww_weight_cutoff)
        alive = tl.where(below_cut, False, alive)
        play_rr = do_rr & (~below_cut)
        wgt_surv = tl.minimum(lb * ww_survival_ratio, ub)
        p_surv = wgt / tl.where(play_rr, wgt_surv, 1.0)
        rng, xi_rr = _pcg64_next(rng, True)
        survives = xi_rr < p_surv
        wgt = tl.where(play_rr & survives, wgt_surv, wgt)
        alive = tl.where(play_rr & (~survives), False, alive)

    return wgt, rng, alive


# ==============================================================================
# CE Tally Scoring (Cell, Material, Universe, Energy, EnergyFunction, Particle,
#                   RegularMesh DDA, and CylindricalMesh Exact Segment Traversal)
# ==============================================================================


@triton.jit
def _ce_score_val_for_code(
    sc, flux_val, sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
):
    """Map score code to tally contribution (flux_val = d_step * wgt * efunc_mult, or wgt/sig_t)."""
    sig_sc = sig_t - sig_abs
    val = tl.where(sc == SCORE_FLUX, flux_val, 0.0)
    val = tl.where(sc == SCORE_FISSION, tl.where(is_void, 0.0, flux_val * sig_fiss), val)
    val = tl.where(sc == SCORE_NU_FISSION, tl.where(is_void, 0.0, flux_val * sig_nufiss), val)
    val = tl.where(sc == SCORE_ABSORPTION, tl.where(is_void, 0.0, flux_val * sig_abs), val)
    val = tl.where(sc == SCORE_SCATTER, tl.where(is_void, 0.0, flux_val * sig_sc), val)
    val = tl.where(sc == SCORE_TOTAL, tl.where(is_void, 0.0, flux_val * sig_t), val)
    if HAS_HEATING_LOCAL:
        val = tl.where(sc == SCORE_HEATING_LOCAL, tl.where(is_void, 0.0, flux_val * sig_hl), val)
    if HAS_KAPPA_FISSION:
        val = tl.where(sc == SCORE_KAPPA_FISSION, tl.where(is_void, 0.0, flux_val * sig_kf), val)
    return val


@triton.jit
def _ce_emit_scores(
    active, base_bin, flux_val, sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
    t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
    tally_score_codes_ptr, tally_batch_buf_ptr,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
):
    """Atomic-add all score bins for one tally and one filter bin."""
    stripe = stripe_seed & (t_stripes - 1)
    s_base = t_off + stripe * t_nvals + base_bin * t_nsc
    si = 0
    while si < t_nsc:
        sc = tl.load(tally_score_codes_ptr + t_scs + si)
        val = _ce_score_val_for_code(
            sc, flux_val, sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
            HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
        )
        tl.atomic_add(tally_batch_buf_ptr + s_base + si, val, mask=active & (val != 0.0))
        si = si + 1


@triton.jit
def _ce_score_cyl_mesh(
    active, cm_idx, mesh_stride, base_fbin,
    x0, y0, z0, ux, uy, uz, d_step, wgt_mult,
    sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
    t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
    cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
    cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
    cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
    cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
    tally_score_codes_ptr, tally_batch_buf_ptr,
    INF_DIST: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
):
    """Exact ray-segment traversal across a CylindricalMesh (r, phi, z)."""
    nr = tl.load(cyl_nr_ptr + cm_idx)
    nphi = tl.load(cyl_nphi_ptr + cm_idx)
    nz = tl.load(cyl_nz_ptr + cm_idx)
    ox = tl.load(cyl_ox_ptr + cm_idx)
    oy = tl.load(cyl_oy_ptr + cm_idx)
    oz = tl.load(cyl_oz_ptr + cm_idx)
    r_st = tl.load(cyl_r_start_ptr + cm_idx)
    p_st = tl.load(cyl_phi_start_ptr + cm_idx)
    z_st = tl.load(cyl_z_start_ptr + cm_idx)

    r_min = tl.load(cyl_r_grid_ptr + r_st)
    r_max = tl.load(cyl_r_grid_ptr + r_st + nr)
    z_min = tl.load(cyl_z_grid_ptr + z_st)
    z_max = tl.load(cyl_z_grid_ptr + z_st + nz)

    px = x0 - ox
    py = y0 - oy
    pz = z0 - oz
    zero_v = tl.zeros_like(x0)
    inf_v = tl.full(x0.shape, INF_DIST, tl.float64)

    # 1) Clip [0, d_step] to z in [z_min, z_max]
    t0 = zero_v
    t1 = d_step
    inv_uz = _safe_inv(uz, INF_DIST)
    tz0 = tl.where(uz != 0.0, (z_min - pz) * inv_uz, tl.where((pz >= z_min) & (pz <= z_max), -inf_v, inf_v))
    tz1 = tl.where(uz != 0.0, (z_max - pz) * inv_uz, tl.where((pz >= z_min) & (pz <= z_max), inf_v, -inf_v))
    t0 = tl.maximum(t0, tl.minimum(tz0, tz1))
    t1 = tl.minimum(t1, tl.maximum(tz0, tz1))

    # 2) Clip [t0, t1] to outer cylinder r <= r_max
    a_r = ux * ux + uy * uy
    b_r = px * ux + py * uy
    c_r = px * px + py * py - r_max * r_max
    disc = b_r * b_r - a_r * c_r
    has_ar = a_r > 1.0e-24
    sqrt_d = tl.math.sqrt(tl.maximum(disc, zero_v))
    inv_ar = tl.where(has_ar, 1.0 / tl.where(has_ar, a_r, 1.0), 0.0)
    tr0 = tl.where(has_ar, (-b_r - sqrt_d) * inv_ar, tl.where(c_r <= 0.0, -inf_v, inf_v))
    tr1 = tl.where(has_ar, (-b_r + sqrt_d) * inv_ar, tl.where(c_r <= 0.0, inf_v, -inf_v))
    hit_outer = tl.where(has_ar, disc > 0.0, c_r <= 0.0)
    t0 = tl.maximum(t0, tr0)
    t1 = tl.minimum(t1, tr1)

    trv = active & hit_outer & (t1 > t0 + 1.0e-12)
    t_cur = t0
    zero_i = tl.zeros(x0.shape, dtype=tl.int32)
    r_st_v = zero_i + r_st
    p_st_v = zero_i + p_st
    z_st_v = zero_i + z_st
    nr1_v = zero_i + (nr + 1)
    np1_v = zero_i + (nphi + 1)
    nz1_v = zero_i + (nz + 1)

    max_segs = 2 * (nr + nz + nphi) + 8
    seg = 0
    while (seg < max_segs) & (tl.sum(trv.to(tl.int32), axis=0) > 0):
        # Probe slightly forward from t_cur so boundary points resolve into the forward cell
        t_probe = tl.minimum(t_cur + tl.minimum(1.0e-9, 0.5 * (t1 - t_cur)), t1)
        qx = px + t_probe * ux
        qy = py + t_probe * uy
        qz = pz + t_probe * uz
        rad = tl.math.sqrt(qx * qx + qy * qy)

        # Current position at t_cur for exact distances
        cx = px + t_cur * ux
        cy = py + t_cur * uy
        cz = pz + t_cur * uz

        in_r_hole = rad < r_min
        ir = _ce_bsearch_grid(cyl_r_grid_ptr, r_st_v, nr1_v, rad, trv)
        ir = tl.minimum(tl.maximum(ir, 0), nr - 1)
        iz = _ce_bsearch_grid(cyl_z_grid_ptr, z_st_v, nz1_v, qz, trv)
        iz = tl.minimum(tl.maximum(iz, 0), nz - 1)

        # Distance to next z grid plane
        z_target = tl.where(
            uz > 0.0,
            tl.load(cyl_z_grid_ptr + z_st + iz + 1, mask=trv, other=z_max),
            tl.load(cyl_z_grid_ptr + z_st + iz, mask=trv, other=z_min),
        )
        dt_z = tl.where(uz != 0.0, (z_target - cz) * inv_uz, inf_v)
        dt_z = tl.where(dt_z > 1.0e-12, dt_z, inf_v)

        # Distance to inner / outer r cylinder of current ring (or r_min if inside hole)
        r_in_ring = tl.load(cyl_r_grid_ptr + r_st + ir, mask=trv, other=r_min)
        r_out_ring = tl.load(cyl_r_grid_ptr + r_st + ir + 1, mask=trv, other=r_max)
        r_out_eff = tl.where(in_r_hole, r_min, r_out_ring)

        b_c = cx * ux + cy * uy
        c_out = cx * cx + cy * cy - r_out_eff * r_out_eff
        d_out_disc = b_c * b_c - a_r * c_out
        dt_rout = tl.where(
            has_ar & (d_out_disc >= 0.0),
            (-b_c + tl.math.sqrt(tl.maximum(d_out_disc, zero_v))) * inv_ar,
            inf_v,
        )
        dt_rout = tl.where(dt_rout > 1.0e-12, dt_rout, inf_v)

        dt_rin = inf_v
        check_in = (~in_r_hole) & (r_in_ring > 0.0) & has_ar & (b_c < 0.0)
        c_in = cx * cx + cy * cy - r_in_ring * r_in_ring
        d_in_disc = b_c * b_c - a_r * c_in
        dt_rin_cand = (-b_c - tl.math.sqrt(tl.maximum(d_in_disc, zero_v))) * inv_ar
        dt_rin = tl.where(check_in & (d_in_disc > 0.0) & (dt_rin_cand > 1.0e-12), dt_rin_cand, inf_v)

        dt_next = tl.minimum(dt_z, tl.minimum(dt_rout, dt_rin))

        # Optional phi-plane intersections if nphi > 1
        iphi = tl.zeros(x0.shape, dtype=tl.int32)
        in_phi_b = trv
        if nphi > 1:
            phi = libdevice.atan2(qy, qx)
            phi = tl.where(phi < 0.0, phi + TWO_PI_F64, phi)
            p_min = tl.load(cyl_phi_grid_ptr + p_st)
            p_max = tl.load(cyl_phi_grid_ptr + p_st + nphi)
            in_phi_b = trv & (phi >= p_min) & (phi <= p_max)
            iphi = _ce_bsearch_grid(cyl_phi_grid_ptr, p_st_v, np1_v, phi, in_phi_b)
            iphi = tl.minimum(tl.maximum(iphi, 0), nphi - 1)
            # Distance to phi_0 and phi_1 half-planes: (-sin(p)*x + cos(p)*y = 0)
            p0 = tl.load(cyl_phi_grid_ptr + p_st + iphi, mask=trv, other=0.0)
            p1 = tl.load(cyl_phi_grid_ptr + p_st + iphi + 1, mask=trv, other=TWO_PI_F64)
            nx0 = -libdevice.sin(p0)
            ny0 = libdevice.cos(p0)
            den0 = nx0 * ux + ny0 * uy
            dt_p0 = tl.where(tl.abs(den0) > 1.0e-15, -(nx0 * cx + ny0 * cy) / tl.where(tl.abs(den0) > 1.0e-15, den0, 1.0), inf_v)
            dt_p0 = tl.where(dt_p0 > 1.0e-12, dt_p0, inf_v)
            nx1 = -libdevice.sin(p1)
            ny1 = libdevice.cos(p1)
            den1 = nx1 * ux + ny1 * uy
            dt_p1 = tl.where(tl.abs(den1) > 1.0e-15, -(nx1 * cx + ny1 * cy) / tl.where(tl.abs(den1) > 1.0e-15, den1, 1.0), inf_v)
            dt_p1 = tl.where(dt_p1 > 1.0e-12, dt_p1, inf_v)
            dt_next = tl.minimum(dt_next, tl.minimum(dt_p0, dt_p1))

        dt = tl.minimum(t1 - t_cur, dt_next)
        score_m = trv & (~in_r_hole) & in_phi_b & (dt > 0.0) & (rad <= r_max + 1.0e-10) & (qz >= z_min - 1.0e-10) & (qz <= z_max + 1.0e-10)
        mbin = (iz * nphi + iphi) * nr + ir
        fbin = base_fbin + mbin * mesh_stride
        _ce_emit_scores(
            score_m, fbin, dt * wgt_mult,
            sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
            t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
            tally_score_codes_ptr, tally_batch_buf_ptr,
            HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
        )

        t_cur = t_cur + tl.maximum(dt, 1.0e-12)
        trv = trv & (t_cur < t1 - 1.0e-12)
        seg = seg + 1


@triton.jit
def _ce_score_reg_mesh(
    active, m_idx, mesh_stride, base_fbin,
    x0, y0, z0, ux, uy, uz, inv_ux, inv_uy, inv_uz, d_step, wgt_mult,
    sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
    t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr,
    mesh_zunb_ptr,
    tally_score_codes_ptr, tally_batch_buf_ptr,
    INF_DIST: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
):
    """Exact 3D DDA traversal across a RegularMesh for tracklength scoring."""
    nx = tl.load(mesh_nx_ptr + m_idx)
    ny = tl.load(mesh_ny_ptr + m_idx)
    nz = tl.load(mesh_nz_ptr + m_idx)
    llx = tl.load(mesh_llx_ptr + m_idx).to(tl.float64)
    lly = tl.load(mesh_lly_ptr + m_idx).to(tl.float64)
    llz = tl.load(mesh_llz_ptr + m_idx).to(tl.float64)
    urx = tl.load(mesh_urx_ptr + m_idx).to(tl.float64)
    ury = tl.load(mesh_ury_ptr + m_idx).to(tl.float64)
    urz = tl.load(mesh_urz_ptr + m_idx).to(tl.float64)
    wx = tl.load(mesh_wx_ptr + m_idx).to(tl.float64)
    wy = tl.load(mesh_wy_ptr + m_idx).to(tl.float64)
    wz = tl.load(mesh_wz_ptr + m_idx).to(tl.float64)
    iwx = tl.load(mesh_iwx_ptr + m_idx).to(tl.float64)
    iwy = tl.load(mesh_iwy_ptr + m_idx).to(tl.float64)
    iwz = tl.load(mesh_iwz_ptr + m_idx).to(tl.float64)
    zunb = tl.load(mesh_zunb_ptr + m_idx) != 0

    inf_v = tl.full(x0.shape, INF_DIST, tl.float64)
    zero_v = tl.zeros_like(x0)

    tx0 = tl.where(ux != 0.0, (llx - x0) * inv_ux, tl.where((x0 >= llx) & (x0 <= urx), -inf_v, inf_v))
    tx1 = tl.where(ux != 0.0, (urx - x0) * inv_ux, tl.where((x0 >= llx) & (x0 <= urx), inf_v, -inf_v))
    ty0 = tl.where(uy != 0.0, (lly - y0) * inv_uy, tl.where((y0 >= lly) & (y0 <= ury), -inf_v, inf_v))
    ty1 = tl.where(uy != 0.0, (ury - y0) * inv_uy, tl.where((y0 >= lly) & (y0 <= ury), inf_v, -inf_v))

    t0 = tl.maximum(zero_v, tl.maximum(tl.minimum(tx0, tx1), tl.minimum(ty0, ty1)))
    t1 = tl.minimum(d_step, tl.minimum(tl.maximum(tx0, tx1), tl.maximum(ty0, ty1)))
    if not zunb:
        tz0 = tl.where(uz != 0.0, (llz - z0) * inv_uz, tl.where((z0 >= llz) & (z0 <= urz), -inf_v, inf_v))
        tz1 = tl.where(uz != 0.0, (urz - z0) * inv_uz, tl.where((z0 >= llz) & (z0 <= urz), inf_v, -inf_v))
        t0 = tl.maximum(t0, tl.minimum(tz0, tz1))
        t1 = tl.minimum(t1, tl.maximum(tz0, tz1))

    trv = active & (t1 > t0 + 1.0e-12)
    t_cur = t0
    sx = x0 + (t_cur + tl.minimum(1.0e-10, 0.5 * (t1 - t_cur))) * ux
    sy = y0 + (t_cur + tl.minimum(1.0e-10, 0.5 * (t1 - t_cur))) * uy
    sz = z0 + (t_cur + tl.minimum(1.0e-10, 0.5 * (t1 - t_cur))) * uz

    ix = tl.minimum(tl.maximum(tl.math.floor((sx - llx) * iwx).to(tl.int32), 0), nx - 1)
    iy = tl.minimum(tl.maximum(tl.math.floor((sy - lly) * iwy).to(tl.int32), 0), ny - 1)
    iz = tl.zeros(x0.shape, dtype=tl.int32) if zunb else tl.minimum(tl.maximum(tl.math.floor((sz - llz) * iwz).to(tl.int32), 0), nz - 1)

    step_x = tl.where(ux > 0.0, 1, -1)
    step_y = tl.where(uy > 0.0, 1, -1)
    step_z = tl.where(uz > 0.0, 1, -1)
    bx = llx + (ix + tl.where(ux > 0.0, 1, 0)).to(tl.float64) * wx
    by = lly + (iy + tl.where(uy > 0.0, 1, 0)).to(tl.float64) * wy
    bz = llz + (iz + tl.where(uz > 0.0, 1, 0)).to(tl.float64) * wz
    t_max_x = tl.where(ux != 0.0, (bx - x0) * inv_ux, inf_v)
    t_max_y = tl.where(uy != 0.0, (by - y0) * inv_uy, inf_v)
    t_max_z = inf_v if zunb else tl.where(uz != 0.0, (bz - z0) * inv_uz, inf_v)
    t_dx = tl.where(ux != 0.0, tl.abs(wx * inv_ux), inf_v)
    t_dy = tl.where(uy != 0.0, tl.abs(wy * inv_uy), inf_v)
    t_dz = inf_v if zunb else tl.where(uz != 0.0, tl.abs(wz * inv_uz), inf_v)

    max_dda = nx + ny + nz + 4
    k = 0
    while (k < max_dda) & (tl.sum(trv.to(tl.int32), axis=0) > 0):
        t_next = tl.minimum(t1, tl.minimum(t_max_x, tl.minimum(t_max_y, t_max_z)))
        dt = tl.maximum(zero_v, t_next - t_cur)
        in_vox = trv & (dt > 0.0) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        mbin = (iz * ny + iy) * nx + ix
        fbin = base_fbin + mbin * mesh_stride
        _ce_emit_scores(
            in_vox, fbin, dt * wgt_mult,
            sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
            t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
            tally_score_codes_ptr, tally_batch_buf_ptr,
            HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
        )
        t_cur = t_next
        go_x = trv & (t_max_x <= t_max_y) & (t_max_x <= t_max_z)
        go_y = trv & (~go_x) & (t_max_y <= t_max_z)
        go_z = trv & (~go_x) & (~go_y)
        ix = tl.where(go_x, ix + step_x, ix)
        t_max_x = tl.where(go_x, t_max_x + t_dx, t_max_x)
        iy = tl.where(go_y, iy + step_y, iy)
        t_max_y = tl.where(go_y, t_max_y + t_dy, t_max_y)
        iz = tl.where(go_z, iz + step_z, iz)
        t_max_z = tl.where(go_z, t_max_z + t_dz, t_max_z)
        trv = trv & (t_cur < t1 - 1.0e-12) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        k = k + 1


@triton.jit
def _ce_score_tallies(
    active, target_est: tl.constexpr,
    x0, y0, z0, ux, uy, uz, inv_ux, inv_uy, inv_uz,
    d_step, E, wgt, cell_idx, mat_idx, univ_idx,
    sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf,
    stripe_seed,
    n_tallies,
    n_cells, n_mats, n_univs,
    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
    tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
    tally_cell_idx_ptr, tally_cell_stride_ptr,
    tally_mat_idx_ptr, tally_mat_stride_ptr,
    tally_univ_idx_ptr, tally_univ_stride_ptr,
    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
    cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
    cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
    cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
    cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
    tally_batch_buf_ptr,
    INF_DIST: tl.constexpr,
    HAS_REG_MESH: tl.constexpr,
    HAS_CYL_MESH: tl.constexpr,
    HAS_EFUNC: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
):
    """Score all CE tallies matching target_est (EST_TRACKLENGTH or EST_COLLISION)."""
    is_void = mat_idx < 0
    zero_i = tl.zeros(x0.shape, dtype=tl.int32)

    ti = 0
    while ti < n_tallies:
        t_est = tl.load(tally_est_ptr + ti)
        if t_est == target_est:
            t_pfbin = tl.load(tally_pfilt_bin_ptr + ti)
            if t_pfbin != -2:
                tm = active
                fbin = zero_i
                if t_pfbin >= 0:
                    t_pfstr = tl.load(tally_pfilt_stride_ptr + ti)
                    fbin = fbin + t_pfbin * t_pfstr

                # CellFilter
                c_lidx = tl.load(tally_cell_idx_ptr + ti)
                if c_lidx >= 0:
                    c_safe = tl.where(cell_idx >= 0, cell_idx, 0)
                    cbin = tl.load(cell_lut_ptr + c_lidx * n_cells + c_safe, mask=tm & (cell_idx >= 0), other=-1)
                    tm = tm & (cbin >= 0)
                    fbin = fbin + tl.where(tm, cbin, 0) * tl.load(tally_cell_stride_ptr + ti)

                # MaterialFilter
                m_lidx = tl.load(tally_mat_idx_ptr + ti)
                if m_lidx >= 0:
                    m_safe = tl.where(mat_idx >= 0, mat_idx, 0)
                    mbin_f = tl.load(mat_lut_ptr + m_lidx * n_mats + m_safe, mask=tm & (mat_idx >= 0), other=-1)
                    tm = tm & (mbin_f >= 0)
                    fbin = fbin + tl.where(tm, mbin_f, 0) * tl.load(tally_mat_stride_ptr + ti)

                # UniverseFilter
                u_lidx = tl.load(tally_univ_idx_ptr + ti)
                if u_lidx >= 0:
                    u_safe = tl.where(univ_idx >= 0, univ_idx, 0)
                    ubin = tl.load(univ_lut_ptr + u_lidx * n_univs + u_safe, mask=tm & (univ_idx >= 0), other=-1)
                    tm = tm & (ubin >= 0)
                    fbin = fbin + tl.where(tm, ubin, 0) * tl.load(tally_univ_stride_ptr + ti)

                # CE EnergyFilter (matches OpenMC EnergyFilter::get_all_bins lower_bound_index)
                ce_eidx = tl.load(tally_ce_e_idx_ptr + ti)
                if ce_eidx >= 0:
                    est = tl.load(ce_efilt_start_ptr + ce_eidx)
                    ecnt = tl.load(ce_efilt_count_ptr + ce_eidx)
                    e_lo = tl.load(ce_efilt_edges_ptr + est)
                    e_hi = tl.load(ce_efilt_edges_ptr + est + ecnt - 1)
                    in_e = tm & (E >= e_lo) & (E <= e_hi)
                    ebin = _ce_lower_bound_index(
                        ce_efilt_edges_ptr,
                        zero_i + est,
                        zero_i + ecnt,
                        E,
                        in_e,
                    )
                    ebin = tl.minimum(tl.maximum(ebin, 0), ecnt - 2)
                    tm = in_e
                    fbin = fbin + tl.where(tm, ebin, 0) * tl.load(tally_e_stride_ptr + ti)

                if tl.sum(tm.to(tl.int32), axis=0) > 0:
                    wgt_mult = wgt
                    if HAS_EFUNC:
                        ef_idx = tl.load(tally_efunc_idx_ptr + ti)
                        if ef_idx >= 0:
                            ef_v = _ce_eval_efunc(
                                zero_i + ef_idx, E, tm,
                                efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr,
                                efunc_e_ptr, efunc_y_ptr,
                            )
                            wgt_mult = wgt_mult * ef_v
                            tm = tm & (ef_v != 0.0)

                    t_off = tl.load(tally_buf_off_ptr + ti)
                    t_nvals = tl.load(tally_n_vals_ptr + ti)
                    t_stripes = tl.load(tally_stripes_ptr + ti)
                    t_nsc = tl.load(tally_n_scores_ptr + ti)
                    t_scs = tl.load(tally_score_start_ptr + ti)
                    t_mtype = tl.load(tally_mesh_type_ptr + ti)
                    t_midx = tl.load(tally_mesh_idx_ptr + ti)
                    t_mstr = tl.load(tally_mesh_stride_ptr + ti)

                    if t_mtype == MESH_NONE:
                        if target_est == EST_TRACKLENGTH:
                            flux_v = d_step * wgt_mult
                        else:
                            flux_v = tl.where(sig_t > 0.0, wgt_mult / tl.where(sig_t > 0.0, sig_t, 1.0), 0.0)
                        _ce_emit_scores(
                            tm, fbin, flux_v,
                            sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
                            t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
                            tally_score_codes_ptr, tally_batch_buf_ptr,
                            HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
                        )
                    else:
                        if HAS_REG_MESH:
                            if t_mtype == MESH_REGULAR:
                                if target_est == EST_TRACKLENGTH:
                                    _ce_score_reg_mesh(
                                        tm, t_midx, t_mstr, fbin,
                                        x0, y0, z0, ux, uy, uz, inv_ux, inv_uy, inv_uz, d_step, wgt_mult,
                                        sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
                                        t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
                                        mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
                                        mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
                                        mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
                                        mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
                                        mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
                                        tally_score_codes_ptr, tally_batch_buf_ptr,
                                        INF_DIST, HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
                                    )
                                else:
                                    # Collision point lookup in RegularMesh
                                    nx = tl.load(mesh_nx_ptr + t_midx)
                                    ny = tl.load(mesh_ny_ptr + t_midx)
                                    nz = tl.load(mesh_nz_ptr + t_midx)
                                    llx = tl.load(mesh_llx_ptr + t_midx).to(tl.float64)
                                    lly = tl.load(mesh_lly_ptr + t_midx).to(tl.float64)
                                    llz = tl.load(mesh_llz_ptr + t_midx).to(tl.float64)
                                    iwx = tl.load(mesh_iwx_ptr + t_midx).to(tl.float64)
                                    iwy = tl.load(mesh_iwy_ptr + t_midx).to(tl.float64)
                                    iwz = tl.load(mesh_iwz_ptr + t_midx).to(tl.float64)
                                    zunb = tl.load(mesh_zunb_ptr + t_midx) != 0
                                    ix = tl.math.floor((x0 - llx) * iwx).to(tl.int32)
                                    iy = tl.math.floor((y0 - lly) * iwy).to(tl.int32)
                                    iz = zero_i if zunb else tl.math.floor((z0 - llz) * iwz).to(tl.int32)
                                    in_m = tm & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
                                    mbin = (iz * ny + iy) * nx + ix
                                    flux_v = tl.where(sig_t > 0.0, wgt_mult / tl.where(sig_t > 0.0, sig_t, 1.0), 0.0)
                                    _ce_emit_scores(
                                        in_m, fbin + mbin * t_mstr, flux_v,
                                        sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
                                        t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
                                        tally_score_codes_ptr, tally_batch_buf_ptr,
                                        HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
                                    )
                        if HAS_CYL_MESH:
                            if t_mtype == MESH_CYLINDRICAL:
                                if target_est == EST_TRACKLENGTH:
                                    _ce_score_cyl_mesh(
                                        tm, t_midx, t_mstr, fbin,
                                        x0, y0, z0, ux, uy, uz, d_step, wgt_mult,
                                        sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
                                        t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
                                        cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
                                        cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
                                        cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
                                        cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
                                        tally_score_codes_ptr, tally_batch_buf_ptr,
                                        INF_DIST, HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
                                    )
                                else:
                                    # Collision point lookup in CylindricalMesh
                                    nr = tl.load(cyl_nr_ptr + t_midx)
                                    nphi = tl.load(cyl_nphi_ptr + t_midx)
                                    nz = tl.load(cyl_nz_ptr + t_midx)
                                    dx = x0 - tl.load(cyl_ox_ptr + t_midx)
                                    dy = y0 - tl.load(cyl_oy_ptr + t_midx)
                                    dz = z0 - tl.load(cyl_oz_ptr + t_midx)
                                    r_st = tl.load(cyl_r_start_ptr + t_midx)
                                    p_st = tl.load(cyl_phi_start_ptr + t_midx)
                                    z_st = tl.load(cyl_z_start_ptr + t_midx)
                                    rad = tl.math.sqrt(dx * dx + dy * dy)
                                    r_min = tl.load(cyl_r_grid_ptr + r_st)
                                    r_max = tl.load(cyl_r_grid_ptr + r_st + nr)
                                    z_min = tl.load(cyl_z_grid_ptr + z_st)
                                    z_max = tl.load(cyl_z_grid_ptr + z_st + nz)
                                    in_m = tm & (rad >= r_min) & (rad <= r_max) & (dz >= z_min) & (dz <= z_max)
                                    ir = _ce_bsearch_grid(cyl_r_grid_ptr, zero_i + r_st, zero_i + (nr + 1), rad, in_m)
                                    ir = tl.minimum(tl.maximum(ir, 0), nr - 1)
                                    iz = _ce_bsearch_grid(cyl_z_grid_ptr, zero_i + z_st, zero_i + (nz + 1), dz, in_m)
                                    iz = tl.minimum(tl.maximum(iz, 0), nz - 1)
                                    iphi = zero_i
                                    if nphi > 1:
                                        phi = libdevice.atan2(dy, dx)
                                        phi = tl.where(phi < 0.0, phi + TWO_PI_F64, phi)
                                        iphi = _ce_bsearch_grid(cyl_phi_grid_ptr, zero_i + p_st, zero_i + (nphi + 1), phi, in_m)
                                        iphi = tl.minimum(tl.maximum(iphi, 0), nphi - 1)
                                    mbin = (iz * nphi + iphi) * nr + ir
                                    flux_v = tl.where(sig_t > 0.0, wgt_mult / tl.where(sig_t > 0.0, sig_t, 1.0), 0.0)
                                    _ce_emit_scores(
                                        in_m, fbin + mbin * t_mstr, flux_v,
                                        sig_t, sig_abs, sig_fiss, sig_nufiss, sig_hl, sig_kf, is_void,
                                        t_off, t_nvals, t_stripes, t_nsc, t_scs, stripe_seed,
                                        tally_score_codes_ptr, tally_batch_buf_ptr,
                                        HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
                                    )
        ti = ti + 1


@triton.jit
def _ce_score_surface_tallies(
    active, surf_idx, ux, uy, uz, nx, ny, nz, E, wgt,
    cell_idx, mat_idx, univ_idx,
    stripe_seed,
    n_tallies, n_cells, n_mats, n_univs, n_surfs,
    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
    tally_cell_idx_ptr, tally_cell_stride_ptr,
    tally_mat_idx_ptr, tally_mat_stride_ptr,
    tally_univ_idx_ptr, tally_univ_stride_ptr,
    tally_surf_idx_ptr, tally_surf_stride_ptr,
    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr, surf_lut_ptr,
    tally_batch_buf_ptr,
    HAS_EFUNC: tl.constexpr,
):
    """Score surface current and surface flux tallies (matches OpenMC score_surface_tally)."""
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return

    zero_i = tl.zeros(E.shape, dtype=tl.int32)
    n_len = tl.math.sqrt(tl.maximum(nx * nx + ny * ny + nz * nz, 1.0e-30))
    mu = (ux * nx + uy * ny + uz * nz) / n_len
    mu = tl.minimum(tl.maximum(mu, -1.0), 1.0)
    current_sign = tl.where(mu >= 0.0, 1.0, -1.0)
    abs_mu = tl.abs(mu)
    abs_mu = tl.where(abs_mu < 0.001, 0.0005, abs_mu)

    ti = 0
    while ti < n_tallies:
        t_est = tl.load(tally_est_ptr + ti)
        if t_est == EST_SURFACE:
            t_pfbin = tl.load(tally_pfilt_bin_ptr + ti)
            if t_pfbin != -2:
                tm = active
                fbin = zero_i
                if t_pfbin >= 0:
                    fbin = fbin + t_pfbin * tl.load(tally_pfilt_stride_ptr + ti)

                # SurfaceFilter
                s_lidx = tl.load(tally_surf_idx_ptr + ti)
                if s_lidx >= 0:
                    s_safe = tl.where(surf_idx >= 0, surf_idx, 0)
                    sbin = tl.load(surf_lut_ptr + s_lidx * n_surfs + s_safe, mask=tm & (surf_idx >= 0), other=-1)
                    tm = tm & (sbin >= 0)
                    fbin = fbin + tl.where(tm, sbin, 0) * tl.load(tally_surf_stride_ptr + ti)

                # CellFilter
                c_lidx = tl.load(tally_cell_idx_ptr + ti)
                if c_lidx >= 0:
                    c_safe = tl.where(cell_idx >= 0, cell_idx, 0)
                    cbin = tl.load(cell_lut_ptr + c_lidx * n_cells + c_safe, mask=tm & (cell_idx >= 0), other=-1)
                    tm = tm & (cbin >= 0)
                    fbin = fbin + tl.where(tm, cbin, 0) * tl.load(tally_cell_stride_ptr + ti)

                # MaterialFilter
                m_lidx = tl.load(tally_mat_idx_ptr + ti)
                if m_lidx >= 0:
                    m_safe = tl.where(mat_idx >= 0, mat_idx, 0)
                    mbin_f = tl.load(mat_lut_ptr + m_lidx * n_mats + m_safe, mask=tm & (mat_idx >= 0), other=-1)
                    tm = tm & (mbin_f >= 0)
                    fbin = fbin + tl.where(tm, mbin_f, 0) * tl.load(tally_mat_stride_ptr + ti)

                # UniverseFilter
                u_lidx = tl.load(tally_univ_idx_ptr + ti)
                if u_lidx >= 0:
                    u_safe = tl.where(univ_idx >= 0, univ_idx, 0)
                    ubin = tl.load(univ_lut_ptr + u_lidx * n_univs + u_safe, mask=tm & (univ_idx >= 0), other=-1)
                    tm = tm & (ubin >= 0)
                    fbin = fbin + tl.where(tm, ubin, 0) * tl.load(tally_univ_stride_ptr + ti)

                # CE EnergyFilter
                ce_eidx = tl.load(tally_ce_e_idx_ptr + ti)
                if ce_eidx >= 0:
                    est = tl.load(ce_efilt_start_ptr + ce_eidx)
                    ecnt = tl.load(ce_efilt_count_ptr + ce_eidx)
                    e_lo = tl.load(ce_efilt_edges_ptr + est)
                    e_hi = tl.load(ce_efilt_edges_ptr + est + ecnt - 1)
                    in_e = tm & (E >= e_lo) & (E <= e_hi)
                    ebin = _ce_lower_bound_index(
                        ce_efilt_edges_ptr,
                        zero_i + est,
                        zero_i + ecnt,
                        E,
                        in_e,
                    )
                    ebin = tl.minimum(tl.maximum(ebin, 0), ecnt - 2)
                    tm = in_e
                    fbin = fbin + tl.where(tm, ebin, 0) * tl.load(tally_e_stride_ptr + ti)

                if tl.sum(tm.to(tl.int32), axis=0) > 0:
                    wgt_mult = wgt
                    if HAS_EFUNC:
                        ef_idx = tl.load(tally_efunc_idx_ptr + ti)
                        if ef_idx >= 0:
                            ef_v = _ce_eval_efunc(
                                zero_i + ef_idx, E, tm,
                                efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr,
                                efunc_e_ptr, efunc_y_ptr,
                            )
                            wgt_mult = wgt_mult * ef_v
                            tm = tm & (ef_v != 0.0)

                    t_off = tl.load(tally_buf_off_ptr + ti)
                    t_nvals = tl.load(tally_n_vals_ptr + ti)
                    t_stripes = tl.load(tally_stripes_ptr + ti)
                    t_nsc = tl.load(tally_n_scores_ptr + ti)
                    t_scs = tl.load(tally_score_start_ptr + ti)

                    stripe = stripe_seed & (t_stripes - 1)
                    s_base = t_off + stripe * t_nvals + fbin * t_nsc
                    si = 0
                    while si < t_nsc:
                        sc = tl.load(tally_score_codes_ptr + t_scs + si)
                        val = tl.where(
                            sc == SCORE_CURRENT,
                            wgt_mult * current_sign,
                            tl.where(sc == SCORE_FLUX, wgt_mult / abs_mu, 0.0),
                        )
                        tl.atomic_add(tally_batch_buf_ptr + s_base + si, val, mask=tm & (val != 0.0))
                        si = si + 1
        ti = ti + 1


# ==============================================================================
# Collision Physics Sampling Helpers
# ==============================================================================


@triton.jit
def _ce_sample_tab_cdf_1d(x_ptr, p_ptr, c_ptr, start, count, interp, ndisc, xi, active):
    """Sample value x and bin index k from tabulated (x, p, c) with discrete lines + hist/lin-lin."""
    # Search c[start : start + count] for largest k in [0, count-2] with c[k] <= xi
    lo = tl.zeros(xi.shape, dtype=tl.int32)
    hi = tl.maximum(count - 1, 1)
    # Handle discrete lines first: if ndisc > 0 and xi <= c[ndisc-1], pick first k with xi <= c[k]
    has_disc = active & (ndisc > 0)
    c_disc_max = tl.load(c_ptr + start + tl.maximum(ndisc - 1, 0), mask=has_disc, other=-1.0)
    is_disc_hit = has_disc & (xi <= c_disc_max)

    # Binary search for continuous portion (or discrete portion)
    go = active & (hi - lo > 1)
    step = 0
    while (step < 16) & (tl.sum(go.to(tl.int32), axis=0) > 0):
        mid = (lo + hi) >> 1
        cm = tl.load(c_ptr + start + mid, mask=go, other=1.0)
        lo = tl.where(go & (cm <= xi), mid, lo)
        hi = tl.where(go & (cm > xi), mid, hi)
        go = active & (hi - lo > 1)
        step = step + 1

    # For discrete hit, scan upward from 0 to ndisc-1 (ndisc is typically 1..3)
    k_disc = tl.zeros(xi.shape, dtype=tl.int32)
    if tl.sum(is_disc_hit.to(tl.int32), axis=0) > 0:
        dm = is_disc_hit
        ci = tl.load(c_ptr + start + k_disc, mask=dm, other=1.0)
        dm = dm & (xi > ci) & (k_disc + 1 < ndisc)
        while tl.sum(dm.to(tl.int32), axis=0) > 0:
            k_disc = tl.where(dm, k_disc + 1, k_disc)
            ci = tl.load(c_ptr + start + k_disc, mask=dm, other=1.0)
            dm = dm & (xi > ci) & (k_disc + 1 < ndisc)

    k = tl.where(is_disc_hit, k_disc, tl.maximum(lo, ndisc))
    k = tl.minimum(k, tl.maximum(count - 2, 0))

    x0 = tl.load(x_ptr + start + k, mask=active, other=0.0)
    x1 = tl.load(x_ptr + start + tl.minimum(k + 1, count - 1), mask=active, other=0.0)
    p0 = tl.load(p_ptr + start + k, mask=active, other=0.0)
    p1 = tl.load(p_ptr + start + tl.minimum(k + 1, count - 1), mask=active, other=0.0)
    c0 = tl.load(c_ptr + start + k, mask=active, other=0.0)
    dc = tl.maximum(xi - c0, 0.0)

    # Histogram vs linear-linear inversion (exact OpenMC formula)
    dx = x1 - x0
    val_hist = tl.where(p0 > 0.0, x0 + dc / tl.where(p0 > 0.0, p0, 1.0), x0)
    slope = tl.where(dx > 0.0, (p1 - p0) / tl.where(dx > 0.0, dx, 1.0), 0.0)
    disc_q = tl.maximum(p0 * p0 + 2.0 * slope * dc, 0.0)
    val_lin = tl.where(
        tl.abs(slope) > 1.0e-18,
        x0 + (tl.math.sqrt(disc_q) - p0) / tl.where(tl.abs(slope) > 1.0e-18, slope, 1.0),
        val_hist,
    )
    val_cont = tl.where(interp == INTERP_HIST, val_hist, val_lin)
    val_cont = tl.minimum(tl.maximum(val_cont, tl.minimum(x0, x1)), tl.maximum(x0, x1))
    x_out = tl.where(is_disc_hit | (count <= 1), x0, val_cont)
    return x_out, k, is_disc_hit


@triton.jit
def _ce_sample_angle(
    ang_idx, E, rng, active,
    ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
    ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
    ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
):
    """Sample scattering cosine mu from AngleDistribution (isotropic if ang_idx < 0)."""
    rng, xi_iso = _pcg64_next(rng, True)
    mu_out = 2.0 * xi_iso - 1.0
    use_tab = active & (ang_idx >= 0)
    if tl.sum(use_tab.to(tl.int32), axis=0) > 0:
        a_safe = tl.where(use_tab, ang_idx, 0)
        es = tl.load(ang_e_start_ptr + a_safe, mask=use_tab, other=0)
        ec = tl.load(ang_e_count_ptr + a_safe, mask=use_tab, other=1)
        e_lo = tl.load(ang_e_ptr + es, mask=use_tab, other=0.0)
        e_hi = tl.load(ang_e_ptr + es + tl.maximum(ec - 1, 0), mask=use_tab, other=1.0)
        in_r = use_tab & (E > e_lo) & (E < e_hi) & (ec > 1)
        i_e = _ce_bsearch_grid(ang_e_ptr, es, ec, E, in_r)
        i_e = tl.where(E <= e_lo, 0, tl.where(E >= e_hi, tl.maximum(ec - 2, 0), i_e))
        e0 = tl.load(ang_e_ptr + es + i_e, mask=use_tab, other=0.0)
        e1 = tl.load(ang_e_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=use_tab, other=1.0)
        r = tl.where(
            E <= e_lo, 0.0,
            tl.where(E >= e_hi, 1.0, (E - e0) / tl.where(e1 > e0, e1 - e0, 1.0)),
        )
        rng, xi_bin = _pcg64_next(rng, True)
        l_e = tl.where((ec > 1) & (xi_bin < r), tl.minimum(i_e + 1, ec - 1), i_e)
        t_idx = es + l_e
        ts = tl.load(ang_tab_start_ptr + t_idx, mask=use_tab, other=0)
        tc = tl.load(ang_tab_count_ptr + t_idx, mask=use_tab, other=1)
        ti = tl.load(ang_tab_interp_ptr + t_idx, mask=use_tab, other=INTERP_LIN_LIN)
        rng, xi_mu = _pcg64_next(rng, True)
        zero_i = tl.zeros(E.shape, dtype=tl.int32)
        mu_tab, _, _ = _ce_sample_tab_cdf_1d(ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr, ts, tc, ti, zero_i, xi_mu, use_tab)
        mu_out = tl.where(use_tab, tl.minimum(tl.maximum(mu_tab, -1.0), 1.0), mu_out)
    return mu_out, rng


@triton.jit
def _ce_sample_maxwell(theta, rng):
    """Sample Maxwell spectrum with temperature theta (matches OpenMC maxwell_spectrum)."""
    rng, r1 = _pcg64_next(rng, True)
    rng, r2 = _pcg64_next(rng, True)
    rng, r3 = _pcg64_next(rng, True)
    c = libdevice.cos(0.5 * PI_F64 * r3)
    E_out = -theta * (tl.math.log(r1) + tl.math.log(r2) * c * c)
    return E_out, rng


@triton.jit
def _ce_sample_watt(a, b, rng):
    """Sample Watt fission spectrum (matches OpenMC watt_spectrum)."""
    w, rng = _ce_sample_maxwell(a, rng)
    rng, r = _pcg64_next(rng, True)
    E_out = w + 0.25 * a * a * b + (2.0 * r - 1.0) * tl.math.sqrt(tl.maximum(a * a * b * w, 0.0))
    return E_out, rng


@triton.jit
def _ce_sample_ct(
    ct_idx, E, rng, active,
    ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
    ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
    ct_eout_ptr, ct_p_ptr, ct_c_ptr,
):
    """Sample outgoing energy from ContinuousTabular (matches OpenMC ContinuousTabular::sample)."""
    c_safe = tl.where(active, ct_idx, 0)
    es = tl.load(ct_e_start_ptr + c_safe, mask=active, other=0)
    ec = tl.load(ct_e_count_ptr + c_safe, mask=active, other=1)
    hist_e = tl.load(ct_hist_e_ptr + c_safe, mask=active, other=0) != 0
    e_lo = tl.load(ct_e_ptr + es, mask=active, other=0.0)
    e_hi = tl.load(ct_e_ptr + es + tl.maximum(ec - 1, 0), mask=active, other=1.0)
    in_r = active & (E > e_lo) & (E < e_hi) & (ec > 1)
    i_e = _ce_bsearch_grid(ct_e_ptr, es, ec, E, in_r)
    i_e = tl.where(E <= e_lo, 0, tl.where(E >= e_hi, tl.maximum(ec - 2, 0), i_e))
    e0 = tl.load(ct_e_ptr + es + i_e, mask=active, other=0.0)
    e1 = tl.load(ct_e_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=active, other=1.0)
    r = tl.where(
        E <= e_lo, 0.0,
        tl.where(E >= e_hi, 1.0, (E - e0) / tl.where(e1 > e0, e1 - e0, 1.0)),
    )
    rng, xi_bin = _pcg64_next(rng, True)
    use_hi = (ec > 1) & (~hist_e) & (xi_bin < r)
    l_e = tl.where(use_hi, tl.minimum(i_e + 1, ec - 1), i_e)

    ts = tl.load(ct_tab_start_ptr + es + l_e, mask=active, other=0)
    tc = tl.load(ct_tab_count_ptr + es + l_e, mask=active, other=1)
    ti = tl.load(ct_tab_interp_ptr + es + l_e, mask=active, other=INTERP_LIN_LIN)
    nd = tl.load(ct_tab_ndisc_ptr + es + l_e, mask=active, other=0)

    rng, xi_e = _pcg64_next(rng, True)
    E_raw, _, is_disc = _ce_sample_tab_cdf_1d(ct_eout_ptr, ct_p_ptr, ct_c_ptr, ts, tc, ti, nd, xi_e, active)

    # Continuous energy endpoint interpolation between bin i_e and i_e+1 (OpenMC Law 4)
    do_interp = active & (~is_disc) & (~hist_e) & (ec > 1) & (tc > 1)
    if tl.sum(do_interp.to(tl.int32), axis=0) > 0:
        ts0 = tl.load(ct_tab_start_ptr + es + i_e, mask=do_interp, other=0)
        tc0 = tl.load(ct_tab_count_ptr + es + i_e, mask=do_interp, other=2)
        nd0 = tl.load(ct_tab_ndisc_ptr + es + i_e, mask=do_interp, other=0)
        ts1 = tl.load(ct_tab_start_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=0)
        tc1 = tl.load(ct_tab_count_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=2)
        nd1 = tl.load(ct_tab_ndisc_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=0)

        ei_1 = tl.load(ct_eout_ptr + ts0 + tl.minimum(nd0, tc0 - 1), mask=do_interp, other=0.0)
        ei_K = tl.load(ct_eout_ptr + ts0 + tc0 - 1, mask=do_interp, other=1.0)
        ei1_1 = tl.load(ct_eout_ptr + ts1 + tl.minimum(nd1, tc1 - 1), mask=do_interp, other=0.0)
        ei1_K = tl.load(ct_eout_ptr + ts1 + tc1 - 1, mask=do_interp, other=1.0)

        E_1 = ei_1 + r * (ei1_1 - ei_1)
        E_K = ei_K + r * (ei1_K - ei_K)
        el_1 = tl.where(use_hi, ei1_1, ei_1)
        el_K = tl.where(use_hi, ei1_K, ei_K)
        denom = el_K - el_1
        E_interp = tl.where(denom > 0.0, E_1 + (E_raw - el_1) * (E_K - E_1) / tl.where(denom > 0.0, denom, 1.0), E_raw)
        E_raw = tl.where(do_interp, E_interp, E_raw)

    return tl.maximum(E_raw, 1.0e-11), rng


@triton.jit
def _ce_sample_uncorr_energy(
    ed_idx, E, rng, active,
    edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
    func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
    ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
    ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
    ct_eout_ptr, ct_p_ptr, ct_c_ptr,
):
    """Sample outgoing energy from an uncorrelated EnergyDistribution."""
    valid = active & (ed_idx >= 0)
    e_safe = tl.where(valid, ed_idx, 0)
    etype = tl.load(edist_type_ptr + e_safe, mask=valid, other=EDIST_NONE)
    E_out = E

    # LEVEL inelastic: mass_ratio * (E - threshold)
    is_lvl = valid & (etype == EDIST_LEVEL)
    if tl.sum(is_lvl.to(tl.int32), axis=0) > 0:
        thr = tl.load(edist_p0_ptr + e_safe, mask=is_lvl, other=0.0)
        mr = tl.load(edist_p1_ptr + e_safe, mask=is_lvl, other=1.0)
        E_out = tl.where(is_lvl, tl.maximum(mr * (E - thr), 1.0e-11), E_out)

    # CONTINUOUS tabular
    is_ct = valid & (etype == EDIST_CONTINUOUS)
    if tl.sum(is_ct.to(tl.int32), axis=0) > 0:
        ct_i = tl.load(edist_ct_idx_ptr + e_safe, mask=is_ct, other=0)
        E_ct, rng = _ce_sample_ct(
            ct_i, E, rng, is_ct,
            ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
            ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
            ct_eout_ptr, ct_p_ptr, ct_c_ptr,
        )
        E_out = tl.where(is_ct, E_ct, E_out)

    # EVAPORATION
    is_ev = valid & (etype == EDIST_EVAPORATION)
    if tl.sum(is_ev.to(tl.int32), axis=0) > 0:
        u_ev = tl.load(edist_p0_ptr + e_safe, mask=is_ev, other=0.0)
        c_th = tl.load(edist_p1_ptr + e_safe, mask=is_ev, other=1.0)
        f_th = tl.load(edist_f0_ptr + e_safe, mask=is_ev, other=-1)
        th_v = tl.where(
            f_th >= 0,
            _ce_eval_func1d(f_th, E, is_ev & (f_th >= 0), func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr),
            c_th,
        )
        th_v = tl.maximum(th_v, 1.0e-12)
        y_lim = tl.maximum((E - u_ev) / th_v, 1.0e-12)
        v_ev = 1.0 - tl.math.exp(-y_lim)
        x_acc = tl.zeros_like(E)
        pend = is_ev
        it = 0
        while (it < 64) & (tl.sum(pend.to(tl.int32), axis=0) > 0):
            rng, r1 = _pcg64_next(rng, True)
            rng, r2 = _pcg64_next(rng, True)
            x_try = -tl.math.log(tl.maximum((1.0 - v_ev * r1) * (1.0 - v_ev * r2), 1.0e-300))
            ok = pend & (x_try <= y_lim)
            x_acc = tl.where(ok, x_try, x_acc)
            pend = pend & (~ok)
            it = it + 1
        E_out = tl.where(is_ev, tl.maximum(x_acc * th_v, 1.0e-11), E_out)

    # MAXWELL
    is_mx = valid & (etype == EDIST_MAXWELL)
    if tl.sum(is_mx.to(tl.int32), axis=0) > 0:
        u_mx = tl.load(edist_p0_ptr + e_safe, mask=is_mx, other=0.0)
        c_th = tl.load(edist_p1_ptr + e_safe, mask=is_mx, other=1.0)
        f_th = tl.load(edist_f0_ptr + e_safe, mask=is_mx, other=-1)
        th_v = tl.where(
            f_th >= 0,
            _ce_eval_func1d(f_th, E, is_mx & (f_th >= 0), func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr),
            c_th,
        )
        e_lim = tl.maximum(E - u_mx, 1.0e-11)
        e_acc = tl.zeros_like(E)
        pend = is_mx
        it = 0
        while (it < 64) & (tl.sum(pend.to(tl.int32), axis=0) > 0):
            e_try, rng = _ce_sample_maxwell(th_v, rng)
            ok = pend & (e_try <= e_lim)
            e_acc = tl.where(ok, e_try, e_acc)
            pend = pend & (~ok)
            it = it + 1
        E_out = tl.where(is_mx, tl.maximum(e_acc, 1.0e-11), E_out)

    # WATT
    is_wt = valid & (etype == EDIST_WATT)
    if tl.sum(is_wt.to(tl.int32), axis=0) > 0:
        u_wt = tl.load(edist_p0_ptr + e_safe, mask=is_wt, other=0.0)
        f_a = tl.load(edist_f0_ptr + e_safe, mask=is_wt, other=-1)
        f_b = tl.load(edist_f1_ptr + e_safe, mask=is_wt, other=-1)
        a_v = _ce_eval_func1d(f_a, E, is_wt, func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr)
        b_v = _ce_eval_func1d(f_b, E, is_wt, func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr)
        e_lim = tl.maximum(E - u_wt, 1.0e-11)
        e_acc = tl.zeros_like(E)
        pend = is_wt
        it = 0
        while (it < 64) & (tl.sum(pend.to(tl.int32), axis=0) > 0):
            e_try, rng = _ce_sample_watt(a_v, b_v, rng)
            ok = pend & (e_try <= e_lim)
            e_acc = tl.where(ok, e_try, e_acc)
            pend = pend & (~ok)
            it = it + 1
        E_out = tl.where(is_wt, tl.maximum(e_acc, 1.0e-11), E_out)

    return E_out, rng


@triton.jit
def _ce_sample_km(
    km_idx, E, rng, active,
    km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
    km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
    km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
):
    """Sample (E_out, mu) from Kalbach-Mann correlated distribution (matches OpenMC)."""
    k_safe = tl.where(active, km_idx, 0)
    es = tl.load(km_e_start_ptr + k_safe, mask=active, other=0)
    ec = tl.load(km_e_count_ptr + k_safe, mask=active, other=1)
    hist_e = tl.load(km_hist_e_ptr + k_safe, mask=active, other=0) != 0
    e_lo = tl.load(km_e_ptr + es, mask=active, other=0.0)
    e_hi = tl.load(km_e_ptr + es + tl.maximum(ec - 1, 0), mask=active, other=1.0)
    in_r = active & (E > e_lo) & (E < e_hi) & (ec > 1)
    i_e = _ce_bsearch_grid(km_e_ptr, es, ec, E, in_r)
    i_e = tl.where(E <= e_lo, 0, tl.where(E >= e_hi, tl.maximum(ec - 2, 0), i_e))
    e0 = tl.load(km_e_ptr + es + i_e, mask=active, other=0.0)
    e1 = tl.load(km_e_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=active, other=1.0)
    r_in = tl.where(
        E <= e_lo, 0.0,
        tl.where(E >= e_hi, 1.0, (E - e0) / tl.where(e1 > e0, e1 - e0, 1.0)),
    )
    rng, xi_bin = _pcg64_next(rng, True)
    use_hi = (ec > 1) & (~hist_e) & (xi_bin < r_in)
    l_e = tl.where(use_hi, tl.minimum(i_e + 1, ec - 1), i_e)

    ts = tl.load(km_tab_start_ptr + es + l_e, mask=active, other=0)
    tc = tl.load(km_tab_count_ptr + es + l_e, mask=active, other=1)
    ti = tl.load(km_tab_interp_ptr + es + l_e, mask=active, other=INTERP_LIN_LIN)
    nd = tl.load(km_tab_ndisc_ptr + es + l_e, mask=active, other=0)

    rng, xi_e = _pcg64_next(rng, True)
    E_raw, k_bin, is_disc = _ce_sample_tab_cdf_1d(km_eout_ptr, km_p_ptr, km_c_ptr, ts, tc, ti, nd, xi_e, active)

    # Interpolate km_r and km_a within bin k_bin
    k_next = tl.minimum(k_bin + 1, tc - 1)
    eo0 = tl.load(km_eout_ptr + ts + k_bin, mask=active, other=0.0)
    eo1 = tl.load(km_eout_ptr + ts + k_next, mask=active, other=1.0)
    r0 = tl.load(km_r_ptr + ts + k_bin, mask=active, other=0.0)
    r1 = tl.load(km_r_ptr + ts + k_next, mask=active, other=0.0)
    a0 = tl.load(km_a_ptr + ts + k_bin, mask=active, other=0.0)
    a1 = tl.load(km_a_ptr + ts + k_next, mask=active, other=0.0)
    frac_k = tl.where((ti == INTERP_HIST) | is_disc | (eo1 <= eo0), 0.0, (E_raw - eo0) / tl.where(eo1 > eo0, eo1 - eo0, 1.0))
    frac_k = tl.minimum(tl.maximum(frac_k, 0.0), 1.0)
    km_r = r0 + frac_k * (r1 - r0)
    km_a = a0 + frac_k * (a1 - a0)

    # Endpoint interpolation for E_out
    do_interp = active & (~is_disc) & (~hist_e) & (ec > 1) & (tc > 1)
    if tl.sum(do_interp.to(tl.int32), axis=0) > 0:
        ts0 = tl.load(km_tab_start_ptr + es + i_e, mask=do_interp, other=0)
        tc0 = tl.load(km_tab_count_ptr + es + i_e, mask=do_interp, other=2)
        nd0 = tl.load(km_tab_ndisc_ptr + es + i_e, mask=do_interp, other=0)
        ts1 = tl.load(km_tab_start_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=0)
        tc1 = tl.load(km_tab_count_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=2)
        nd1 = tl.load(km_tab_ndisc_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=0)
        ei_1 = tl.load(km_eout_ptr + ts0 + tl.minimum(nd0, tc0 - 1), mask=do_interp, other=0.0)
        ei_K = tl.load(km_eout_ptr + ts0 + tc0 - 1, mask=do_interp, other=1.0)
        ei1_1 = tl.load(km_eout_ptr + ts1 + tl.minimum(nd1, tc1 - 1), mask=do_interp, other=0.0)
        ei1_K = tl.load(km_eout_ptr + ts1 + tc1 - 1, mask=do_interp, other=1.0)
        E_1 = ei_1 + r_in * (ei1_1 - ei_1)
        E_K = ei_K + r_in * (ei1_K - ei_K)
        el_1 = tl.where(use_hi, ei1_1, ei_1)
        el_K = tl.where(use_hi, ei1_K, ei_K)
        denom = el_K - el_1
        E_raw = tl.where(
            do_interp & (denom > 0.0),
            E_1 + (E_raw - el_1) * (E_K - E_1) / tl.where(denom > 0.0, denom, 1.0),
            E_raw,
        )

    # Sample mu from Kalbach-Mann angular distribution (overflow-safe for large a)
    rng, xi1 = _pcg64_next(rng, True)
    rng, xi2 = _pcg64_next(rng, True)
    a_abs = tl.abs(km_a)
    small_a = a_abs < 1.0e-8
    a_safe = tl.where(small_a, 1.0, km_a)
    # Branch 1 (xi1 > km_r): symmetric cosh branch
    # For large |a|, sinh(a) = 0.5*exp(a)*(1-exp(-2a)): log(T + sqrt(T^2+1))/a
    a_clamped = tl.minimum(tl.maximum(a_safe, -50.0), 50.0)
    sh_a = 0.5 * (tl.math.exp(a_clamped) - tl.math.exp(-a_clamped))
    T_v = (2.0 * xi2 - 1.0) * sh_a
    mu_sym = tl.math.log(tl.maximum(T_v + tl.math.sqrt(T_v * T_v + 1.0), 1.0e-300)) / a_clamped
    # Branch 2 (xi1 <= km_r): forward-peaked exp branch:
    # log(xi2 * exp(a) + (1-xi2)*exp(-a)) / a = 1 + log(xi2 + (1-xi2)*exp(-2a)) / a (for a > 0)
    exp_m2a = tl.math.exp(-2.0 * a_abs)
    mu_fwd = tl.where(
        a_safe > 0.0,
        1.0 + tl.math.log(tl.maximum(xi2 + (1.0 - xi2) * exp_m2a, 1.0e-300)) / a_safe,
        -1.0 + tl.math.log(tl.maximum((1.0 - xi2) + xi2 * exp_m2a, 1.0e-300)) / a_safe,
    )
    mu = tl.where(small_a, 2.0 * xi2 - 1.0, tl.where(xi1 > km_r, mu_sym, mu_fwd))
    mu = tl.minimum(tl.maximum(mu, -1.0), 1.0)
    return tl.maximum(E_raw, 1.0e-11), mu, rng


@triton.jit
def _ce_sample_corr(
    corr_idx, E, rng, active,
    corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
    corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
    corr_eout_ptr, corr_p_ptr, corr_c_ptr,
    corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
    corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
):
    """Sample (E_out, mu) from CorrelatedAngleEnergy (matches OpenMC)."""
    c_safe = tl.where(active, corr_idx, 0)
    es = tl.load(corr_e_start_ptr + c_safe, mask=active, other=0)
    ec = tl.load(corr_e_count_ptr + c_safe, mask=active, other=1)
    hist_e = tl.load(corr_hist_e_ptr + c_safe, mask=active, other=0) != 0
    e_lo = tl.load(corr_e_ptr + es, mask=active, other=0.0)
    e_hi = tl.load(corr_e_ptr + es + tl.maximum(ec - 1, 0), mask=active, other=1.0)
    in_r = active & (E > e_lo) & (E < e_hi) & (ec > 1)
    i_e = _ce_bsearch_grid(corr_e_ptr, es, ec, E, in_r)
    i_e = tl.where(E <= e_lo, 0, tl.where(E >= e_hi, tl.maximum(ec - 2, 0), i_e))
    e0 = tl.load(corr_e_ptr + es + i_e, mask=active, other=0.0)
    e1 = tl.load(corr_e_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=active, other=1.0)
    r_in = tl.where(
        E <= e_lo, 0.0,
        tl.where(E >= e_hi, 1.0, (E - e0) / tl.where(e1 > e0, e1 - e0, 1.0)),
    )
    rng, xi_bin = _pcg64_next(rng, True)
    use_hi = (ec > 1) & (~hist_e) & (xi_bin < r_in)
    l_e = tl.where(use_hi, tl.minimum(i_e + 1, ec - 1), i_e)

    ts = tl.load(corr_tab_start_ptr + es + l_e, mask=active, other=0)
    tc = tl.load(corr_tab_count_ptr + es + l_e, mask=active, other=1)
    ti = tl.load(corr_tab_interp_ptr + es + l_e, mask=active, other=INTERP_LIN_LIN)
    nd = tl.load(corr_tab_ndisc_ptr + es + l_e, mask=active, other=0)

    rng, xi_e = _pcg64_next(rng, True)
    E_raw, k_bin, is_disc = _ce_sample_tab_cdf_1d(corr_eout_ptr, corr_p_ptr, corr_c_ptr, ts, tc, ti, nd, xi_e, active)

    # Select angle distribution at k_bin (or k_bin + 1 if closer in lin-lin)
    k_ang = k_bin
    if tl.sum((active & (~is_disc) & (ti != INTERP_HIST)).to(tl.int32), axis=0) > 0:
        eo0 = tl.load(corr_eout_ptr + ts + k_bin, mask=active, other=0.0)
        eo1 = tl.load(corr_eout_ptr + ts + tl.minimum(k_bin + 1, tc - 1), mask=active, other=1.0)
        frac_e = tl.where(eo1 > eo0, (E_raw - eo0) / tl.where(eo1 > eo0, eo1 - eo0, 1.0), 0.0)
        rng, xi_a = _pcg64_next(rng, True)
        k_ang = tl.where((~is_disc) & (ti != INTERP_HIST) & (xi_a < frac_e), tl.minimum(k_bin + 1, tc - 1), k_bin)

    ms = tl.load(corr_mu_start_ptr + ts + k_ang, mask=active, other=0)
    mc = tl.load(corr_mu_count_ptr + ts + k_ang, mask=active, other=1)
    mi = tl.load(corr_mu_interp_ptr + ts + k_ang, mask=active, other=INTERP_LIN_LIN)
    rng, xi_mu = _pcg64_next(rng, True)
    zero_i = tl.zeros(E.shape, dtype=tl.int32)
    mu, _, _ = _ce_sample_tab_cdf_1d(corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr, ms, mc, mi, zero_i, xi_mu, active)

    # Endpoint interpolation for E_out
    do_interp = active & (~is_disc) & (~hist_e) & (ec > 1) & (tc > 1)
    if tl.sum(do_interp.to(tl.int32), axis=0) > 0:
        ts0 = tl.load(corr_tab_start_ptr + es + i_e, mask=do_interp, other=0)
        tc0 = tl.load(corr_tab_count_ptr + es + i_e, mask=do_interp, other=2)
        nd0 = tl.load(corr_tab_ndisc_ptr + es + i_e, mask=do_interp, other=0)
        ts1 = tl.load(corr_tab_start_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=0)
        tc1 = tl.load(corr_tab_count_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=2)
        nd1 = tl.load(corr_tab_ndisc_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=do_interp, other=0)
        ei_1 = tl.load(corr_eout_ptr + ts0 + tl.minimum(nd0, tc0 - 1), mask=do_interp, other=0.0)
        ei_K = tl.load(corr_eout_ptr + ts0 + tc0 - 1, mask=do_interp, other=1.0)
        ei1_1 = tl.load(corr_eout_ptr + ts1 + tl.minimum(nd1, tc1 - 1), mask=do_interp, other=0.0)
        ei1_K = tl.load(corr_eout_ptr + ts1 + tc1 - 1, mask=do_interp, other=1.0)
        E_1 = ei_1 + r_in * (ei1_1 - ei_1)
        E_K = ei_K + r_in * (ei1_K - ei_K)
        el_1 = tl.where(use_hi, ei1_1, ei_1)
        el_K = tl.where(use_hi, ei1_K, ei_K)
        denom = el_K - el_1
        E_raw = tl.where(
            do_interp & (denom > 0.0),
            E_1 + (E_raw - el_1) * (E_K - E_1) / tl.where(denom > 0.0, denom, 1.0),
            E_raw,
        )

    return tl.maximum(E_raw, 1.0e-11), tl.minimum(tl.maximum(mu, -1.0), 1.0), rng


@triton.jit
def _ce_sample_nbody(
    nb_idx, E, rng, active,
    nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
):
    """Sample (E_out, mu) from NBodyPhaseSpace (matches OpenMC secondary_nbody.cpp)."""
    n_safe = tl.where(active, nb_idx, 0)
    nb = tl.load(nbody_n_ptr + n_safe, mask=active, other=3)
    Ap = tl.load(nbody_mr_ptr + n_safe, mask=active, other=3.0)
    A = tl.load(nbody_A_ptr + n_safe, mask=active, other=1.0)
    Q = tl.load(nbody_Q_ptr + n_safe, mask=active, other=0.0)

    E_max = tl.maximum((Ap - 1.0) / Ap * (A / (A + 1.0) * E + Q), 1.0e-11)
    x, rng = _ce_sample_maxwell(tl.full(E.shape, 1.0, tl.float64), rng)
    y3, rng = _ce_sample_maxwell(tl.full(E.shape, 1.0, tl.float64), rng)
    rng, r1 = _pcg64_next(rng, True)
    rng, r2 = _pcg64_next(rng, True)
    rng, r3 = _pcg64_next(rng, True)
    rng, r4 = _pcg64_next(rng, True)
    rng, r5 = _pcg64_next(rng, True)
    rng, r6 = _pcg64_next(rng, True)
    y4 = -tl.math.log(tl.maximum(r1 * r2 * r3, 1.0e-300))
    c6 = libdevice.cos(0.5 * PI_F64 * r6)
    y5 = -tl.math.log(tl.maximum(r1 * r2 * r3 * r4, 1.0e-300)) - tl.math.log(r5) * c6 * c6
    y = tl.where(nb == 3, y3, tl.where(nb == 4, y4, y5))
    E_out = tl.maximum(E_max * (x / tl.maximum(x + y, 1.0e-30)), 1.0e-11)
    rng, xi_mu = _pcg64_next(rng, True)
    return E_out, 2.0 * xi_mu - 1.0, rng


@triton.jit
def _ce_sample_sab_scatter(
    sab_idx, E, rng, active,
    sab_e_start_ptr, sab_e_count_ptr, sab_n_eout_ptr, sab_n_mu_ptr,
    sab_skewed_ptr, sab_eout_off_ptr, sab_mu_off_ptr,
    sab_e_in_ptr, sab_e_out_ptr, sab_mu_out_ptr,
):
    """Sample (E_out, mu_lab) from IncoherentInelasticAEDiscrete S(a,b) table."""
    s_safe = tl.where(active, sab_idx, 0)
    es = tl.load(sab_e_start_ptr + s_safe, mask=active, other=0)
    ec = tl.load(sab_e_count_ptr + s_safe, mask=active, other=2)
    n_eo = tl.load(sab_n_eout_ptr + s_safe, mask=active, other=1)
    n_mu = tl.load(sab_n_mu_ptr + s_safe, mask=active, other=1)
    skewed = tl.load(sab_skewed_ptr + s_safe, mask=active, other=0) != 0
    eo_off = tl.load(sab_eout_off_ptr + s_safe, mask=active, other=0)
    mu_off = tl.load(sab_mu_off_ptr + s_safe, mask=active, other=0)

    e_lo = tl.load(sab_e_in_ptr + es, mask=active, other=0.0)
    e_hi = tl.load(sab_e_in_ptr + es + tl.maximum(ec - 1, 0), mask=active, other=1.0)
    in_r = active & (E > e_lo) & (E < e_hi) & (ec > 1)
    i_e = _ce_bsearch_grid(sab_e_in_ptr, es, ec, E, in_r)
    i_e = tl.where(E <= e_lo, 0, tl.where(E >= e_hi, tl.maximum(ec - 2, 0), i_e))
    e0 = tl.load(sab_e_in_ptr + es + i_e, mask=active, other=0.0)
    e1 = tl.load(sab_e_in_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=active, other=1.0)
    f = tl.where(
        E <= e_lo, 0.0,
        tl.where(E >= e_hi, 1.0, (E - e0) / tl.where(e1 > e0, e1 - e0, 1.0)),
    )
    f = tl.minimum(tl.maximum(f, 0.0), 1.0)

    rng, xi_j = _pcg64_next(rng, True)
    j_unif = tl.minimum(tl.math.floor(xi_j * n_eo.to(tl.float64)).to(tl.int32), n_eo - 1)
    r_sk = xi_j * (n_eo - 3).to(tl.float64)
    j_sk = tl.where(
        r_sk > 1.0,
        tl.minimum(tl.math.floor(r_sk).to(tl.int32) + 1, n_eo - 3),
        tl.where(
            r_sk > 0.6,
            n_eo - 2,
            tl.where(r_sk > 0.5, n_eo - 1, tl.where(r_sk > 0.1, 1, 0)),
        ),
    )
    j = tl.where(skewed, j_sk, j_unif)

    rng, xi_k = _pcg64_next(rng, True)
    k = tl.minimum(tl.math.floor(xi_k * n_mu.to(tl.float64)).to(tl.int32), n_mu - 1)

    i_e1 = tl.minimum(i_e + 1, ec - 1)
    E_ij = tl.load(sab_e_out_ptr + eo_off + i_e * n_eo + j, mask=active, other=E)
    E_i1j = tl.load(sab_e_out_ptr + eo_off + i_e1 * n_eo + j, mask=active, other=E)
    E_out = tl.maximum((1.0 - f) * E_ij + f * E_i1j, 1.0e-11)

    mu_ijk = tl.load(sab_mu_out_ptr + mu_off + (i_e * n_eo + j) * n_mu + k, mask=active, other=0.0)
    mu_i1jk = tl.load(sab_mu_out_ptr + mu_off + (i_e1 * n_eo + j) * n_mu + k, mask=active, other=0.0)
    mu = tl.minimum(tl.maximum((1.0 - f) * mu_ijk + f * mu_i1jk, -1.0), 1.0)
    return E_out, mu, rng


@triton.jit
def _ce_sample_sab_cont_scatter(
    c_idx, E, rng, active,
    sab_c_e_start_ptr, sab_c_e_count_ptr, sab_c_e_in_ptr,
    sab_c_tab_start_ptr, sab_c_tab_count_ptr,
    sab_c_tab_mu_start_ptr, sab_c_tab_nmu_ptr,
    sab_c_eout_ptr, sab_c_p_ptr, sab_c_c_ptr, sab_c_mu_ptr,
):
    """Sample (E_out, mu_lab) from continuous IncoherentInelasticAE S(a,b) table.

    Matches OpenMC src/secondary_thermal.cpp:312-404 exactly.
    """
    c_safe = tl.where(active, c_idx, 0)
    es = tl.load(sab_c_e_start_ptr + c_safe, mask=active, other=0)
    ec = tl.load(sab_c_e_count_ptr + c_safe, mask=active, other=2)

    e_lo = tl.load(sab_c_e_in_ptr + es, mask=active, other=0.0)
    e_hi = tl.load(sab_c_e_in_ptr + es + tl.maximum(ec - 1, 0), mask=active, other=1.0)
    in_r = active & (E > e_lo) & (E < e_hi) & (ec > 1)
    i_e = _ce_bsearch_grid(sab_c_e_in_ptr, es, ec, E, in_r)
    i_e = tl.where(E <= e_lo, 0, tl.where(E >= e_hi, tl.maximum(ec - 2, 0), i_e))
    e0 = tl.load(sab_c_e_in_ptr + es + i_e, mask=active, other=0.0)
    e1 = tl.load(sab_c_e_in_ptr + es + tl.minimum(i_e + 1, ec - 1), mask=active, other=1.0)
    f0 = tl.where(
        E <= e_lo, 0.0,
        tl.where(E >= e_hi, 1.0, (E - e0) / tl.where(e1 > e0, e1 - e0, 1.0)),
    )

    # Pick closer incoming energy grid point (secondary_thermal.cpp:321)
    l = tl.where(f0 > 0.5, tl.minimum(i_e + 1, ec - 1), i_e)
    E_l = tl.load(sab_c_e_in_ptr + es + l, mask=active, other=E)

    ts = tl.load(sab_c_tab_start_ptr + es + l, mask=active, other=0)
    tc = tl.load(sab_c_tab_count_ptr + es + l, mask=active, other=2)
    t_mu = tl.load(sab_c_tab_mu_start_ptr + es + l, mask=active, other=0)
    n_mu = tl.load(sab_c_tab_nmu_ptr + es + l, mask=active, other=1)

    # Binary search first j in [0, tc - 2] with r1 < cdf[ts + j + 1]
    rng, r1 = _pcg64_next(rng, True)
    lo = tl.zeros(E.shape, dtype=tl.int32)
    hi = tl.maximum(tc - 2, 0)
    go = active & (lo < hi)
    step = 0
    while (step < 14) & (tl.sum(go.to(tl.int32), axis=0) > 0):
        mid = (lo + hi) >> 1
        cm1 = tl.load(sab_c_c_ptr + ts + mid + 1, mask=go, other=1.0)
        lo = tl.where(go & (r1 >= cm1), mid + 1, lo)
        hi = tl.where(go & (r1 < cm1), mid, hi)
        go = active & (lo < hi)
        step = step + 1
    j = tl.minimum(lo, tl.maximum(tc - 2, 0))

    E_j = tl.load(sab_c_eout_ptr + ts + j, mask=active, other=0.0)
    E_j1 = tl.load(sab_c_eout_ptr + ts + j + 1, mask=active, other=1.0)
    p_j = tl.load(sab_c_p_ptr + ts + j, mask=active, other=0.0)
    p_j1 = tl.load(sab_c_p_ptr + ts + j + 1, mask=active, other=0.0)
    c_j = tl.load(sab_c_c_ptr + ts + j, mask=active, other=0.0)
    c_j1 = tl.load(sab_c_c_ptr + ts + j + 1, mask=active, other=1.0)

    dE = E_j1 - E_j
    frac = tl.where(dE > 0.0, (p_j1 - p_j) / tl.where(dE > 0.0, dE, 1.0), 0.0)
    E_flat = tl.where(p_j > 0.0, E_j + (r1 - c_j) / tl.where(p_j > 0.0, p_j, 1.0), E_j)
    disc = tl.maximum(0.0, p_j * p_j + 2.0 * frac * (r1 - c_j))
    E_quad = E_j + (tl.math.sqrt(disc) - p_j) / tl.where(frac != 0.0, frac, 1.0)
    E_out = tl.where(frac == 0.0, E_flat, E_quad)

    # Outgoing energy adjustment (secondary_thermal.cpp:358-364)
    E_l_safe = tl.where(E_l > 0.0, E_l, 1.0)
    E_out = tl.where(
        E_out < 0.5 * E_l,
        E_out * (2.0 * E / E_l_safe - 1.0),
        E_out + (E - E_l),
    )
    E_out = tl.maximum(E_out, 1.0e-11)

    dc = c_j1 - c_j
    f = tl.where(dc > 0.0, (r1 - c_j) / tl.where(dc > 0.0, dc, 1.0), 0.0)
    f = tl.minimum(tl.maximum(f, 0.0), 1.0)

    # Sample cosine bin k, linearly interpolate between j and j+1, and smear (lines 375-404)
    rng, xi_k = _pcg64_next(rng, True)
    k = tl.minimum(tl.math.floor(xi_k * n_mu.to(tl.float64)).to(tl.int32), n_mu - 1)
    base_j = t_mu + j * n_mu
    base_j1 = t_mu + (j + 1) * n_mu
    m0 = tl.load(sab_c_mu_ptr + base_j + k, mask=active, other=0.0)
    m1 = tl.load(sab_c_mu_ptr + base_j1 + k, mask=active, other=0.0)
    mu = m0 + f * (m1 - m0)

    km1 = tl.maximum(k - 1, 0)
    ml0 = tl.load(sab_c_mu_ptr + base_j + km1, mask=active & (k > 0), other=-1.0)
    ml1 = tl.load(sab_c_mu_ptr + base_j1 + km1, mask=active & (k > 0), other=-1.0)
    mu_left = tl.where(k == 0, -1.0 - (mu + 1.0), ml0 + f * (ml1 - ml0))

    kp1 = tl.minimum(k + 1, n_mu - 1)
    mr0 = tl.load(sab_c_mu_ptr + base_j + kp1, mask=active & (k < n_mu - 1), other=1.0)
    mr1 = tl.load(sab_c_mu_ptr + base_j1 + kp1, mask=active & (k < n_mu - 1), other=1.0)
    mu_right = tl.where(k == n_mu - 1, 1.0 + (1.0 - mu), mr0 + f * (mr1 - mr0))

    rng, xi_sm = _pcg64_next(rng, True)
    mu = mu + tl.minimum(mu - mu_left, mu_right - mu) * (xi_sm - 0.5)
    mu = tl.minimum(tl.maximum(mu, -1.0), 1.0)
    return E_out, mu, rng


@triton.jit
def _ce_sample_sab_el_scatter(
    sab_idx, E, rng, active,
    sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
    sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
):
    """Sample S(alpha, beta) coherent or incoherent elastic scattering cosine (E_out == E)."""
    s_safe = tl.where(active, sab_idx, 0)
    el_t = tl.load(sab_el_type_ptr + s_safe, mask=active, other=0)
    mu = tl.zeros_like(E)

    is_coh = active & (el_t == SAB_EL_COHERENT)
    if tl.sum(is_coh.to(tl.int32), axis=0) > 0:
        st = tl.load(sab_el_start_ptr + s_safe, mask=is_coh, other=0)
        cnt = tl.load(sab_el_count_ptr + s_safe, mask=is_coh, other=1)
        e0 = tl.load(sab_el_e_ptr + st, mask=is_coh, other=1.0e30)
        e_last = tl.load(sab_el_e_ptr + st + tl.maximum(cnt - 1, 0), mask=is_coh, other=1.0e30)
        in_r = is_coh & (E > e0) & (E <= e_last) & (cnt > 1)
        idx_in = _ce_lower_bound_index(sab_el_e_ptr, st, cnt, E, in_r)
        i_bragg = tl.where(E > e_last, cnt - 1, tl.where(E <= e0, 0, idx_in))
        s_max = tl.load(sab_el_s_ptr + st + tl.where(is_coh, i_bragg, 0), mask=is_coh, other=1.0)
        rng, xi = _pcg64_next(rng, True)
        prob = xi * s_max

        s0 = tl.load(sab_el_s_ptr + st, mask=is_coh, other=1.0)
        lo = tl.zeros(E.shape, dtype=tl.int32)
        hi = tl.where(is_coh, i_bragg, 0)
        need = is_coh & (i_bragg > 0) & (prob > s0)
        go = need & (hi - lo > 1)
        step = 0
        while (step < 16) & (tl.sum(go.to(tl.int32), axis=0) > 0):
            mid = (lo + hi) >> 1
            sm = tl.load(sab_el_s_ptr + st + mid, mask=go, other=0.0)
            lo = tl.where(go & (sm < prob), mid, lo)
            hi = tl.where(go & (sm >= prob), mid, hi)
            go = need & (hi - lo > 1)
            step = step + 1
        k_bragg = tl.where(need, hi, 0)
        ek = tl.load(sab_el_e_ptr + st + tl.where(is_coh, k_bragg, 0), mask=is_coh, other=0.0)
        mu_c = tl.minimum(tl.maximum(1.0 - 2.0 * ek / tl.where(is_coh, E, 1.0), -1.0), 1.0)
        mu = tl.where(is_coh, mu_c, mu)

    is_inc = active & (el_t == SAB_EL_INCOHERENT)
    if tl.sum(is_inc.to(tl.int32), axis=0) > 0:
        dw = tl.load(sab_el_dw_ptr + s_safe, mask=is_inc, other=0.0)
        c = 2.0 * E * dw
        rng, xi = _pcg64_next(rng, True)
        arg = tl.maximum(xi + (1.0 - xi) * tl.math.exp(-2.0 * c), 1.0e-300)
        mu_i = tl.where(
            c < 1.0e-8,
            2.0 * xi - 1.0,
            1.0 + tl.math.log(arg) / tl.where(c >= 1.0e-8, c, 1.0),
        )
        mu_i = tl.minimum(tl.maximum(mu_i, -1.0), 1.0)
        mu = tl.where(is_inc, mu_i, mu)

    return E, mu, rng


@triton.jit
def _ce_elastic_scatter(
    nidx, E, ux, uy, uz, kT, rng, active,
    nuc_awr_ptr, nuc_elastic_ang_ptr,
    ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
    ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
    ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
):
    """Exact elastic scattering with free-gas thermal target velocity for E < 400*kT."""
    n_safe = tl.where(active, nidx, 0)
    A = tl.load(nuc_awr_ptr + n_safe, mask=active, other=1.0)
    ang_idx = tl.load(nuc_elastic_ang_ptr + n_safe, mask=active, other=-1)

    use_fg = active & (kT > 0.0) & ((E < 400.0 * kT) | (A <= 1.0))
    use_rest = active & (~use_fg)

    E_out = E
    ux_o = ux
    uy_o = uy
    uz_o = uz

    # Fast exact target-at-rest branch (E >= 400*kT)
    if tl.sum(use_rest.to(tl.int32), axis=0) > 0:
        mu_cm, rng = _ce_sample_angle(
            ang_idx, E, rng, use_rest,
            ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
            ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
            ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
        )
        alpha = A * A + 2.0 * A * mu_cm + 1.0
        E_r = tl.maximum(E * alpha / ((A + 1.0) * (A + 1.0)), 1.0e-11)
        mu_lab = (1.0 + A * mu_cm) / tl.math.sqrt(tl.maximum(alpha, 1.0e-30))
        rng, xi_phi = _pcg64_next(rng, True)
        rx_n, ry_n, rz_n = _ce_rotate_angle(ux, uy, uz, mu_lab, xi_phi)
        E_out = tl.where(use_rest, E_r, E_out)
        ux_o = tl.where(use_rest, rx_n, ux_o)
        uy_o = tl.where(use_rest, ry_n, uy_o)
        uz_o = tl.where(use_rest, rz_n, uz_o)

    # Free-gas thermal elastic branch (E < 400*kT, matches OpenMC src/physics.cpp)
    if tl.sum(use_fg.to(tl.int32), axis=0) > 0:
        beta_vn = tl.math.sqrt(tl.maximum(A * E / tl.where(use_fg, kT, 1.0), 0.0))
        alpha_fg = 1.0 / (1.0 + 0.5 * SQRT_PI_F64 * beta_vn)
        beta_vt_acc = tl.zeros_like(E)
        mu_t_acc = tl.zeros_like(E)
        pend = use_fg
        it = 0
        while (it < 64) & (tl.sum(pend.to(tl.int32), axis=0) > 0):
            rng, r1 = _pcg64_next(rng, True)
            rng, r2 = _pcg64_next(rng, True)
            rng, r3 = _pcg64_next(rng, True)
            rng, r4 = _pcg64_next(rng, True)
            rng, r5 = _pcg64_next(rng, True)
            rng, r6 = _pcg64_next(rng, True)
            c4 = libdevice.cos(0.5 * PI_F64 * r4)
            y2_a = -tl.math.log(r2) - tl.math.log(r3) * c4 * c4
            y2_b = -tl.math.log(tl.maximum(r2 * r3, 1.0e-300))
            b_vt = tl.math.sqrt(tl.maximum(tl.where(r1 < alpha_fg, y2_b, y2_a), 0.0))
            mu_t = 2.0 * r5 - 1.0
            v_rel_sq = tl.maximum(beta_vn * beta_vn + b_vt * b_vt - 2.0 * beta_vn * b_vt * mu_t, 0.0)
            ok = pend & (r6 * (beta_vn + b_vt) < tl.math.sqrt(v_rel_sq))
            beta_vt_acc = tl.where(ok, b_vt, beta_vt_acc)
            mu_t_acc = tl.where(ok, mu_t, mu_t_acc)
            pend = pend & (~ok)
            it = it + 1

        # Transform to CM frame, scatter, transform back to lab
        rng, xi_phi_t = _pcg64_next(rng, True)
        utx, uty, utz = _ce_rotate_angle(ux, uy, uz, mu_t_acc, xi_phi_t)
        v_n = tl.math.sqrt(tl.maximum(E, 0.0))
        v_t = beta_vt_acc * tl.math.sqrt(tl.maximum(kT / A, 0.0))

        vnx = v_n * ux
        vny = v_n * uy
        vnz = v_n * uz
        vtx = v_t * utx
        vty = v_t * uty
        vtz = v_t * utz

        vrx = vnx - vtx
        vry = vny - vty
        vrz = vnz - vtz
        v_rel = tl.math.sqrt(tl.maximum(vrx * vrx + vry * vry + vrz * vrz, 1.0e-30))
        E_rel = v_rel * v_rel
        inv_vr = 1.0 / v_rel
        urx = vrx * inv_vr
        ury = vry * inv_vr
        urz = vrz * inv_vr

        inv_Ap1 = 1.0 / (A + 1.0)
        vcmx = (vnx + A * vtx) * inv_Ap1
        vcmy = (vny + A * vty) * inv_Ap1
        vcmz = (vnz + A * vtz) * inv_Ap1

        mu_cm, rng = _ce_sample_angle(
            ang_idx, E_rel, rng, use_fg,
            ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
            ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
            ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
        )
        rng, xi_phi_cm = _pcg64_next(rng, True)
        ucmx, ucmy, ucmz = _ce_rotate_angle(urx, ury, urz, mu_cm, xi_phi_cm)

        scale_cm = A * inv_Ap1 * v_rel
        vox = vcmx + scale_cm * ucmx
        voy = vcmy + scale_cm * ucmy
        voz = vcmz + scale_cm * ucmz
        E_fg = tl.maximum(vox * vox + voy * voy + voz * voz, 1.0e-11)
        inv_vo = 1.0 / tl.math.sqrt(E_fg)

        E_out = tl.where(use_fg, E_fg, E_out)
        ux_o = tl.where(use_fg, vox * inv_vo, ux_o)
        uy_o = tl.where(use_fg, voy * inv_vo, uy_o)
        uz_o = tl.where(use_fg, voz * inv_vo, uz_o)

    return E_out, ux_o, uy_o, uz_o, rng


@triton.jit
def _ce_sample_product_dist(
    prod_idx, E, rng, active,
    prod_dist_start_ptr, prod_dist_count_ptr,
    pdist_app_func_ptr, pdist_type_ptr, pdist_idx_ptr, pdist_edist_idx_ptr,
    func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
    ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
    ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
    ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
    edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
    ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
    ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
    ct_eout_ptr, ct_p_ptr, ct_c_ptr,
    km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
    km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
    km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
    corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
    corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
    corr_eout_ptr, corr_p_ptr, corr_c_ptr,
    corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
    corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
    nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
    HAS_KM: tl.constexpr,
    HAS_CORR: tl.constexpr,
    HAS_NBODY: tl.constexpr,
):
    """Sample (E_out, mu) from a ReactionProduct (handling applicability across distributions)."""
    p_safe = tl.where(active, prod_idx, 0)
    d_start = tl.load(prod_dist_start_ptr + p_safe, mask=active, other=0)
    d_count = tl.load(prod_dist_count_ptr + p_safe, mask=active, other=1)

    # Choose distribution index via applicability if d_count > 1
    chosen = d_start
    multi = active & (d_count > 1)
    if tl.sum(multi.to(tl.int32), axis=0) > 0:
        rng, xi_app = _pcg64_next(rng, True)
        acc_p = tl.zeros_like(E)
        di = tl.zeros(E.shape, dtype=tl.int32)
        picked = tl.zeros(E.shape, dtype=tl.int1)
        lm = multi & (di < d_count) & (~picked)
        while tl.sum(lm.to(tl.int32), axis=0) > 0:
            app_f = tl.load(pdist_app_func_ptr + d_start + di, mask=lm, other=-1)
            prob = tl.where(
                app_f >= 0,
                _ce_eval_func1d(app_f, E, lm & (app_f >= 0), func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr),
                1.0,
            )
            acc_p = tl.where(lm, acc_p + prob, acc_p)
            hit = lm & ((xi_app <= acc_p) | (di + 1 == d_count))
            chosen = tl.where(hit, d_start + di, chosen)
            picked = picked | hit
            di = di + 1
            lm = multi & (di < d_count) & (~picked)

    dtype = tl.load(pdist_type_ptr + chosen, mask=active, other=DIST_UNCORR)
    didx = tl.load(pdist_idx_ptr + chosen, mask=active, other=-1)
    edidx = tl.load(pdist_edist_idx_ptr + chosen, mask=active, other=-1)

    E_out = E
    mu_out = tl.zeros_like(E)

    is_unc = active & (dtype == DIST_UNCORR)
    if tl.sum(is_unc.to(tl.int32), axis=0) > 0:
        mu_u, rng = _ce_sample_angle(
            didx, E, rng, is_unc,
            ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
            ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
            ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
        )
        E_u, rng = _ce_sample_uncorr_energy(
            edidx, E, rng, is_unc,
            edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
            func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
            ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
            ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
            ct_eout_ptr, ct_p_ptr, ct_c_ptr,
        )
        E_out = tl.where(is_unc, E_u, E_out)
        mu_out = tl.where(is_unc, mu_u, mu_out)

    if HAS_KM:
        is_km = active & (dtype == DIST_KALBACH_MANN)
        if tl.sum(is_km.to(tl.int32), axis=0) > 0:
            E_k, mu_k, rng = _ce_sample_km(
                didx, E, rng, is_km,
                km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
                km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
                km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
            )
            E_out = tl.where(is_km, E_k, E_out)
            mu_out = tl.where(is_km, mu_k, mu_out)

    if HAS_CORR:
        is_co = active & (dtype == DIST_CORRELATED)
        if tl.sum(is_co.to(tl.int32), axis=0) > 0:
            E_c, mu_c, rng = _ce_sample_corr(
                didx, E, rng, is_co,
                corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
                corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
                corr_eout_ptr, corr_p_ptr, corr_c_ptr,
                corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
                corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
            )
            E_out = tl.where(is_co, E_c, E_out)
            mu_out = tl.where(is_co, mu_c, mu_out)

    if HAS_NBODY:
        is_nb = active & (dtype == DIST_NBODY)
        if tl.sum(is_nb.to(tl.int32), axis=0) > 0:
            E_n, mu_n, rng = _ce_sample_nbody(
                didx, E, rng, is_nb,
                nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
            )
            E_out = tl.where(is_nb, E_n, E_out)
            mu_out = tl.where(is_nb, mu_n, mu_out)

    return E_out, mu_out, rng


# ==============================================================================
# Kernel 1: CE Source Initialization
# ==============================================================================


@triton.jit(
    do_not_specialize=(
        "n_particles", "pid_offset", "base_seed", "gen_id",
        "src_e_n", "root_universe_idx",
    )
)
def ce_init_source_kernel(
    n_particles, pid_offset, base_seed, gen_id,
    box_llx, box_lly, box_llz, box_urx, box_ury, box_urz,
    only_fissionable: tl.constexpr,
    has_domain_mask: tl.constexpr,
    domain_mask_ptr,
    src_e_type: tl.constexpr,
    src_e_p0, src_e_p1,
    src_e_n, src_e_vals_ptr, src_e_cdf_ptr,
    src_angle_mono: tl.constexpr,
    src_ux, src_uy, src_uz,
    # Geometry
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
    mat_is_fiss_ptr,
    # Outputs
    out_rx_ptr, out_ry_ptr, out_rz_ptr,
    out_ux_ptr, out_uy_ptr, out_uz_ptr,
    out_E_ptr, out_wgt_ptr, out_rng_ptr,
    # Constexprs
    BLOCK_SIZE: tl.constexpr,
    MAX_LEVELS: tl.constexpr,
    INF_DIST: tl.constexpr,
    SENSE_TOL: tl.constexpr,
    COINC_TOL: tl.constexpr,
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
    """Sample initial CE neutron source bank (Box/Point, energy dist, angle dist)."""
    pid = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = pid < n_particles
    rng = _splitmix64_seed(pid, pid_offset, base_seed, gen_id)

    zero_f = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    rx = zero_f + box_llx
    ry = zero_f + box_lly
    rz = zero_f + box_llz
    dx = box_urx - box_llx
    dy = box_ury - box_lly
    dz = box_urz - box_llz

    need_check = only_fissionable or has_domain_mask
    if need_check:
        pend = active
        one_u = tl.full([BLOCK_SIZE], 1.0, tl.float64)
        zero_u = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
        inf_u = tl.full([BLOCK_SIZE], INF_DIST, tl.float64)
        neg1 = tl.full([BLOCK_SIZE], -1, tl.int32)
        it = 0
        while (it < 512) & (tl.sum(pend.to(tl.int32), axis=0) > 0):
            rng, x1 = _pcg64_next(rng, True)
            rng, x2 = _pcg64_next(rng, True)
            rng, x3 = _pcg64_next(rng, True)
            cx = box_llx + x1 * dx
            cy = box_lly + x2 * dy
            cz = box_llz + x3 * dz
            found, mat_i, cell_i, _, _, _, _, _, _, _, _, _ = _locate_and_distance(
                cx, cy, cz, one_u, zero_u, zero_u, one_u, inf_u, inf_u,
                pend, neg1, root_universe_idx,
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
            ok = pend & found
            if only_fissionable:
                m_safe = tl.where(ok & (mat_i >= 0), mat_i, 0)
                is_f = tl.load(mat_is_fiss_ptr + m_safe, mask=ok & (mat_i >= 0), other=0) != 0
                ok = ok & (mat_i >= 0) & is_f
            if has_domain_mask:
                c_safe = tl.where(ok & (cell_i >= 0), cell_i, 0)
                in_d = tl.load(domain_mask_ptr + c_safe, mask=ok & (cell_i >= 0), other=0) != 0
                ok = ok & (cell_i >= 0) & in_d
            rx = tl.where(ok, cx, rx)
            ry = tl.where(ok, cy, ry)
            rz = tl.where(ok, cz, rz)
            pend = pend & (~ok)
            it = it + 1
    else:
        rng, x1 = _pcg64_next(rng, True)
        rng, x2 = _pcg64_next(rng, True)
        rng, x3 = _pcg64_next(rng, True)
        rx = box_llx + x1 * dx
        ry = box_lly + x2 * dy
        rz = box_llz + x3 * dz

    # Direction
    if src_angle_mono:
        ux = zero_f + src_ux
        uy = zero_f + src_uy
        uz = zero_f + src_uz
    else:
        rng, xm = _pcg64_next(rng, True)
        rng, xp = _pcg64_next(rng, True)
        ux, uy, uz = _sample_isotropic_dir(xm, xp, True)

    # Energy
    E = tl.full([BLOCK_SIZE], 1.0e6, tl.float64)
    if src_e_type == SRC_E_DISCRETE:
        if src_e_n == 1:
            E = zero_f + tl.load(src_e_vals_ptr)
        else:
            rng, xe = _pcg64_next(rng, True)
            ei = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
            cm = active
            cval = tl.load(src_e_cdf_ptr + ei, mask=cm, other=1.0)
            cm = cm & (xe > cval) & (ei + 1 < src_e_n)
            while tl.sum(cm.to(tl.int32), axis=0) > 0:
                ei = tl.where(cm, ei + 1, ei)
                cval = tl.load(src_e_cdf_ptr + ei, mask=cm, other=1.0)
                cm = cm & (xe > cval) & (ei + 1 < src_e_n)
            E = tl.load(src_e_vals_ptr + ei, mask=active, other=1.0e6)
    elif src_e_type == SRC_E_WATT:
        E, rng = _ce_sample_watt(zero_f + src_e_p0, zero_f + src_e_p1, rng)
    elif src_e_type == SRC_E_MAXWELL:
        E, rng = _ce_sample_maxwell(zero_f + src_e_p0, rng)
    elif src_e_type == SRC_E_UNIFORM:
        rng, xe = _pcg64_next(rng, True)
        E = src_e_p0 + xe * (src_e_p1 - src_e_p0)

    tl.store(out_rx_ptr + pid, rx, mask=active)
    tl.store(out_ry_ptr + pid, ry, mask=active)
    tl.store(out_rz_ptr + pid, rz, mask=active)
    tl.store(out_ux_ptr + pid, ux, mask=active)
    tl.store(out_uy_ptr + pid, uy, mask=active)
    tl.store(out_uz_ptr + pid, uz, mask=active)
    tl.store(out_E_ptr + pid, tl.maximum(E, 1.0e-11), mask=active)
    tl.store(out_wgt_ptr + pid, tl.full([BLOCK_SIZE], 1.0, tl.float64), mask=active)
    tl.store(out_rng_ptr + pid, rng, mask=active)


# ==============================================================================
# Kernel 2: CE Geometry Streaming & Tracklength Advance Kernel
# ==============================================================================


@triton.jit(
    do_not_specialize=(
        "n_active", "root_universe_idx", "n_cells", "n_mats", "n_univs", "n_surfs",
        "max_particle_events", "n_tallies",
        "score_tallies_i", "ww_active", "ww_n_mesh", "ww_n_ebins",
        "ww_reg_nx", "ww_reg_ny", "ww_reg_nz",
        "ww_cyl_nr", "ww_cyl_nphi", "ww_cyl_nz",
        "ww_max_split", "sec_cap",
    )
)
def ce_advance_kernel(
    n_active,
    # Particle SoA (in-place)
    p_rx_ptr, p_ry_ptr, p_rz_ptr,
    p_ux_ptr, p_uy_ptr, p_uz_ptr,
    p_E_ptr, p_wgt_ptr, p_rng_ptr, p_urr_seed_ptr,
    p_last_surf_ptr, p_events_ptr,
    p_state_ptr, p_cell_ptr, p_mat_ptr, p_univ_ptr,
    p_sig_t_ptr, p_sig_abs_ptr, p_sig_fiss_ptr, p_sig_nuf_ptr, p_sig_hl_ptr, p_sig_kf_ptr,
    # Geometry
    root_universe_idx, n_cells, n_mats, n_univs, n_surfs,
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
    # CE Material/Nuclide XS (for macro sig_t + tracklength scoring)
    keff_hl, score_tallies_i,
    mat_has_macro_ptr, mat_e_start_ptr, mat_e_count_ptr,
    mat_log_e_min_ptr, mat_inv_dlog_e_ptr, mat_hash_table_ptr,
    mat_urr_emin_ptr, mat_urr_emax_ptr,
    mat_urr_start_ptr, mat_urr_count_ptr, mat_urr_nuc_idx_ptr, mat_urr_dens_ptr,
    mat_e_grid_ptr, mat_xs_tot_ptr, mat_xs_abs_ptr, mat_xs_fiss_ptr, mat_xs_nufiss_ptr,
    mat_xs_kf_ptr, mat_xs_hl_901_ptr, mat_xs_hl_kfiss_ptr,
    mat_nuc_start_ptr, mat_nuc_count_ptr,
    mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
    nuc_e_start_ptr, nuc_e_count_ptr,
    nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
    e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
    nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr,
    sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
    sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
    sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
    nuc_urr_idx_ptr,
    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
    urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
    # Global tallies & counters
    gt_batch_ptr,  # [4]: k_col, k_abs, k_tra, leakage
    lost_count_ptr,
    max_particle_events,
    # Tallies
    n_tallies,
    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
    tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
    tally_cell_idx_ptr, tally_cell_stride_ptr,
    tally_mat_idx_ptr, tally_mat_stride_ptr,
    tally_univ_idx_ptr, tally_univ_stride_ptr,
    tally_surf_idx_ptr, tally_surf_stride_ptr,
    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr, surf_lut_ptr,
    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
    cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
    cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
    cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
    cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
    tally_batch_buf_ptr,
    # Weight windows & secondary bank
    ww_active,
    ww_n_mesh, ww_n_ebins,
    ww_reg_nx, ww_reg_ny, ww_reg_nz,
    ww_reg_llx, ww_reg_lly, ww_reg_llz,
    ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
    ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
    ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
    ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
    ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
    ww_survival_ratio, ww_max_split, ww_weight_cutoff,
    sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
    sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
    sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
    sec_count_ptr, sec_cap,
    # Constexpr specialization flags
    BLOCK_SIZE: tl.constexpr,
    MAX_SURF_STEPS: tl.constexpr,
    MAX_LEVELS: tl.constexpr,
    INF_DIST: tl.constexpr,
    SENSE_TOL: tl.constexpr,
    COINC_TOL: tl.constexpr,
    REL_TOL: tl.constexpr,
    IS_EIGENVALUE: tl.constexpr,
    HAS_TALLIES: tl.constexpr,
    HAS_SURFACE_TALLIES: tl.constexpr,
    HAS_REG_MESH: tl.constexpr,
    HAS_CYL_MESH: tl.constexpr,
    HAS_EFUNC: tl.constexpr,
    HAS_MAT_MACRO: tl.constexpr,
    HAS_SAB: tl.constexpr,
    HAS_SAB_EL: tl.constexpr,
    HAS_URR: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
    HAS_WW: tl.constexpr,
    WW_MESH_TYPE: tl.constexpr,
    WW_REG_ZUNB: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
    HAS_WHITE_BC: tl.constexpr,
    HAS_LATTICE: tl.constexpr,
    HAS_TRANSLATION: tl.constexpr,
    HAS_NEIGHBOR_LIST: tl.constexpr,
):
    """Stream particles across cells/surfaces until collision, leakage, death, or step cap."""
    pid = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_b = pid < n_active

    rx = tl.load(p_rx_ptr + pid, mask=in_b, other=0.0)
    ry = tl.load(p_ry_ptr + pid, mask=in_b, other=0.0)
    rz = tl.load(p_rz_ptr + pid, mask=in_b, other=0.0)
    ux = tl.load(p_ux_ptr + pid, mask=in_b, other=1.0)
    uy = tl.load(p_uy_ptr + pid, mask=in_b, other=0.0)
    uz = tl.load(p_uz_ptr + pid, mask=in_b, other=0.0)
    E = tl.load(p_E_ptr + pid, mask=in_b, other=1.0e6)
    wgt = tl.load(p_wgt_ptr + pid, mask=in_b, other=1.0)
    rng = tl.load(p_rng_ptr + pid, mask=in_b, other=tl.full([], 1, tl.uint64))
    urr_seed = (
        tl.load(p_urr_seed_ptr + pid, mask=in_b, other=tl.full([], 1, tl.uint64))
        if HAS_URR
        else tl.zeros([BLOCK_SIZE], dtype=tl.uint64)
    )
    last_surf = tl.load(p_last_surf_ptr + pid, mask=in_b, other=-1)
    events = tl.load(p_events_ptr + pid, mask=in_b, other=0)

    state = tl.where(in_b, STATE_ACTIVE, STATE_DEAD)
    out_cell = tl.full([BLOCK_SIZE], -1, tl.int32)
    out_mat = tl.full([BLOCK_SIZE], -1, tl.int32)
    out_univ = tl.zeros([BLOCK_SIZE], dtype=tl.int32) + root_universe_idx
    out_st = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    out_sa = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    out_sf = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    out_snf = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    out_shl = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    out_skf = tl.zeros([BLOCK_SIZE], dtype=tl.float64)

    local_ktra = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    local_leak = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    local_lost = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

    inv_ux = _safe_inv(ux, INF_DIST)
    inv_uy = _safe_inv(uy, INF_DIST)
    inv_uz = _safe_inv(uz, INF_DIST)

    # Track cached material XS across consecutive steps in the same material
    cached_mat = tl.full([BLOCK_SIZE], -2, tl.int32)
    sig_t = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_abs = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_fiss = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_nuf = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_hl = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_kf = tl.zeros([BLOCK_SIZE], dtype=tl.float64)

    active = state == STATE_ACTIVE
    step = 0
    while (step < MAX_SURF_STEPS) & (tl.sum(active.to(tl.int32), axis=0) > 0):
        found, mat_idx, cell_idx, univ_idx, d_surf, hit_is_lat, hit_surf, hit_bc, hit_alb, hit_nx, hit_ny, hit_nz = _locate_and_distance(
            rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
            active, last_surf, root_universe_idx,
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

        # Lost particle handling
        is_lost = active & (~found)
        local_lost = local_lost + is_lost.to(tl.int32)
        state = tl.where(is_lost, STATE_DEAD, state)
        active = active & found

        # Evaluate macro XS only when material changed
        need_xs = active & (mat_idx != cached_mat)
        if tl.sum(need_xs.to(tl.int32), axis=0) > 0:
            is_mat = need_xs & (mat_idx >= 0)
            st_n, sa_n, sf_n, snf_n, shl_n, skf_n = _ce_eval_mat_xs_fast(
                mat_idx, E, urr_seed, is_mat, keff_hl,
                mat_has_macro_ptr, mat_e_start_ptr, mat_e_count_ptr,
                mat_log_e_min_ptr, mat_inv_dlog_e_ptr, mat_hash_table_ptr,
                mat_urr_emin_ptr, mat_urr_emax_ptr,
                mat_urr_start_ptr, mat_urr_count_ptr, mat_urr_nuc_idx_ptr, mat_urr_dens_ptr,
                mat_e_grid_ptr, mat_xs_tot_ptr, mat_xs_abs_ptr, mat_xs_fiss_ptr, mat_xs_nufiss_ptr,
                mat_xs_kf_ptr, mat_xs_hl_901_ptr, mat_xs_hl_kfiss_ptr,
                mat_nuc_start_ptr, mat_nuc_count_ptr,
                mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
                nuc_e_start_ptr, nuc_e_count_ptr,
                nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
                e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
                nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr,
                sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
                sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
                sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
                nuc_urr_idx_ptr,
                urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
                urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
                urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
                urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
                HAS_MAT_MACRO, HAS_SAB, HAS_SAB_EL, HAS_URR, HAS_KAPPA_FISSION, HAS_HEATING_LOCAL,
            )
            sig_t = tl.where(need_xs, tl.where(is_mat, st_n, 0.0), sig_t)
            sig_abs = tl.where(need_xs, tl.where(is_mat, sa_n, 0.0), sig_abs)
            sig_fiss = tl.where(need_xs, tl.where(is_mat, sf_n, 0.0), sig_fiss)
            sig_nuf = tl.where(need_xs, tl.where(is_mat, snf_n, 0.0), sig_nuf)
            if HAS_HEATING_LOCAL:
                sig_hl = tl.where(need_xs, tl.where(is_mat, shl_n, 0.0), sig_hl)
            if HAS_KAPPA_FISSION:
                sig_kf = tl.where(need_xs, tl.where(is_mat, skf_n, 0.0), sig_kf)
            cached_mat = tl.where(need_xs, mat_idx, cached_mat)

        # Sample distance to collision
        rng, xi_d = _pcg64_next(rng, True)
        has_xs = active & (sig_t > 0.0)
        d_col = tl.where(has_xs, -tl.math.log(xi_d) / tl.where(has_xs, sig_t, 1.0), INF_DIST)
        is_col = active & (d_col < d_surf)
        d_step = tl.where(is_col, d_col, d_surf)

        # Score global tracklength k_eff (eigenvalue mode)
        if IS_EIGENVALUE:
            local_ktra = tl.where(has_xs, local_ktra + wgt * d_step * sig_nuf, local_ktra)

        # Score user & internal tracklength tallies
        if HAS_TALLIES:
            if score_tallies_i != 0:
                _ce_score_tallies(
                    active, EST_TRACKLENGTH,
                    rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
                    d_step, E, wgt, cell_idx, mat_idx, univ_idx,
                    sig_t, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf,
                    pid, n_tallies, n_cells, n_mats, n_univs,
                    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
                    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
                    tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
                    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
                    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
                    tally_cell_idx_ptr, tally_cell_stride_ptr,
                    tally_mat_idx_ptr, tally_mat_stride_ptr,
                    tally_univ_idx_ptr, tally_univ_stride_ptr,
                    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
                    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
                    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
                    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
                    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
                    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
                    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
                    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
                    cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
                    cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
                    cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
                    cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
                    tally_batch_buf_ptr,
                    INF_DIST, HAS_REG_MESH, HAS_CYL_MESH, HAS_EFUNC,
                    HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
                )

        # Advance position
        rx = tl.where(active, rx + d_step * ux, rx)
        ry = tl.where(active, ry + d_step * uy, ry)
        rz = tl.where(active, rz + d_step * uz, rz)
        events = tl.where(active, events + 1, events)

        # Colliding particles exit advance loop with STATE_COLLIDE
        out_cell = tl.where(is_col, cell_idx, out_cell)
        out_mat = tl.where(is_col, mat_idx, out_mat)
        out_univ = tl.where(is_col, univ_idx, out_univ)
        out_st = tl.where(is_col, sig_t, out_st)
        out_sa = tl.where(is_col, sig_abs, out_sa)
        out_sf = tl.where(is_col, sig_fiss, out_sf)
        out_snf = tl.where(is_col, sig_nuf, out_snf)
        if HAS_HEATING_LOCAL:
            out_shl = tl.where(is_col, sig_hl, out_shl)
        if HAS_KAPPA_FISSION:
            out_skf = tl.where(is_col, sig_kf, out_skf)
        last_surf = tl.where(is_col, -1, last_surf)
        state = tl.where(is_col, STATE_COLLIDE, state)

        # Surface crossing particles
        is_cross = active & (~is_col)
        is_vac = is_cross & (~hit_is_lat) & (hit_bc == BC_VACUUM)
        is_refl = is_cross & (~hit_is_lat) & (hit_bc == BC_REFLECTIVE)
        is_white = (is_cross & (~hit_is_lat) & (hit_bc == BC_WHITE)) if HAS_WHITE_BC else tl.zeros([BLOCK_SIZE], dtype=tl.int1)
        is_trans = is_cross & (~is_vac) & (~is_refl) & (~is_white)

        wgt_pre_bc = wgt
        if HAS_SURFACE_TALLIES:
            if score_tallies_i != 0:
                is_surf_cross = is_cross & (~hit_is_lat) & (hit_surf >= 0)
                _ce_score_surface_tallies(
                    is_surf_cross, hit_surf, ux, uy, uz, hit_nx, hit_ny, hit_nz, E, wgt_pre_bc,
                    cell_idx, mat_idx, univ_idx,
                    pid, n_tallies, n_cells, n_mats, n_univs, n_surfs,
                    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
                    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
                    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
                    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
                    tally_cell_idx_ptr, tally_cell_stride_ptr,
                    tally_mat_idx_ptr, tally_mat_stride_ptr,
                    tally_univ_idx_ptr, tally_univ_stride_ptr,
                    tally_surf_idx_ptr, tally_surf_stride_ptr,
                    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
                    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
                    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr, surf_lut_ptr,
                    tally_batch_buf_ptr,
                    HAS_EFUNC,
                )

        # Vacuum leakage
        local_leak = tl.where(is_vac, local_leak + wgt, local_leak)
        state = tl.where(is_vac, STATE_DEAD, state)

        # Reflective boundary
        if tl.sum(is_refl.to(tl.int32), axis=0) > 0:
            dot_un = ux * hit_nx + uy * hit_ny + uz * hit_nz
            ux_r = ux - 2.0 * dot_un * hit_nx
            uy_r = uy - 2.0 * dot_un * hit_ny
            uz_r = uz - 2.0 * dot_un * hit_nz
            inv_nr = 1.0 / tl.math.sqrt(tl.maximum(ux_r * ux_r + uy_r * uy_r + uz_r * uz_r, 1.0e-30))
            ux = tl.where(is_refl, ux_r * inv_nr, ux)
            uy = tl.where(is_refl, uy_r * inv_nr, uy)
            uz = tl.where(is_refl, uz_r * inv_nr, uz)
            wgt = tl.where(is_refl, wgt * hit_alb, wgt)
            inv_ux = tl.where(is_refl, _safe_inv(ux, INF_DIST), inv_ux)
            inv_uy = tl.where(is_refl, _safe_inv(uy, INF_DIST), inv_uy)
            inv_uz = tl.where(is_refl, _safe_inv(uz, INF_DIST), inv_uz)

        # White boundary
        if HAS_WHITE_BC:
            if tl.sum(is_white.to(tl.int32), axis=0) > 0:
                dot_w = ux * hit_nx + uy * hit_ny + uz * hit_nz
                sgn = tl.where(dot_w > 0.0, -1.0, 1.0)
                in_nx = hit_nx * sgn
                in_ny = hit_ny * sgn
                in_nz = hit_nz * sgn
                rng, xi_w1 = _pcg64_next(rng, True)
                rng, xi_w2 = _pcg64_next(rng, True)
                mu_w = tl.math.sqrt(xi_w1)
                wx_n, wy_n, wz_n = _ce_rotate_angle(in_nx, in_ny, in_nz, mu_w, xi_w2)
                ux = tl.where(is_white, wx_n, ux)
                uy = tl.where(is_white, wy_n, uy)
                uz = tl.where(is_white, wz_n, uz)
                wgt = tl.where(is_white, wgt * hit_alb, wgt)
                inv_ux = tl.where(is_white, _safe_inv(ux, INF_DIST), inv_ux)
                inv_uy = tl.where(is_white, _safe_inv(uy, INF_DIST), inv_uy)
                inv_uz = tl.where(is_white, _safe_inv(uz, INF_DIST), inv_uz)

        # Score outgoing leg of reflective/white surface crossing (matches particle.cpp:854-869 + 460-464)
        if HAS_SURFACE_TALLIES:
            if score_tallies_i != 0:
                is_rw_cross = (is_refl | is_white) & (hit_surf >= 0)
                _ce_score_surface_tallies(
                    is_rw_cross, hit_surf, ux, uy, uz, hit_nx, hit_ny, hit_nz, E, wgt_pre_bc,
                    cell_idx, mat_idx, univ_idx,
                    pid, n_tallies, n_cells, n_mats, n_univs, n_surfs,
                    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
                    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
                    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
                    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
                    tally_cell_idx_ptr, tally_cell_stride_ptr,
                    tally_mat_idx_ptr, tally_mat_stride_ptr,
                    tally_univ_idx_ptr, tally_univ_stride_ptr,
                    tally_surf_idx_ptr, tally_surf_stride_ptr,
                    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
                    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
                    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr, surf_lut_ptr,
                    tally_batch_buf_ptr,
                    HAS_EFUNC,
                )

        last_surf = tl.where(is_cross, tl.where(hit_is_lat, -1, hit_surf), last_surf)

        # Surface crossing weight-window checkpoint (matches OpenMC event_cross_surface)
        if HAS_WW:
            if ww_active != 0:
                ww_chk = is_trans | is_refl | is_white
                if tl.sum(ww_chk.to(tl.int32), axis=0) > 0:
                    wgt, rng, ww_alive = _ce_apply_ww(
                        rx, ry, rz, ux, uy, uz, E, wgt, rng, cell_idx, last_surf, ww_chk,
                        WW_MESH_TYPE, ww_n_mesh, ww_n_ebins,
                        ww_reg_nx, ww_reg_ny, ww_reg_nz,
                        ww_reg_llx, ww_reg_lly, ww_reg_llz,
                        ww_reg_iwx, ww_reg_iwy, ww_reg_iwz, WW_REG_ZUNB,
                        ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
                        ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
                        ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
                        ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
                        ww_survival_ratio, ww_max_split, ww_weight_cutoff,
                        sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
                        sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
                        sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
                        sec_count_ptr, sec_cap,
                    )
                    state = tl.where(ww_chk & (~ww_alive), STATE_DEAD, state)

        # Event limit guard
        over_ev = (state == STATE_ACTIVE) & (events >= max_particle_events)
        state = tl.where(over_ev, STATE_DEAD, state)

        active = state == STATE_ACTIVE
        step = step + 1

    # Store updated particle state
    tl.store(p_rx_ptr + pid, rx, mask=in_b)
    tl.store(p_ry_ptr + pid, ry, mask=in_b)
    tl.store(p_rz_ptr + pid, rz, mask=in_b)
    tl.store(p_ux_ptr + pid, ux, mask=in_b)
    tl.store(p_uy_ptr + pid, uy, mask=in_b)
    tl.store(p_uz_ptr + pid, uz, mask=in_b)
    tl.store(p_wgt_ptr + pid, wgt, mask=in_b)
    tl.store(p_rng_ptr + pid, rng, mask=in_b)
    tl.store(p_last_surf_ptr + pid, last_surf, mask=in_b)
    tl.store(p_events_ptr + pid, events, mask=in_b)
    tl.store(p_state_ptr + pid, state, mask=in_b)
    tl.store(p_cell_ptr + pid, out_cell, mask=in_b)
    tl.store(p_mat_ptr + pid, out_mat, mask=in_b)
    tl.store(p_univ_ptr + pid, out_univ, mask=in_b)
    tl.store(p_sig_t_ptr + pid, out_st, mask=in_b)
    tl.store(p_sig_abs_ptr + pid, out_sa, mask=in_b)
    tl.store(p_sig_fiss_ptr + pid, out_sf, mask=in_b)
    tl.store(p_sig_nuf_ptr + pid, out_snf, mask=in_b)
    if HAS_HEATING_LOCAL:
        tl.store(p_sig_hl_ptr + pid, out_shl, mask=in_b)
    if HAS_KAPPA_FISSION:
        tl.store(p_sig_kf_ptr + pid, out_skf, mask=in_b)

    # Block-level reduction for global tallies & lost count
    if IS_EIGENVALUE:
        b_ktra = tl.sum(local_ktra, axis=0)
        if b_ktra != 0.0:
            tl.atomic_add(gt_batch_ptr + 2, b_ktra)
    b_leak = tl.sum(local_leak, axis=0)
    if b_leak != 0.0:
        tl.atomic_add(gt_batch_ptr + 3, b_leak)
    b_lost = tl.sum(local_lost, axis=0)
    if b_lost > 0:
        tl.atomic_add(lost_count_ptr, b_lost)


# ==============================================================================
# Shared CE Collision Physics Step (used by both event & persistent kernels)
# ==============================================================================


@triton.jit
def _ce_collision_step(
    active, stripe_seed,
    rx, ry, rz, ux, uy, uz, E, wgt, rng, urr_seed,
    cell_idx, mat_idx, univ_idx,
    sig_t, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf,
    # CE Nuclear Data
    mat_nuc_start_ptr, mat_nuc_count_ptr, mat_kT_ptr,
    mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
    nuc_awr_ptr, nuc_kT_ptr, nuc_fissionable_ptr,
    nuc_e_start_ptr, nuc_e_count_ptr,
    nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
    nuc_elastic_ang_ptr, nuc_rx_start_ptr, nuc_rx_count_ptr,
    nuc_fiss_rx_start_ptr, nuc_fiss_rx_count_ptr,
    e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
    rx_cm_ptr, rx_thresh_idx_ptr, rx_xs_start_ptr, rx_xs_count_ptr,
    rx_prod_start_ptr, rx_prod_count_ptr, rx_xs_data_ptr,
    prod_yield_func_ptr, prod_yield_const_ptr, prod_dist_start_ptr, prod_dist_count_ptr,
    pdist_app_func_ptr, pdist_type_ptr, pdist_idx_ptr, pdist_edist_idx_ptr,
    func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
    ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
    ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
    ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
    edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
    ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
    ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
    ct_eout_ptr, ct_p_ptr, ct_c_ptr,
    km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
    km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
    km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
    corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
    corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
    corr_eout_ptr, corr_p_ptr, corr_c_ptr,
    corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
    corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
    nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
    sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_n_eout_ptr, sab_n_mu_ptr,
    sab_skewed_ptr, sab_eout_off_ptr, sab_mu_off_ptr, sab_cont_idx_ptr,
    sab_e_in_ptr, sab_xs_ptr, sab_e_out_ptr, sab_mu_out_ptr,
    sab_c_e_start_ptr, sab_c_e_count_ptr, sab_c_e_in_ptr,
    sab_c_tab_start_ptr, sab_c_tab_count_ptr,
    sab_c_tab_mu_start_ptr, sab_c_tab_nmu_ptr,
    sab_c_eout_ptr, sab_c_p_ptr, sab_c_c_ptr, sab_c_mu_ptr,
    sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
    sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
    nuc_urr_idx_ptr,
    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
    urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
    # Eigenvalue / Fission bank
    k_eff, score_tallies_i,
    fb_rx_ptr, fb_ry_ptr, fb_rz_ptr,
    fb_ux_ptr, fb_uy_ptr, fb_uz_ptr,
    fb_E_ptr, fb_wgt_ptr, fb_count_ptr, fb_cap,
    # Collision tallies
    n_cells, n_mats, n_univs, n_tallies,
    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
    tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
    tally_cell_idx_ptr, tally_cell_stride_ptr,
    tally_mat_idx_ptr, tally_mat_stride_ptr,
    tally_univ_idx_ptr, tally_univ_stride_ptr,
    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
    cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
    cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
    cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
    cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
    tally_batch_buf_ptr,
    # Weight windows & Secondary bank
    ww_active,
    ww_n_mesh, ww_n_ebins,
    ww_reg_nx, ww_reg_ny, ww_reg_nz,
    ww_reg_llx, ww_reg_lly, ww_reg_llz,
    ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
    ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
    ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
    ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
    ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
    ww_survival_ratio, ww_max_split, ww_weight_cutoff,
    sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
    sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
    sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
    sec_count_ptr, sec_cap,
    wgt_cutoff, wgt_survive,
    # Constexpr specialization
    BLOCK_SIZE: tl.constexpr,
    INF_DIST: tl.constexpr,
    IS_EIGENVALUE: tl.constexpr,
    CREATE_FISSION_FIXED: tl.constexpr,
    SURVIVAL_BIASING: tl.constexpr,
    HAS_COLLISION_TALLIES: tl.constexpr,
    HAS_REG_MESH: tl.constexpr,
    HAS_CYL_MESH: tl.constexpr,
    HAS_EFUNC: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
    HAS_SAB: tl.constexpr,
    HAS_SAB_CONT: tl.constexpr,
    HAS_SAB_EL: tl.constexpr,
    HAS_URR: tl.constexpr,
    HAS_FISSION: tl.constexpr,
    HAS_KM: tl.constexpr,
    HAS_CORR: tl.constexpr,
    HAS_NBODY: tl.constexpr,
    HAS_WW: tl.constexpr,
    WW_MESH_TYPE: tl.constexpr,
    WW_REG_ZUNB: tl.constexpr,
):
    """Execute CE collision physics on active lanes using precomputed macro XS."""
    local_kcol = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    local_kabs = tl.zeros([BLOCK_SIZE], dtype=tl.float64)

    if IS_EIGENVALUE:
        local_kcol = tl.where(active & (sig_t > 0.0), wgt * sig_nuf / tl.where(sig_t > 0.0, sig_t, 1.0), 0.0)

    if HAS_COLLISION_TALLIES:
        if score_tallies_i != 0:
            inv_ux = _safe_inv(ux, INF_DIST)
            inv_uy = _safe_inv(uy, INF_DIST)
            inv_uz = _safe_inv(uz, INF_DIST)
            _ce_score_tallies(
                active, EST_COLLISION,
                rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
                tl.zeros_like(E), E, wgt, cell_idx, mat_idx, univ_idx,
                sig_t, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf,
                stripe_seed, n_tallies, n_cells, n_mats, n_univs,
                tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
                tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
                tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
                tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
                tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
                tally_cell_idx_ptr, tally_cell_stride_ptr,
                tally_mat_idx_ptr, tally_mat_stride_ptr,
                tally_univ_idx_ptr, tally_univ_stride_ptr,
                ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
                efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
                cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
                mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
                mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
                mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
                mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
                mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
                cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
                cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
                cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
                cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
                tally_batch_buf_ptr,
                INF_DIST, HAS_REG_MESH, HAS_CYL_MESH, HAS_EFUNC,
                HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
            )

    # Sample nuclide j in material
    m_safe = tl.where(active & (mat_idx >= 0), mat_idx, 0)
    n_start = tl.load(mat_nuc_start_ptr + m_safe, mask=active, other=0)
    n_count = tl.load(mat_nuc_count_ptr + m_safe, mask=active, other=1)
    kT_mat = tl.load(mat_kT_ptr + m_safe, mask=active, other=0.025301)

    rng, xi_nuc = _pcg64_next(rng, True)
    cutoff_n = xi_nuc * sig_t
    acc_n = tl.zeros_like(E)
    picked_n = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    sel_nidx = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    sel_xt = tl.zeros_like(E)
    sel_xel = tl.zeros_like(E)
    sel_xab = tl.zeros_like(E)
    sel_xfi = tl.zeros_like(E)
    sel_xnf = tl.zeros_like(E)
    sel_iloc = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    sel_f = tl.zeros_like(E)
    sel_sab = tl.full([BLOCK_SIZE], -1, tl.int32)
    sel_sfrac = tl.zeros_like(E)
    sel_xsab = tl.zeros_like(E)
    sel_xsab_el = tl.zeros_like(E)

    j = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    lm = active & (~picked_n) & (j < n_count)
    while tl.sum(lm.to(tl.int32), axis=0) > 0:
        slot = n_start + j
        nidx = tl.load(mat_nuc_idx_ptr + slot, mask=lm, other=0)
        dens = tl.load(mat_nuc_dens_ptr + slot, mask=lm, other=0.0)
        xt, xel, xab, xfi, xnf, _, _, iloc, fi = _ce_eval_nuc_xs(
            nidx, E, urr_seed, lm,
            nuc_e_start_ptr, nuc_e_count_ptr,
            nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
            e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
            xs_tot_ptr, xs_tot_ptr, xs_tot_ptr, 1.0,
            nuc_urr_idx_ptr,
            urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
            urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
            urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
            urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
            HAS_URR, False, False,
        )
        sidx = tl.full([BLOCK_SIZE], -1, tl.int32)
        sfrac = tl.zeros_like(E)
        xsab = tl.zeros_like(E)
        xsab_el = tl.zeros_like(E)
        if HAS_SAB:
            sidx_c = tl.load(mat_nuc_sab_idx_ptr + slot, mask=lm, other=-1)
            use_s = lm & (sidx_c >= 0)
            if tl.sum(use_s.to(tl.int32), axis=0) > 0:
                s_emax = tl.load(sab_e_max_ptr + tl.where(use_s, sidx_c, 0), mask=use_s, other=0.0)
                do_s = use_s & (E < s_emax)
                if tl.sum(do_s.to(tl.int32), axis=0) > 0:
                    sf_c = tl.load(mat_nuc_sab_frac_ptr + slot, mask=do_s, other=0.0)
                    xs_s = _ce_eval_sab_xs(sidx_c, E, do_s, sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr)
                    xs_s_el = tl.zeros_like(E)
                    if HAS_SAB_EL:
                        xs_s_el = _ce_eval_sab_el_xs(
                            sidx_c, E, do_s,
                            sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
                            sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
                        )
                        xs_s = xs_s + xs_s_el
                    xt = tl.where(do_s, xt - sf_c * xel + sf_c * xs_s, xt)
                    xel = tl.where(do_s, (1.0 - sf_c) * xel + sf_c * xs_s, xel)
                    sidx = tl.where(do_s, sidx_c, sidx)
                    sfrac = tl.where(do_s, sf_c, sfrac)
                    xsab = tl.where(do_s, xs_s, xsab)
                    xsab_el = tl.where(do_s, xs_s_el, xsab_el)

        acc_n = tl.where(lm, acc_n + dens * xt, acc_n)
        hit = lm & ((acc_n >= cutoff_n) | (j + 1 == n_count))
        sel_nidx = tl.where(hit, nidx, sel_nidx)
        sel_xt = tl.where(hit, xt, sel_xt)
        sel_xel = tl.where(hit, xel, sel_xel)
        sel_xab = tl.where(hit, xab, sel_xab)
        sel_xfi = tl.where(hit, xfi, sel_xfi)
        sel_xnf = tl.where(hit, xnf, sel_xnf)
        sel_iloc = tl.where(hit, iloc, sel_iloc)
        sel_f = tl.where(hit, fi, sel_f)
        sel_sab = tl.where(hit, sidx, sel_sab)
        sel_sfrac = tl.where(hit, sfrac, sel_sfrac)
        sel_xsab = tl.where(hit, xsab, sel_xsab)
        sel_xsab_el = tl.where(hit, xsab_el, sel_xsab_el)
        picked_n = picked_n | hit
        j = j + 1
        lm = active & (~picked_n) & (j < n_count)

    # 2) Create fission sites (eigenvalue or fixed-source with fission)
    if HAS_FISSION and (IS_EIGENVALUE or CREATE_FISSION_FIXED):
        do_fiss = active & (sel_xfi > 0.0) & (sel_xt > 0.0)
        if tl.sum(do_fiss.to(tl.int32), axis=0) > 0:
            inv_k = (1.0 / k_eff) if IS_EIGENVALUE else 1.0
            nu_t = tl.where(do_fiss, wgt * inv_k * sel_xnf / tl.where(do_fiss, sel_xt, 1.0), 0.0)
            rng, xi_nf = _pcg64_next(rng, True)
            n_sites = tl.math.floor(nu_t + xi_nf).to(tl.int32)
            make_f = do_fiss & (n_sites > 0)
            if tl.sum(make_f.to(tl.int32), axis=0) > 0:
                # Sample fission reaction for sel_nidx
                fr_st = tl.load(nuc_fiss_rx_start_ptr + sel_nidx, mask=make_f, other=0)
                fr_cnt = tl.load(nuc_fiss_rx_count_ptr + sel_nidx, mask=make_f, other=1)
                sel_frx = fr_st
                if tl.sum((make_f & (fr_cnt > 1)).to(tl.int32), axis=0) > 0:
                    rng, xi_fr = _pcg64_next(rng, True)
                    cut_fr = xi_fr * sel_xfi
                    acc_fr = tl.zeros_like(E)
                    pk_fr = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
                    fi_i = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
                    flm = make_f & (fr_cnt > 1) & (~pk_fr) & (fi_i < fr_cnt)
                    while tl.sum(flm.to(tl.int32), axis=0) > 0:
                        r_id = fr_st + fi_i
                        thr = tl.load(rx_thresh_idx_ptr + r_id, mask=flm, other=0)
                        r_xs_st = tl.load(rx_xs_start_ptr + r_id, mask=flm, other=0)
                        r_xs_cnt = tl.load(rx_xs_count_ptr + r_id, mask=flm, other=1)
                        m0 = flm & (sel_iloc >= thr) & (sel_iloc - thr < r_xs_cnt)
                        m1 = flm & (sel_iloc + 1 >= thr) & (sel_iloc + 1 - thr < r_xs_cnt)
                        l0 = tl.minimum(tl.maximum(sel_iloc - thr, 0), r_xs_cnt - 1)
                        l1 = tl.minimum(tl.maximum(sel_iloc + 1 - thr, 0), r_xs_cnt - 1)
                        v0 = tl.load(rx_xs_data_ptr + r_xs_st + l0, mask=m0, other=0.0)
                        v1 = tl.load(rx_xs_data_ptr + r_xs_st + l1, mask=m1, other=0.0)
                        rxs = tl.where(flm, (1.0 - sel_f) * v0 + sel_f * v1, 0.0)
                        acc_fr = tl.where(flm, acc_fr + rxs, acc_fr)
                        hit_f = flm & ((acc_fr >= cut_fr) | (fi_i + 1 == fr_cnt))
                        sel_frx = tl.where(hit_f, r_id, sel_frx)
                        pk_fr = pk_fr | hit_f
                        fi_i = fi_i + 1
                        flm = make_f & (fr_cnt > 1) & (~pk_fr) & (fi_i < fr_cnt)

                # Compute total yield across fission reaction's prompt + delayed neutron products
                fp_st = tl.load(rx_prod_start_ptr + sel_frx, mask=make_f, other=0)
                fp_cnt = tl.load(rx_prod_count_ptr + sel_frx, mask=make_f, other=1)
                tot_y = tl.zeros_like(E)
                pi = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
                ylm = make_f & (pi < fp_cnt)
                while tl.sum(ylm.to(tl.int32), axis=0) > 0:
                    p_id = fp_st + pi
                    yf = tl.load(prod_yield_func_ptr + p_id, mask=ylm, other=-1)
                    yc = tl.load(prod_yield_const_ptr + p_id, mask=ylm, other=0.0)
                    yv = tl.where(
                        yf >= 0,
                        _ce_eval_func1d(yf, E, ylm & (yf >= 0), func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr),
                        yc,
                    )
                    tot_y = tl.where(ylm, tot_y + tl.maximum(yv, 0.0), tot_y)
                    pi = pi + 1
                    ylm = make_f & (pi < fp_cnt)

                # Reserve bank slots (block-aggregated single atomic_add)
                n_res = tl.where(make_f, n_sites, 0)
                blk_res = tl.sum(n_res, axis=0)
                if blk_res > 0:
                    if IS_EIGENVALUE:
                        blk_fb = tl.atomic_add(fb_count_ptr, blk_res)
                    else:
                        blk_fb = tl.atomic_add(sec_count_ptr, blk_res)
                    fb_base = blk_fb + tl.cumsum(n_res, axis=0) - n_res

                    si_k = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
                    sm = make_f & (si_k < n_sites)
                    while tl.sum(sm.to(tl.int32), axis=0) > 0:
                        # Sample which prompt/delayed product produces this neutron
                        rng, xi_p = _pcg64_next(rng, True)
                        cut_p = xi_p * tot_y
                        acc_p = tl.zeros_like(E)
                        sel_fp = fp_st
                        pk_p = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
                        pi2 = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
                        plm = sm & (~pk_p) & (pi2 < fp_cnt)
                        while tl.sum(plm.to(tl.int32), axis=0) > 0:
                            p_id = fp_st + pi2
                            yf = tl.load(prod_yield_func_ptr + p_id, mask=plm, other=-1)
                            yc = tl.load(prod_yield_const_ptr + p_id, mask=plm, other=0.0)
                            yv = tl.where(
                                yf >= 0,
                                _ce_eval_func1d(yf, E, plm & (yf >= 0), func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr),
                                yc,
                            )
                            acc_p = tl.where(plm, acc_p + tl.maximum(yv, 0.0), acc_p)
                            hp = plm & ((acc_p >= cut_p) | (pi2 + 1 == fp_cnt))
                            sel_fp = tl.where(hp, p_id, sel_fp)
                            pk_p = pk_p | hp
                            pi2 = pi2 + 1
                            plm = sm & (~pk_p) & (pi2 < fp_cnt)

                        E_f, _, rng = _ce_sample_product_dist(
                            sel_fp, E, rng, sm,
                            prod_dist_start_ptr, prod_dist_count_ptr,
                            pdist_app_func_ptr, pdist_type_ptr, pdist_idx_ptr, pdist_edist_idx_ptr,
                            func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
                            ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
                            ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
                            ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
                            edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
                            ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
                            ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
                            ct_eout_ptr, ct_p_ptr, ct_c_ptr,
                            km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
                            km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
                            km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
                            corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
                            corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
                            corr_eout_ptr, corr_p_ptr, corr_c_ptr,
                            corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
                            corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
                            nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
                            HAS_KM, HAS_CORR, HAS_NBODY,
                        )
                        rng, xm_f = _pcg64_next(rng, True)
                        rng, xp_f = _pcg64_next(rng, True)
                        ufx, ufy, ufz = _sample_isotropic_dir(xm_f, xp_f, True)
                        slot_f = fb_base + si_k
                        if IS_EIGENVALUE:
                            ok_f = sm & (slot_f < fb_cap)
                            tl.store(fb_rx_ptr + slot_f, rx, mask=ok_f)
                            tl.store(fb_ry_ptr + slot_f, ry, mask=ok_f)
                            tl.store(fb_rz_ptr + slot_f, rz, mask=ok_f)
                            tl.store(fb_ux_ptr + slot_f, ufx, mask=ok_f)
                            tl.store(fb_uy_ptr + slot_f, ufy, mask=ok_f)
                            tl.store(fb_uz_ptr + slot_f, ufz, mask=ok_f)
                            tl.store(fb_E_ptr + slot_f, E_f, mask=ok_f)
                            tl.store(fb_wgt_ptr + slot_f, tl.full([BLOCK_SIZE], 1.0, tl.float64), mask=ok_f)
                        else:
                            ok_f = sm & (slot_f < sec_cap)
                            ch_rng = rng ^ ((si_k.to(tl.uint64) + tl.full([], 17, tl.uint64)) * tl.full([], 0xBF58476D1CE4E5B9, tl.uint64))
                            tl.store(sec_rx_ptr + slot_f, rx, mask=ok_f)
                            tl.store(sec_ry_ptr + slot_f, ry, mask=ok_f)
                            tl.store(sec_rz_ptr + slot_f, rz, mask=ok_f)
                            tl.store(sec_ux_ptr + slot_f, ufx, mask=ok_f)
                            tl.store(sec_uy_ptr + slot_f, ufy, mask=ok_f)
                            tl.store(sec_uz_ptr + slot_f, ufz, mask=ok_f)
                            tl.store(sec_E_ptr + slot_f, E_f, mask=ok_f)
                            tl.store(sec_wgt_ptr + slot_f, tl.full([BLOCK_SIZE], 1.0, tl.float64), mask=ok_f)
                            tl.store(sec_rng_ptr + slot_f, ch_rng, mask=ok_f)
                            tl.store(sec_last_surf_ptr + slot_f, tl.full([BLOCK_SIZE], -1, tl.int32), mask=ok_f)
                        si_k = si_k + 1
                        sm = make_f & (si_k < n_sites)

    # 3) Absorption (survival biasing vs analog capture)
    alive = active & (sel_xt > 0.0)
    if SURVIVAL_BIASING:
        has_ab = alive & (sel_xab > 0.0)
        wgt_abs = tl.where(has_ab, wgt * sel_xab / tl.where(has_ab, sel_xt, 1.0), 0.0)
        if IS_EIGENVALUE:
            local_kabs = tl.where(has_ab, wgt_abs * sel_xnf / tl.where(has_ab, sel_xab, 1.0), 0.0)
        wgt = tl.where(has_ab, wgt - wgt_abs, wgt)
        alive = alive & (wgt > 0.0) & (sel_xt > sel_xab)
        rr_allowed = (ww_active == 0) if HAS_WW else True
        if rr_allowed:
            do_rr = alive & (wgt < wgt_cutoff)
            if tl.sum(do_rr.to(tl.int32), axis=0) > 0:
                rng, xi_rr = _pcg64_next(rng, True)
                surv = xi_rr < (wgt / wgt_survive)
                wgt = tl.where(do_rr & surv, wgt_survive, wgt)
                alive = tl.where(do_rr & (~surv), False, alive)
    else:
        rng, xi_ab = _pcg64_next(rng, True)
        is_abs = alive & (xi_ab * sel_xt < sel_xab)
        if IS_EIGENVALUE:
            local_kabs = tl.where(is_abs & (sel_xab > 0.0), wgt * sel_xnf / tl.where(is_abs & (sel_xab > 0.0), sel_xab, 1.0), 0.0)
        alive = alive & (~is_abs)

    # 4) Scattering (elastic / S(a,b) / inelastic with multi-neutron secondaries)
    xs_scat = tl.maximum(sel_xt - sel_xab, 0.0)
    alive = alive & (xs_scat > 0.0)
    E_new = E
    ux_new = ux
    uy_new = uy
    uz_new = uz

    if tl.sum(alive.to(tl.int32), axis=0) > 0:
        rng, xi_sc = _pcg64_next(rng, True)
        is_el_tot = alive & (xi_sc * xs_scat < sel_xel)
        is_inel = alive & (~is_el_tot)

        # Split elastic into S(a,b) vs free-gas elastic
        is_sab = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
        if HAS_SAB:
            has_s = is_el_tot & (sel_sab >= 0) & (sel_xsab > 0.0)
            if tl.sum(has_s.to(tl.int32), axis=0) > 0:
                rng, xi_sb = _pcg64_next(rng, True)
                is_sab = has_s & (xi_sb * sel_xel < sel_sfrac * sel_xsab)
        is_el = is_el_tot & (~is_sab)

        # 4a) S(alpha, beta) thermal scattering (elastic + discrete/continuous inelastic)
        if HAS_SAB:
            if tl.sum(is_sab.to(tl.int32), axis=0) > 0:
                E_s = E
                mu_s = tl.zeros_like(E)
                if HAS_SAB_EL:
                    rng, xi_sel = _pcg64_next(rng, True)
                    is_sab_el = is_sab & (sel_xsab_el > 0.0) & (xi_sel * sel_xsab < sel_xsab_el)
                    is_sab_inel = is_sab & (~is_sab_el)
                    if tl.sum(is_sab_el.to(tl.int32), axis=0) > 0:
                        E_se, mu_se, rng = _ce_sample_sab_el_scatter(
                            sel_sab, E, rng, is_sab_el,
                            sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
                            sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
                        )
                        E_s = tl.where(is_sab_el, E_se, E_s)
                        mu_s = tl.where(is_sab_el, mu_se, mu_s)
                else:
                    is_sab_inel = is_sab

                if tl.sum(is_sab_inel.to(tl.int32), axis=0) > 0:
                    if HAS_SAB_CONT:
                        s_safe_c = tl.where(is_sab_inel, sel_sab, 0)
                        c_idx = tl.load(sab_cont_idx_ptr + s_safe_c, mask=is_sab_inel, other=-1)
                        is_sab_c = is_sab_inel & (c_idx >= 0)
                        is_sab_d = is_sab_inel & (c_idx < 0)
                        if tl.sum(is_sab_c.to(tl.int32), axis=0) > 0:
                            E_sc, mu_sc, rng = _ce_sample_sab_cont_scatter(
                                c_idx, E, rng, is_sab_c,
                                sab_c_e_start_ptr, sab_c_e_count_ptr, sab_c_e_in_ptr,
                                sab_c_tab_start_ptr, sab_c_tab_count_ptr,
                                sab_c_tab_mu_start_ptr, sab_c_tab_nmu_ptr,
                                sab_c_eout_ptr, sab_c_p_ptr, sab_c_c_ptr, sab_c_mu_ptr,
                            )
                            E_s = tl.where(is_sab_c, E_sc, E_s)
                            mu_s = tl.where(is_sab_c, mu_sc, mu_s)
                        if tl.sum(is_sab_d.to(tl.int32), axis=0) > 0:
                            E_sd, mu_sd, rng = _ce_sample_sab_scatter(
                                sel_sab, E, rng, is_sab_d,
                                sab_e_start_ptr, sab_e_count_ptr, sab_n_eout_ptr, sab_n_mu_ptr,
                                sab_skewed_ptr, sab_eout_off_ptr, sab_mu_off_ptr,
                                sab_e_in_ptr, sab_e_out_ptr, sab_mu_out_ptr,
                            )
                            E_s = tl.where(is_sab_d, E_sd, E_s)
                            mu_s = tl.where(is_sab_d, mu_sd, mu_s)
                    else:
                        E_si, mu_si, rng = _ce_sample_sab_scatter(
                            sel_sab, E, rng, is_sab_inel,
                            sab_e_start_ptr, sab_e_count_ptr, sab_n_eout_ptr, sab_n_mu_ptr,
                            sab_skewed_ptr, sab_eout_off_ptr, sab_mu_off_ptr,
                            sab_e_in_ptr, sab_e_out_ptr, sab_mu_out_ptr,
                        )
                        E_s = tl.where(is_sab_inel, E_si, E_s)
                        mu_s = tl.where(is_sab_inel, mu_si, mu_s)
                rng, xi_ps = _pcg64_next(rng, True)
                usx, usy, usz = _ce_rotate_angle(ux, uy, uz, mu_s, xi_ps)
                E_new = tl.where(is_sab, E_s, E_new)
                ux_new = tl.where(is_sab, usx, ux_new)
                uy_new = tl.where(is_sab, usy, uy_new)
                uz_new = tl.where(is_sab, usz, uz_new)

        # 4b) Free-gas / target-at-rest elastic scattering
        if tl.sum(is_el.to(tl.int32), axis=0) > 0:
            kT_nuc = tl.load(nuc_kT_ptr + sel_nidx, mask=is_el, other=0.025301)
            kT_eff = tl.where(kT_mat > 0.0, kT_mat, kT_nuc)
            E_e, uex, uey, uez, rng = _ce_elastic_scatter(
                sel_nidx, E, ux, uy, uz, kT_eff, rng, is_el,
                nuc_awr_ptr, nuc_elastic_ang_ptr,
                ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
                ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
                ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
            )
            E_new = tl.where(is_el, E_e, E_new)
            ux_new = tl.where(is_el, uex, ux_new)
            uy_new = tl.where(is_el, uey, uy_new)
            uz_new = tl.where(is_el, uez, uz_new)

        # 4c) Inelastic scattering reactions (level, continuous, evaporation, KM, correlated, nbody, n2n)
        if tl.sum(is_inel.to(tl.int32), axis=0) > 0:
            rx_st = tl.load(nuc_rx_start_ptr + sel_nidx, mask=is_inel, other=0)
            rx_cnt = tl.load(nuc_rx_count_ptr + sel_nidx, mask=is_inel, other=0)
            has_inel_rx = is_inel & (rx_cnt > 0)
            alive = tl.where(is_inel & (~has_inel_rx), False, alive)

            cut_in = xi_sc * xs_scat - sel_xel
            acc_in = tl.zeros_like(E)
            sel_rx = rx_st
            pk_in = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
            ri = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
            rlm = has_inel_rx & (~pk_in) & (ri < rx_cnt)
            while tl.sum(rlm.to(tl.int32), axis=0) > 0:
                r_id = rx_st + ri
                thr = tl.load(rx_thresh_idx_ptr + r_id, mask=rlm, other=0)
                r_xs_st = tl.load(rx_xs_start_ptr + r_id, mask=rlm, other=0)
                r_xs_cnt = tl.load(rx_xs_count_ptr + r_id, mask=rlm, other=1)
                m0 = rlm & (sel_iloc >= thr) & (sel_iloc - thr < r_xs_cnt)
                m1 = rlm & (sel_iloc + 1 >= thr) & (sel_iloc + 1 - thr < r_xs_cnt)
                l0 = tl.minimum(tl.maximum(sel_iloc - thr, 0), r_xs_cnt - 1)
                l1 = tl.minimum(tl.maximum(sel_iloc + 1 - thr, 0), r_xs_cnt - 1)
                v0 = tl.load(rx_xs_data_ptr + r_xs_st + l0, mask=m0, other=0.0)
                v1 = tl.load(rx_xs_data_ptr + r_xs_st + l1, mask=m1, other=0.0)
                rxs = tl.where(rlm, (1.0 - sel_f) * v0 + sel_f * v1, 0.0)
                acc_in = tl.where(rlm, acc_in + rxs, acc_in)
                hit_r = rlm & ((acc_in >= cut_in) | (ri + 1 == rx_cnt))
                sel_rx = tl.where(hit_r, r_id, sel_rx)
                pk_in = pk_in | hit_r
                ri = ri + 1
                rlm = has_inel_rx & (~pk_in) & (ri < rx_cnt)

            # Sample neutron products of sel_rx (first emitted neutron replaces current particle; extras -> sec bank)
            rx_cm = tl.load(rx_cm_ptr + sel_rx, mask=has_inel_rx, other=0) != 0
            A_in = tl.load(nuc_awr_ptr + sel_nidx, mask=has_inel_rx, other=1.0)
            p_st = tl.load(rx_prod_start_ptr + sel_rx, mask=has_inel_rx, other=0)
            p_cnt = tl.load(rx_prod_count_ptr + sel_rx, mask=has_inel_rx, other=0)

            got_primary = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
            pi = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
            plm = has_inel_rx & (pi < p_cnt)
            while tl.sum(plm.to(tl.int32), axis=0) > 0:
                p_id = p_st + pi
                yf = tl.load(prod_yield_func_ptr + p_id, mask=plm, other=-1)
                yc = tl.load(prod_yield_const_ptr + p_id, mask=plm, other=1.0)
                yv = tl.where(
                    yf >= 0,
                    _ce_eval_func1d(yf, E, plm & (yf >= 0), func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr),
                    yc,
                )
                rng, xi_y = _pcg64_next(rng, True)
                n_em = tl.where(plm, tl.math.floor(tl.maximum(yv, 0.0) + xi_y).to(tl.int32), 0)

                ei_k = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
                em_m = plm & (ei_k < n_em)
                while tl.sum(em_m.to(tl.int32), axis=0) > 0:
                    E_s, mu_s, rng = _ce_sample_product_dist(
                        p_id, E, rng, em_m,
                        prod_dist_start_ptr, prod_dist_count_ptr,
                        pdist_app_func_ptr, pdist_type_ptr, pdist_idx_ptr, pdist_edist_idx_ptr,
                        func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
                        ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
                        ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
                        ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
                        edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
                        ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
                        ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
                        ct_eout_ptr, ct_p_ptr, ct_c_ptr,
                        km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
                        km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
                        km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
                        corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
                        corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
                        corr_eout_ptr, corr_p_ptr, corr_c_ptr,
                        corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
                        corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
                        nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
                        HAS_KM, HAS_CORR, HAS_NBODY,
                    )
                    # Convert CM -> Lab if rx_cm
                    Ap1 = A_in + 1.0
                    E_lab = tl.where(
                        rx_cm,
                        tl.maximum(E_s + (E + 2.0 * mu_s * Ap1 * tl.math.sqrt(tl.maximum(E * E_s, 0.0))) / (Ap1 * Ap1), 1.0e-11),
                        E_s,
                    )
                    mu_lab = tl.where(
                        rx_cm,
                        tl.minimum(
                            tl.maximum(
                                mu_s * tl.math.sqrt(E_s / E_lab) + (1.0 / Ap1) * tl.math.sqrt(E / E_lab),
                                -1.0,
                            ),
                            1.0,
                        ),
                        mu_s,
                    )
                    rng, xi_pi = _pcg64_next(rng, True)
                    uix, uiy, uiz = _ce_rotate_angle(ux, uy, uz, mu_lab, xi_pi)

                    is_prim = em_m & (~got_primary)
                    is_sec = em_m & got_primary
                    E_new = tl.where(is_prim, E_lab, E_new)
                    ux_new = tl.where(is_prim, uix, ux_new)
                    uy_new = tl.where(is_prim, uiy, uy_new)
                    uz_new = tl.where(is_prim, uiz, uz_new)
                    got_primary = got_primary | is_prim

                    n_s_vec = is_sec.to(tl.int32)
                    blk_s = tl.sum(n_s_vec, axis=0)
                    if blk_s > 0:
                        blk_sb = tl.atomic_add(sec_count_ptr, blk_s)
                        slot_s = blk_sb + tl.cumsum(n_s_vec, axis=0) - n_s_vec
                        ok_s = is_sec & (slot_s < sec_cap)
                        ch_rng = rng ^ ((ei_k.to(tl.uint64) + tl.full([], 31, tl.uint64)) * tl.full([], 0x94D049BB133111EB, tl.uint64))
                        tl.store(sec_rx_ptr + slot_s, rx, mask=ok_s)
                        tl.store(sec_ry_ptr + slot_s, ry, mask=ok_s)
                        tl.store(sec_rz_ptr + slot_s, rz, mask=ok_s)
                        tl.store(sec_ux_ptr + slot_s, uix, mask=ok_s)
                        tl.store(sec_uy_ptr + slot_s, uiy, mask=ok_s)
                        tl.store(sec_uz_ptr + slot_s, uiz, mask=ok_s)
                        tl.store(sec_E_ptr + slot_s, E_lab, mask=ok_s)
                        tl.store(sec_wgt_ptr + slot_s, wgt, mask=ok_s)
                        tl.store(sec_rng_ptr + slot_s, ch_rng, mask=ok_s)
                        tl.store(sec_last_surf_ptr + slot_s, tl.full([BLOCK_SIZE], -1, tl.int32), mask=ok_s)

                    ei_k = ei_k + 1
                    em_m = plm & (ei_k < n_em)

                pi = pi + 1
                plm = has_inel_rx & (pi < p_cnt)

            alive = tl.where(has_inel_rx & (~got_primary), False, alive)

    # 5) Collision weight-window checkpoint
    if HAS_WW:
        if ww_active != 0:
            if tl.sum(alive.to(tl.int32), axis=0) > 0:
                neg1 = tl.full([BLOCK_SIZE], -1, tl.int32)
                wgt, rng, alive = _ce_apply_ww(
                    rx, ry, rz, ux_new, uy_new, uz_new, E_new, wgt, rng, cell_idx, neg1, alive,
                    WW_MESH_TYPE, ww_n_mesh, ww_n_ebins,
                    ww_reg_nx, ww_reg_ny, ww_reg_nz,
                    ww_reg_llx, ww_reg_lly, ww_reg_llz,
                    ww_reg_iwx, ww_reg_iwy, ww_reg_iwz, WW_REG_ZUNB,
                    ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
                    ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
                    ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
                    ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
                    ww_survival_ratio, ww_max_split, ww_weight_cutoff,
                    sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
                    sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
                    sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
                    sec_count_ptr, sec_cap,
                )

    if HAS_URR:
        urr_seed = tl.where(
            alive & (E_new != E),
            urr_seed + tl.full([], 0x9E3779B97F4A7C15, tl.uint64),
            urr_seed,
        )
    return ux_new, uy_new, uz_new, E_new, wgt, rng, urr_seed, alive, local_kcol, local_kabs


# ==============================================================================
# Kernel 3: CE Collision Physics Kernel (compacted colliding particles only)
# ==============================================================================


@triton.jit(
    do_not_specialize=(
        "n_col", "fb_cap",
        "n_cells", "n_mats", "n_univs", "n_tallies",
        "score_tallies_i", "ww_active", "ww_n_mesh", "ww_n_ebins",
        "ww_reg_nx", "ww_reg_ny", "ww_reg_nz",
        "ww_cyl_nr", "ww_cyl_nphi", "ww_cyl_nz",
        "ww_max_split", "sec_cap",
    )
)
def ce_collision_kernel(
    n_col,
    col_idx_ptr,  # int32 [n_col] indices into particle arrays
    # Particle SoA (in-place)
    p_rx_ptr, p_ry_ptr, p_rz_ptr,
    p_ux_ptr, p_uy_ptr, p_uz_ptr,
    p_E_ptr, p_wgt_ptr, p_rng_ptr, p_urr_seed_ptr,
    p_last_surf_ptr, p_state_ptr, p_cell_ptr, p_mat_ptr, p_univ_ptr,
    p_sig_t_ptr, p_sig_abs_ptr, p_sig_fiss_ptr, p_sig_nuf_ptr, p_sig_hl_ptr, p_sig_kf_ptr,
    # CE Nuclear Data
    mat_nuc_start_ptr, mat_nuc_count_ptr, mat_kT_ptr,
    mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
    nuc_awr_ptr, nuc_kT_ptr, nuc_fissionable_ptr,
    nuc_e_start_ptr, nuc_e_count_ptr,
    nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
    nuc_elastic_ang_ptr, nuc_rx_start_ptr, nuc_rx_count_ptr,
    nuc_fiss_rx_start_ptr, nuc_fiss_rx_count_ptr,
    e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
    rx_cm_ptr, rx_thresh_idx_ptr, rx_xs_start_ptr, rx_xs_count_ptr,
    rx_prod_start_ptr, rx_prod_count_ptr, rx_xs_data_ptr,
    prod_yield_func_ptr, prod_yield_const_ptr, prod_dist_start_ptr, prod_dist_count_ptr,
    pdist_app_func_ptr, pdist_type_ptr, pdist_idx_ptr, pdist_edist_idx_ptr,
    func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
    ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
    ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
    ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
    edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
    ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
    ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
    ct_eout_ptr, ct_p_ptr, ct_c_ptr,
    km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
    km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
    km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
    corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
    corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
    corr_eout_ptr, corr_p_ptr, corr_c_ptr,
    corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
    corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
    nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
    sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_n_eout_ptr, sab_n_mu_ptr,
    sab_skewed_ptr, sab_eout_off_ptr, sab_mu_off_ptr, sab_cont_idx_ptr,
    sab_e_in_ptr, sab_xs_ptr, sab_e_out_ptr, sab_mu_out_ptr,
    sab_c_e_start_ptr, sab_c_e_count_ptr, sab_c_e_in_ptr,
    sab_c_tab_start_ptr, sab_c_tab_count_ptr,
    sab_c_tab_mu_start_ptr, sab_c_tab_nmu_ptr,
    sab_c_eout_ptr, sab_c_p_ptr, sab_c_c_ptr, sab_c_mu_ptr,
    sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
    sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
    nuc_urr_idx_ptr,
    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
    urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
    # Eigenvalue / Fission bank / Global tallies
    k_eff, score_tallies_i,
    gt_batch_ptr,
    fb_rx_ptr, fb_ry_ptr, fb_rz_ptr,
    fb_ux_ptr, fb_uy_ptr, fb_uz_ptr,
    fb_E_ptr, fb_wgt_ptr, fb_count_ptr, fb_cap,
    # Collision tallies (optional)
    n_cells, n_mats, n_univs, n_tallies,
    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
    tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
    tally_cell_idx_ptr, tally_cell_stride_ptr,
    tally_mat_idx_ptr, tally_mat_stride_ptr,
    tally_univ_idx_ptr, tally_univ_stride_ptr,
    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
    cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
    cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
    cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
    cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
    tally_batch_buf_ptr,
    # Weight windows & Secondary bank
    ww_active,
    ww_n_mesh, ww_n_ebins,
    ww_reg_nx, ww_reg_ny, ww_reg_nz,
    ww_reg_llx, ww_reg_lly, ww_reg_llz,
    ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
    ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
    ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
    ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
    ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
    ww_survival_ratio, ww_max_split, ww_weight_cutoff,
    sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
    sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
    sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
    sec_count_ptr, sec_cap,
    # Survival biasing / cutoff params
    wgt_cutoff, wgt_survive,
    # Constexpr specialization
    BLOCK_SIZE: tl.constexpr,
    INF_DIST: tl.constexpr,
    IS_EIGENVALUE: tl.constexpr,
    CREATE_FISSION_FIXED: tl.constexpr,
    SURVIVAL_BIASING: tl.constexpr,
    HAS_COLLISION_TALLIES: tl.constexpr,
    HAS_REG_MESH: tl.constexpr,
    HAS_CYL_MESH: tl.constexpr,
    HAS_EFUNC: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
    HAS_SAB: tl.constexpr,
    HAS_SAB_CONT: tl.constexpr,
    HAS_SAB_EL: tl.constexpr,
    HAS_URR: tl.constexpr,
    HAS_FISSION: tl.constexpr,
    HAS_KM: tl.constexpr,
    HAS_CORR: tl.constexpr,
    HAS_NBODY: tl.constexpr,
    HAS_WW: tl.constexpr,
    WW_MESH_TYPE: tl.constexpr,
    WW_REG_ZUNB: tl.constexpr,
):
    """Execute full CE neutron collision physics on compacted colliding particles."""
    tid = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = tid < n_col
    pid = tl.load(col_idx_ptr + tid, mask=active, other=0)

    rx = tl.load(p_rx_ptr + pid, mask=active, other=0.0)
    ry = tl.load(p_ry_ptr + pid, mask=active, other=0.0)
    rz = tl.load(p_rz_ptr + pid, mask=active, other=0.0)
    ux = tl.load(p_ux_ptr + pid, mask=active, other=1.0)
    uy = tl.load(p_uy_ptr + pid, mask=active, other=0.0)
    uz = tl.load(p_uz_ptr + pid, mask=active, other=0.0)
    E = tl.load(p_E_ptr + pid, mask=active, other=1.0e6)
    wgt = tl.load(p_wgt_ptr + pid, mask=active, other=1.0)
    rng = tl.load(p_rng_ptr + pid, mask=active, other=tl.full([], 1, tl.uint64))
    urr_seed = (
        tl.load(p_urr_seed_ptr + pid, mask=active, other=tl.full([], 1, tl.uint64))
        if HAS_URR
        else tl.zeros([BLOCK_SIZE], dtype=tl.uint64)
    )
    cell_idx = tl.load(p_cell_ptr + pid, mask=active, other=-1)
    mat_idx = tl.load(p_mat_ptr + pid, mask=active, other=-1)
    univ_idx = tl.load(p_univ_ptr + pid, mask=active, other=0)

    # Load precomputed macro XS cached by ce_advance_kernel
    sig_t = tl.load(p_sig_t_ptr + pid, mask=active, other=0.0)
    sig_abs = tl.load(p_sig_abs_ptr + pid, mask=active, other=0.0)
    sig_fiss = tl.load(p_sig_fiss_ptr + pid, mask=active, other=0.0)
    sig_nuf = tl.load(p_sig_nuf_ptr + pid, mask=active, other=0.0)
    sig_hl = tl.load(p_sig_hl_ptr + pid, mask=active, other=0.0) if HAS_HEATING_LOCAL else tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_kf = tl.load(p_sig_kf_ptr + pid, mask=active, other=0.0) if HAS_KAPPA_FISSION else tl.zeros([BLOCK_SIZE], dtype=tl.float64)

    ux_new, uy_new, uz_new, E_new, wgt, rng, urr_seed, alive, local_kcol, local_kabs = _ce_collision_step(
        active, pid,
        rx, ry, rz, ux, uy, uz, E, wgt, rng, urr_seed,
        cell_idx, mat_idx, univ_idx,
        sig_t, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf,
        mat_nuc_start_ptr, mat_nuc_count_ptr, mat_kT_ptr,
        mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
        nuc_awr_ptr, nuc_kT_ptr, nuc_fissionable_ptr,
        nuc_e_start_ptr, nuc_e_count_ptr,
        nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
        nuc_elastic_ang_ptr, nuc_rx_start_ptr, nuc_rx_count_ptr,
        nuc_fiss_rx_start_ptr, nuc_fiss_rx_count_ptr,
        e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
        rx_cm_ptr, rx_thresh_idx_ptr, rx_xs_start_ptr, rx_xs_count_ptr,
        rx_prod_start_ptr, rx_prod_count_ptr, rx_xs_data_ptr,
        prod_yield_func_ptr, prod_yield_const_ptr, prod_dist_start_ptr, prod_dist_count_ptr,
        pdist_app_func_ptr, pdist_type_ptr, pdist_idx_ptr, pdist_edist_idx_ptr,
        func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
        ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
        ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
        ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
        edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
        ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
        ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
        ct_eout_ptr, ct_p_ptr, ct_c_ptr,
        km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
        km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
        km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
        corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
        corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
        corr_eout_ptr, corr_p_ptr, corr_c_ptr,
        corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
        corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
        nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
        sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_n_eout_ptr, sab_n_mu_ptr,
        sab_skewed_ptr, sab_eout_off_ptr, sab_mu_off_ptr, sab_cont_idx_ptr,
        sab_e_in_ptr, sab_xs_ptr, sab_e_out_ptr, sab_mu_out_ptr,
        sab_c_e_start_ptr, sab_c_e_count_ptr, sab_c_e_in_ptr,
        sab_c_tab_start_ptr, sab_c_tab_count_ptr,
        sab_c_tab_mu_start_ptr, sab_c_tab_nmu_ptr,
        sab_c_eout_ptr, sab_c_p_ptr, sab_c_c_ptr, sab_c_mu_ptr,
        sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
        sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
        nuc_urr_idx_ptr,
        urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
        urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
        urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
        urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
        k_eff, score_tallies_i,
        fb_rx_ptr, fb_ry_ptr, fb_rz_ptr,
        fb_ux_ptr, fb_uy_ptr, fb_uz_ptr,
        fb_E_ptr, fb_wgt_ptr, fb_count_ptr, fb_cap,
        n_cells, n_mats, n_univs, n_tallies,
        tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
        tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
        tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
        tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
        tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
        tally_cell_idx_ptr, tally_cell_stride_ptr,
        tally_mat_idx_ptr, tally_mat_stride_ptr,
        tally_univ_idx_ptr, tally_univ_stride_ptr,
        ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
        efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
        cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
        mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
        mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
        mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
        mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
        mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
        cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
        cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
        cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
        cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
        tally_batch_buf_ptr,
        ww_active,
        ww_n_mesh, ww_n_ebins,
        ww_reg_nx, ww_reg_ny, ww_reg_nz,
        ww_reg_llx, ww_reg_lly, ww_reg_llz,
        ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
        ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
        ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
        ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
        ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
        ww_survival_ratio, ww_max_split, ww_weight_cutoff,
        sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
        sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
        sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
        sec_count_ptr, sec_cap,
        wgt_cutoff, wgt_survive,
        BLOCK_SIZE, INF_DIST,
        IS_EIGENVALUE, CREATE_FISSION_FIXED, SURVIVAL_BIASING,
        HAS_COLLISION_TALLIES, HAS_REG_MESH, HAS_CYL_MESH, HAS_EFUNC,
        HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
        HAS_SAB, HAS_SAB_CONT, HAS_SAB_EL, HAS_URR, HAS_FISSION, HAS_KM, HAS_CORR, HAS_NBODY,
        HAS_WW, WW_MESH_TYPE, WW_REG_ZUNB,
    )

    # Store updated particle state
    new_state = tl.where(alive, STATE_ACTIVE, STATE_DEAD)
    if HAS_URR:
        tl.store(p_urr_seed_ptr + pid, urr_seed, mask=active)
    tl.store(p_ux_ptr + pid, ux_new, mask=active)
    tl.store(p_uy_ptr + pid, uy_new, mask=active)
    tl.store(p_uz_ptr + pid, uz_new, mask=active)
    tl.store(p_E_ptr + pid, E_new, mask=active)
    tl.store(p_wgt_ptr + pid, wgt, mask=active)
    tl.store(p_rng_ptr + pid, rng, mask=active)
    tl.store(p_last_surf_ptr + pid, tl.full([BLOCK_SIZE], -1, tl.int32), mask=active)
    tl.store(p_state_ptr + pid, new_state, mask=active)

    if IS_EIGENVALUE:
        b_kcol = tl.sum(local_kcol, axis=0)
        if b_kcol != 0.0:
            tl.atomic_add(gt_batch_ptr + 0, b_kcol)
        b_kabs = tl.sum(local_kabs, axis=0)
        if b_kabs != 0.0:
            tl.atomic_add(gt_batch_ptr + 1, b_kabs)


# ==============================================================================
# Kernel 3B: Persistent Single-Launch Work-Stealing CE Transport Kernel
# ==============================================================================


@triton.jit(
    do_not_specialize=(
        "n_wave", "root_universe_idx", "n_cells", "n_mats", "n_univs", "n_surfs",
        "max_particle_events", "n_tallies", "fb_cap",
        "score_tallies_i", "ww_active", "ww_n_mesh", "ww_n_ebins",
        "ww_reg_nx", "ww_reg_ny", "ww_reg_nz",
        "ww_cyl_nr", "ww_cyl_nphi", "ww_cyl_nz",
        "ww_max_split", "sec_cap",
    )
)
def ce_transport_persistent_kernel(
    work_counter_ptr,
    n_wave,
    # Read-only input wave bank
    wave_rx_ptr, wave_ry_ptr, wave_rz_ptr,
    wave_ux_ptr, wave_uy_ptr, wave_uz_ptr,
    wave_E_ptr, wave_wgt_ptr, wave_rng_ptr, wave_last_surf_ptr,
    # Geometry
    root_universe_idx, n_cells, n_mats, n_univs, n_surfs,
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
    # Material macro XS tables
    keff_hl, score_tallies_i,
    mat_has_macro_ptr, mat_e_start_ptr, mat_e_count_ptr,
    mat_log_e_min_ptr, mat_inv_dlog_e_ptr, mat_hash_table_ptr,
    mat_urr_emin_ptr, mat_urr_emax_ptr,
    mat_urr_start_ptr, mat_urr_count_ptr, mat_urr_nuc_idx_ptr, mat_urr_dens_ptr,
    mat_e_grid_ptr, mat_xs_tot_ptr, mat_xs_abs_ptr, mat_xs_fiss_ptr, mat_xs_nufiss_ptr,
    mat_xs_kf_ptr, mat_xs_hl_901_ptr, mat_xs_hl_kfiss_ptr,
    # CE Nuclear Data
    mat_nuc_start_ptr, mat_nuc_count_ptr, mat_kT_ptr,
    mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
    nuc_awr_ptr, nuc_kT_ptr, nuc_fissionable_ptr,
    nuc_e_start_ptr, nuc_e_count_ptr,
    nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
    nuc_elastic_ang_ptr, nuc_rx_start_ptr, nuc_rx_count_ptr,
    nuc_fiss_rx_start_ptr, nuc_fiss_rx_count_ptr,
    e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
    nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr,
    rx_cm_ptr, rx_thresh_idx_ptr, rx_xs_start_ptr, rx_xs_count_ptr,
    rx_prod_start_ptr, rx_prod_count_ptr, rx_xs_data_ptr,
    prod_yield_func_ptr, prod_yield_const_ptr, prod_dist_start_ptr, prod_dist_count_ptr,
    pdist_app_func_ptr, pdist_type_ptr, pdist_idx_ptr, pdist_edist_idx_ptr,
    func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
    ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
    ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
    ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
    edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
    ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
    ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
    ct_eout_ptr, ct_p_ptr, ct_c_ptr,
    km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
    km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
    km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
    corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
    corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
    corr_eout_ptr, corr_p_ptr, corr_c_ptr,
    corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
    corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
    nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
    sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_n_eout_ptr, sab_n_mu_ptr,
    sab_skewed_ptr, sab_eout_off_ptr, sab_mu_off_ptr, sab_cont_idx_ptr,
    sab_e_in_ptr, sab_xs_ptr, sab_e_out_ptr, sab_mu_out_ptr,
    sab_c_e_start_ptr, sab_c_e_count_ptr, sab_c_e_in_ptr,
    sab_c_tab_start_ptr, sab_c_tab_count_ptr,
    sab_c_tab_mu_start_ptr, sab_c_tab_nmu_ptr,
    sab_c_eout_ptr, sab_c_p_ptr, sab_c_c_ptr, sab_c_mu_ptr,
    sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
    sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
    nuc_urr_idx_ptr,
    urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
    urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
    urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
    urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
    # Eigenvalue / Fission bank / Global tallies
    k_eff, gt_batch_ptr, lost_count_ptr, max_particle_events,
    fb_rx_ptr, fb_ry_ptr, fb_rz_ptr,
    fb_ux_ptr, fb_uy_ptr, fb_uz_ptr,
    fb_E_ptr, fb_wgt_ptr, fb_count_ptr, fb_cap,
    # Tallies
    n_tallies,
    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
    tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
    tally_cell_idx_ptr, tally_cell_stride_ptr,
    tally_mat_idx_ptr, tally_mat_stride_ptr,
    tally_univ_idx_ptr, tally_univ_stride_ptr,
    tally_surf_idx_ptr, tally_surf_stride_ptr,
    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr, surf_lut_ptr,
    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
    cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
    cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
    cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
    cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
    tally_batch_buf_ptr,
    # Weight windows & Secondary bank
    ww_active,
    ww_n_mesh, ww_n_ebins,
    ww_reg_nx, ww_reg_ny, ww_reg_nz,
    ww_reg_llx, ww_reg_lly, ww_reg_llz,
    ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
    ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
    ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
    ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
    ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
    ww_survival_ratio, ww_max_split, ww_weight_cutoff,
    sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
    sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
    sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
    sec_count_ptr, sec_cap,
    wgt_cutoff, wgt_survive,
    # Constexpr specialization
    BLOCK_SIZE: tl.constexpr,
    REFILL_THRESH: tl.constexpr,
    MAX_LEVELS: tl.constexpr,
    INF_DIST: tl.constexpr,
    SENSE_TOL: tl.constexpr,
    COINC_TOL: tl.constexpr,
    REL_TOL: tl.constexpr,
    IS_EIGENVALUE: tl.constexpr,
    CREATE_FISSION_FIXED: tl.constexpr,
    SURVIVAL_BIASING: tl.constexpr,
    HAS_TALLIES: tl.constexpr,
    HAS_COLLISION_TALLIES: tl.constexpr,
    HAS_SURFACE_TALLIES: tl.constexpr,
    HAS_REG_MESH: tl.constexpr,
    HAS_CYL_MESH: tl.constexpr,
    HAS_EFUNC: tl.constexpr,
    HAS_HEATING_LOCAL: tl.constexpr,
    HAS_KAPPA_FISSION: tl.constexpr,
    HAS_MAT_MACRO: tl.constexpr,
    HAS_SAB: tl.constexpr,
    HAS_SAB_CONT: tl.constexpr,
    HAS_SAB_EL: tl.constexpr,
    HAS_URR: tl.constexpr,
    HAS_FISSION: tl.constexpr,
    HAS_KM: tl.constexpr,
    HAS_CORR: tl.constexpr,
    HAS_NBODY: tl.constexpr,
    HAS_WW: tl.constexpr,
    WW_MESH_TYPE: tl.constexpr,
    WW_REG_ZUNB: tl.constexpr,
    HAS_XPLANE: tl.constexpr,
    HAS_YPLANE: tl.constexpr,
    HAS_ZPLANE: tl.constexpr,
    HAS_PLANE: tl.constexpr,
    HAS_XCYL: tl.constexpr,
    HAS_YCYL: tl.constexpr,
    HAS_ZCYL: tl.constexpr,
    HAS_SPHERE: tl.constexpr,
    HAS_QUAD: tl.constexpr,
    HAS_WHITE_BC: tl.constexpr,
    HAS_LATTICE: tl.constexpr,
    HAS_TRANSLATION: tl.constexpr,
    HAS_NEIGHBOR_LIST: tl.constexpr,
):
    """Single-launch persistent work-stealing CE neutron transport kernel.

    Particles remain in registers from birth to death with zero HBM particle writebacks
    and zero host-device syncs per wave. Dead lanes refill dynamically from work_counter_ptr.
    """
    lane_id = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    urr_xor = tl.full([], 0x5A17D2E493B8F10D, tl.uint64)

    base = tl.atomic_add(work_counter_ptr, BLOCK_SIZE)
    next_hint = base + BLOCK_SIZE
    pidx = base + tl.arange(0, BLOCK_SIZE)
    alive = pidx < n_wave
    any_processed = tl.sum(alive.to(tl.int32), axis=0) > 0

    safe_p = tl.where(alive, pidx, 0)
    rx = tl.load(wave_rx_ptr + safe_p, mask=alive, other=0.0)
    ry = tl.load(wave_ry_ptr + safe_p, mask=alive, other=0.0)
    rz = tl.load(wave_rz_ptr + safe_p, mask=alive, other=0.0)
    ux = tl.load(wave_ux_ptr + safe_p, mask=alive, other=1.0)
    uy = tl.load(wave_uy_ptr + safe_p, mask=alive, other=0.0)
    uz = tl.load(wave_uz_ptr + safe_p, mask=alive, other=0.0)
    E = tl.load(wave_E_ptr + safe_p, mask=alive, other=1.0e6)
    wgt = tl.load(wave_wgt_ptr + safe_p, mask=alive, other=0.0)
    rng = tl.load(wave_rng_ptr + safe_p, mask=alive, other=tl.full([], 1, tl.uint64))
    urr_seed = (rng ^ urr_xor) if HAS_URR else tl.zeros([BLOCK_SIZE], dtype=tl.uint64)
    last_surf = tl.load(wave_last_surf_ptr + safe_p, mask=alive, other=-1)
    events = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

    inv_ux = _safe_inv(ux, INF_DIST)
    inv_uy = _safe_inv(uy, INF_DIST)
    inv_uz = _safe_inv(uz, INF_DIST)

    cached_mat = tl.full([BLOCK_SIZE], -2, tl.int32)
    sig_t = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_abs = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_fiss = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_nuf = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_hl = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    sig_kf = tl.zeros([BLOCK_SIZE], dtype=tl.float64)

    local_kcol = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    local_kabs = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    local_ktra = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    local_leak = tl.zeros([BLOCK_SIZE], dtype=tl.float64)
    local_lost = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

    while tl.sum(alive.to(tl.int32), axis=0) > 0:
        found, mat_idx, cell_idx, univ_idx, d_surf, hit_is_lat, hit_surf, hit_bc, hit_alb, hit_nx, hit_ny, hit_nz = _locate_and_distance(
            rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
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

        # Lost particle handling
        is_lost = alive & (~found)
        local_lost = local_lost + is_lost.to(tl.int32)
        alive = alive & found

        # Evaluate macro XS only when material changed or energy changed (cached_mat == -2)
        need_xs = alive & (mat_idx != cached_mat)
        if tl.sum(need_xs.to(tl.int32), axis=0) > 0:
            is_mat = need_xs & (mat_idx >= 0)
            st_n, sa_n, sf_n, snf_n, shl_n, skf_n = _ce_eval_mat_xs_fast(
                mat_idx, E, urr_seed, is_mat, keff_hl,
                mat_has_macro_ptr, mat_e_start_ptr, mat_e_count_ptr,
                mat_log_e_min_ptr, mat_inv_dlog_e_ptr, mat_hash_table_ptr,
                mat_urr_emin_ptr, mat_urr_emax_ptr,
                mat_urr_start_ptr, mat_urr_count_ptr, mat_urr_nuc_idx_ptr, mat_urr_dens_ptr,
                mat_e_grid_ptr, mat_xs_tot_ptr, mat_xs_abs_ptr, mat_xs_fiss_ptr, mat_xs_nufiss_ptr,
                mat_xs_kf_ptr, mat_xs_hl_901_ptr, mat_xs_hl_kfiss_ptr,
                mat_nuc_start_ptr, mat_nuc_count_ptr,
                mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
                nuc_e_start_ptr, nuc_e_count_ptr,
                nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
                e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
                nuc_fiss_q_ptr, xs_hl_901_ptr, xs_hl_qfiss_ptr,
                sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_e_in_ptr, sab_xs_ptr,
                sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
                sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
                nuc_urr_idx_ptr,
                urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
                urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
                urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
                urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
                HAS_MAT_MACRO, HAS_SAB, HAS_SAB_EL, HAS_URR, HAS_KAPPA_FISSION, HAS_HEATING_LOCAL,
            )
            sig_t = tl.where(need_xs, tl.where(is_mat, st_n, 0.0), sig_t)
            sig_abs = tl.where(need_xs, tl.where(is_mat, sa_n, 0.0), sig_abs)
            sig_fiss = tl.where(need_xs, tl.where(is_mat, sf_n, 0.0), sig_fiss)
            sig_nuf = tl.where(need_xs, tl.where(is_mat, snf_n, 0.0), sig_nuf)
            if HAS_HEATING_LOCAL:
                sig_hl = tl.where(need_xs, tl.where(is_mat, shl_n, 0.0), sig_hl)
            if HAS_KAPPA_FISSION:
                sig_kf = tl.where(need_xs, tl.where(is_mat, skf_n, 0.0), sig_kf)
            cached_mat = tl.where(need_xs, mat_idx, cached_mat)

        # Sample distance to collision
        rng, xi_d = _pcg64_next(rng, True)
        has_xs = alive & (sig_t > 0.0)
        d_col = tl.where(has_xs, -tl.math.log(xi_d) / tl.where(has_xs, sig_t, 1.0), INF_DIST)
        is_col = alive & (d_col < d_surf)
        d_step = tl.where(is_col, d_col, d_surf)

        # Tracklength global k_eff & user/internal tallies
        if IS_EIGENVALUE:
            local_ktra = tl.where(has_xs, local_ktra + wgt * d_step * sig_nuf, local_ktra)

        if HAS_TALLIES:
            if score_tallies_i != 0:
                _ce_score_tallies(
                    alive, EST_TRACKLENGTH,
                    rx, ry, rz, ux, uy, uz, inv_ux, inv_uy, inv_uz,
                    d_step, E, wgt, cell_idx, mat_idx, univ_idx,
                    sig_t, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf,
                    lane_id, n_tallies, n_cells, n_mats, n_univs,
                    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
                    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
                    tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
                    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
                    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
                    tally_cell_idx_ptr, tally_cell_stride_ptr,
                    tally_mat_idx_ptr, tally_mat_stride_ptr,
                    tally_univ_idx_ptr, tally_univ_stride_ptr,
                    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
                    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
                    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
                    mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
                    mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
                    mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
                    mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
                    mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
                    cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
                    cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
                    cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
                    cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
                    tally_batch_buf_ptr,
                    INF_DIST, HAS_REG_MESH, HAS_CYL_MESH, HAS_EFUNC,
                    HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
                )

        # Advance position
        rx = tl.where(alive, rx + d_step * ux, rx)
        ry = tl.where(alive, ry + d_step * uy, ry)
        rz = tl.where(alive, rz + d_step * uz, rz)
        events = tl.where(alive, events + 1, events)

        # Surface crossing branch
        is_cross = alive & (~is_col)
        is_vac = is_cross & (~hit_is_lat) & (hit_bc == BC_VACUUM)
        is_refl = is_cross & (~hit_is_lat) & (hit_bc == BC_REFLECTIVE)
        is_white = (is_cross & (~hit_is_lat) & (hit_bc == BC_WHITE)) if HAS_WHITE_BC else tl.zeros([BLOCK_SIZE], dtype=tl.int1)
        is_trans = is_cross & (~is_vac) & (~is_refl) & (~is_white)

        wgt_pre_bc = wgt
        if HAS_SURFACE_TALLIES:
            if score_tallies_i != 0:
                is_surf_cross = is_cross & (~hit_is_lat) & (hit_surf >= 0)
                _ce_score_surface_tallies(
                    is_surf_cross, hit_surf, ux, uy, uz, hit_nx, hit_ny, hit_nz, E, wgt_pre_bc,
                    cell_idx, mat_idx, univ_idx,
                    lane_id, n_tallies, n_cells, n_mats, n_univs, n_surfs,
                    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
                    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
                    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
                    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
                    tally_cell_idx_ptr, tally_cell_stride_ptr,
                    tally_mat_idx_ptr, tally_mat_stride_ptr,
                    tally_univ_idx_ptr, tally_univ_stride_ptr,
                    tally_surf_idx_ptr, tally_surf_stride_ptr,
                    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
                    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
                    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr, surf_lut_ptr,
                    tally_batch_buf_ptr,
                    HAS_EFUNC,
                )

        local_leak = tl.where(is_vac, local_leak + wgt, local_leak)
        alive = alive & (~is_vac)

        if tl.sum(is_refl.to(tl.int32), axis=0) > 0:
            dot_un = ux * hit_nx + uy * hit_ny + uz * hit_nz
            ux_r = ux - 2.0 * dot_un * hit_nx
            uy_r = uy - 2.0 * dot_un * hit_ny
            uz_r = uz - 2.0 * dot_un * hit_nz
            inv_nr = 1.0 / tl.math.sqrt(tl.maximum(ux_r * ux_r + uy_r * uy_r + uz_r * uz_r, 1.0e-30))
            ux = tl.where(is_refl, ux_r * inv_nr, ux)
            uy = tl.where(is_refl, uy_r * inv_nr, uy)
            uz = tl.where(is_refl, uz_r * inv_nr, uz)
            wgt = tl.where(is_refl, wgt * hit_alb, wgt)
            inv_ux = tl.where(is_refl, _safe_inv(ux, INF_DIST), inv_ux)
            inv_uy = tl.where(is_refl, _safe_inv(uy, INF_DIST), inv_uy)
            inv_uz = tl.where(is_refl, _safe_inv(uz, INF_DIST), inv_uz)

        if HAS_WHITE_BC:
            if tl.sum(is_white.to(tl.int32), axis=0) > 0:
                dot_w = ux * hit_nx + uy * hit_ny + uz * hit_nz
                sgn = tl.where(dot_w > 0.0, -1.0, 1.0)
                in_nx = hit_nx * sgn
                in_ny = hit_ny * sgn
                in_nz = hit_nz * sgn
                rng, xi_w1 = _pcg64_next(rng, True)
                rng, xi_w2 = _pcg64_next(rng, True)
                mu_w = tl.math.sqrt(xi_w1)
                wx_n, wy_n, wz_n = _ce_rotate_angle(in_nx, in_ny, in_nz, mu_w, xi_w2)
                ux = tl.where(is_white, wx_n, ux)
                uy = tl.where(is_white, wy_n, uy)
                uz = tl.where(is_white, wz_n, uz)
                wgt = tl.where(is_white, wgt * hit_alb, wgt)
                inv_ux = tl.where(is_white, _safe_inv(ux, INF_DIST), inv_ux)
                inv_uy = tl.where(is_white, _safe_inv(uy, INF_DIST), inv_uy)
                inv_uz = tl.where(is_white, _safe_inv(uz, INF_DIST), inv_uz)

        if HAS_SURFACE_TALLIES:
            if score_tallies_i != 0:
                is_rw_cross = (is_refl | is_white) & (hit_surf >= 0)
                _ce_score_surface_tallies(
                    is_rw_cross, hit_surf, ux, uy, uz, hit_nx, hit_ny, hit_nz, E, wgt_pre_bc,
                    cell_idx, mat_idx, univ_idx,
                    lane_id, n_tallies, n_cells, n_mats, n_univs, n_surfs,
                    tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
                    tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
                    tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
                    tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
                    tally_cell_idx_ptr, tally_cell_stride_ptr,
                    tally_mat_idx_ptr, tally_mat_stride_ptr,
                    tally_univ_idx_ptr, tally_univ_stride_ptr,
                    tally_surf_idx_ptr, tally_surf_stride_ptr,
                    ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
                    efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
                    cell_lut_ptr, mat_lut_ptr, univ_lut_ptr, surf_lut_ptr,
                    tally_batch_buf_ptr,
                    HAS_EFUNC,
                )

        last_surf = tl.where(is_cross, tl.where(hit_is_lat, -1, hit_surf), last_surf)

        if HAS_WW:
            if ww_active != 0:
                ww_chk = is_trans | is_refl | is_white
                if tl.sum(ww_chk.to(tl.int32), axis=0) > 0:
                    wgt, rng, ww_alive = _ce_apply_ww(
                        rx, ry, rz, ux, uy, uz, E, wgt, rng, cell_idx, last_surf, ww_chk,
                        WW_MESH_TYPE, ww_n_mesh, ww_n_ebins,
                        ww_reg_nx, ww_reg_ny, ww_reg_nz,
                        ww_reg_llx, ww_reg_lly, ww_reg_llz,
                        ww_reg_iwx, ww_reg_iwy, ww_reg_iwz, WW_REG_ZUNB,
                        ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
                        ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
                        ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
                        ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
                        ww_survival_ratio, ww_max_split, ww_weight_cutoff,
                        sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
                        sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
                        sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
                        sec_count_ptr, sec_cap,
                    )
                    alive = tl.where(ww_chk & (~ww_alive), False, alive)

        # Inline collision branch (reuses sig_t/sig_abs/sig_fiss/sig_nuf in registers)
        if tl.sum(is_col.to(tl.int32), axis=0) > 0:
            ux_c, uy_c, uz_c, E_c, wgt_c, rng_c, urr_c, alive_c, add_kcol, add_kabs = _ce_collision_step(
                is_col, lane_id,
                rx, ry, rz, ux, uy, uz, E, wgt, rng, urr_seed,
                cell_idx, mat_idx, univ_idx,
                sig_t, sig_abs, sig_fiss, sig_nuf, sig_hl, sig_kf,
                mat_nuc_start_ptr, mat_nuc_count_ptr, mat_kT_ptr,
                mat_nuc_idx_ptr, mat_nuc_dens_ptr, mat_nuc_sab_idx_ptr, mat_nuc_sab_frac_ptr,
                nuc_awr_ptr, nuc_kT_ptr, nuc_fissionable_ptr,
                nuc_e_start_ptr, nuc_e_count_ptr,
                nuc_log_e_min_ptr, nuc_inv_dlog_e_ptr, nuc_hash_table_ptr,
                nuc_elastic_ang_ptr, nuc_rx_start_ptr, nuc_rx_count_ptr,
                nuc_fiss_rx_start_ptr, nuc_fiss_rx_count_ptr,
                e_grid_ptr, xs_tot_ptr, xs_el_ptr, xs_abs_ptr, xs_fiss_ptr, xs_nufiss_ptr,
                rx_cm_ptr, rx_thresh_idx_ptr, rx_xs_start_ptr, rx_xs_count_ptr,
                rx_prod_start_ptr, rx_prod_count_ptr, rx_xs_data_ptr,
                prod_yield_func_ptr, prod_yield_const_ptr, prod_dist_start_ptr, prod_dist_count_ptr,
                pdist_app_func_ptr, pdist_type_ptr, pdist_idx_ptr, pdist_edist_idx_ptr,
                func_type_ptr, func_interp_ptr, func_start_ptr, func_count_ptr, func_x_ptr, func_y_ptr,
                ang_e_start_ptr, ang_e_count_ptr, ang_e_ptr,
                ang_tab_start_ptr, ang_tab_count_ptr, ang_tab_interp_ptr,
                ang_mu_x_ptr, ang_mu_p_ptr, ang_mu_c_ptr,
                edist_type_ptr, edist_p0_ptr, edist_p1_ptr, edist_f0_ptr, edist_f1_ptr, edist_ct_idx_ptr,
                ct_e_start_ptr, ct_e_count_ptr, ct_hist_e_ptr, ct_e_ptr,
                ct_tab_start_ptr, ct_tab_count_ptr, ct_tab_interp_ptr, ct_tab_ndisc_ptr,
                ct_eout_ptr, ct_p_ptr, ct_c_ptr,
                km_e_start_ptr, km_e_count_ptr, km_hist_e_ptr, km_e_ptr,
                km_tab_start_ptr, km_tab_count_ptr, km_tab_interp_ptr, km_tab_ndisc_ptr,
                km_eout_ptr, km_p_ptr, km_c_ptr, km_r_ptr, km_a_ptr,
                corr_e_start_ptr, corr_e_count_ptr, corr_hist_e_ptr, corr_e_ptr,
                corr_tab_start_ptr, corr_tab_count_ptr, corr_tab_interp_ptr, corr_tab_ndisc_ptr,
                corr_eout_ptr, corr_p_ptr, corr_c_ptr,
                corr_mu_start_ptr, corr_mu_count_ptr, corr_mu_interp_ptr,
                corr_mu_x_ptr, corr_mu_p_ptr, corr_mu_c_ptr,
                nbody_n_ptr, nbody_mr_ptr, nbody_A_ptr, nbody_Q_ptr,
                sab_e_max_ptr, sab_e_start_ptr, sab_e_count_ptr, sab_n_eout_ptr, sab_n_mu_ptr,
                sab_skewed_ptr, sab_eout_off_ptr, sab_mu_off_ptr, sab_cont_idx_ptr,
                sab_e_in_ptr, sab_xs_ptr, sab_e_out_ptr, sab_mu_out_ptr,
                sab_c_e_start_ptr, sab_c_e_count_ptr, sab_c_e_in_ptr,
                sab_c_tab_start_ptr, sab_c_tab_count_ptr,
                sab_c_tab_mu_start_ptr, sab_c_tab_nmu_ptr,
                sab_c_eout_ptr, sab_c_p_ptr, sab_c_c_ptr, sab_c_mu_ptr,
                sab_el_type_ptr, sab_el_start_ptr, sab_el_count_ptr,
                sab_el_bound_ptr, sab_el_dw_ptr, sab_el_e_ptr, sab_el_s_ptr,
                nuc_urr_idx_ptr,
                urr_e_start_ptr, urr_e_count_ptr, urr_n_cdf_ptr, urr_interp_ptr, urr_mult_smooth_ptr,
                urr_e_min_ptr, urr_e_max_ptr, urr_tab_offset_ptr,
                urr_inel_thresh_ptr, urr_inel_start_ptr, urr_inel_count_ptr,
                urr_energy_ptr, urr_cdf_ptr, urr_el_ptr, urr_fiss_ptr, urr_ng_ptr, urr_inel_xs_ptr,
                k_eff, score_tallies_i,
                fb_rx_ptr, fb_ry_ptr, fb_rz_ptr,
                fb_ux_ptr, fb_uy_ptr, fb_uz_ptr,
                fb_E_ptr, fb_wgt_ptr, fb_count_ptr, fb_cap,
                n_cells, n_mats, n_univs, n_tallies,
                tally_est_ptr, tally_buf_off_ptr, tally_n_vals_ptr, tally_stripes_ptr,
                tally_n_scores_ptr, tally_score_start_ptr, tally_score_codes_ptr,
                tally_mesh_idx_ptr, tally_mesh_stride_ptr, tally_mesh_type_ptr,
                tally_ce_e_idx_ptr, tally_e_stride_ptr, tally_efunc_idx_ptr,
                tally_pfilt_bin_ptr, tally_pfilt_stride_ptr,
                tally_cell_idx_ptr, tally_cell_stride_ptr,
                tally_mat_idx_ptr, tally_mat_stride_ptr,
                tally_univ_idx_ptr, tally_univ_stride_ptr,
                ce_efilt_start_ptr, ce_efilt_count_ptr, ce_efilt_edges_ptr,
                efunc_start_ptr, efunc_count_ptr, efunc_interp_ptr, efunc_e_ptr, efunc_y_ptr,
                cell_lut_ptr, mat_lut_ptr, univ_lut_ptr,
                mesh_nx_ptr, mesh_ny_ptr, mesh_nz_ptr,
                mesh_llx_ptr, mesh_lly_ptr, mesh_llz_ptr,
                mesh_urx_ptr, mesh_ury_ptr, mesh_urz_ptr,
                mesh_wx_ptr, mesh_wy_ptr, mesh_wz_ptr,
                mesh_iwx_ptr, mesh_iwy_ptr, mesh_iwz_ptr, mesh_zunb_ptr,
                cyl_nr_ptr, cyl_nphi_ptr, cyl_nz_ptr,
                cyl_ox_ptr, cyl_oy_ptr, cyl_oz_ptr,
                cyl_r_start_ptr, cyl_phi_start_ptr, cyl_z_start_ptr,
                cyl_r_grid_ptr, cyl_phi_grid_ptr, cyl_z_grid_ptr,
                tally_batch_buf_ptr,
                ww_active,
                ww_n_mesh, ww_n_ebins,
                ww_reg_nx, ww_reg_ny, ww_reg_nz,
                ww_reg_llx, ww_reg_lly, ww_reg_llz,
                ww_reg_iwx, ww_reg_iwy, ww_reg_iwz,
                ww_cyl_nr, ww_cyl_nphi, ww_cyl_nz,
                ww_cyl_ox, ww_cyl_oy, ww_cyl_oz,
                ww_cyl_r_ptr, ww_cyl_phi_ptr, ww_cyl_z_ptr,
                ww_ebounds_ptr, ww_lower_ptr, ww_upper_ptr,
                ww_survival_ratio, ww_max_split, ww_weight_cutoff,
                sec_rx_ptr, sec_ry_ptr, sec_rz_ptr,
                sec_ux_ptr, sec_uy_ptr, sec_uz_ptr,
                sec_E_ptr, sec_wgt_ptr, sec_rng_ptr, sec_last_surf_ptr,
                sec_count_ptr, sec_cap,
                wgt_cutoff, wgt_survive,
                BLOCK_SIZE, INF_DIST,
                IS_EIGENVALUE, CREATE_FISSION_FIXED, SURVIVAL_BIASING,
                HAS_COLLISION_TALLIES, HAS_REG_MESH, HAS_CYL_MESH, HAS_EFUNC,
                HAS_HEATING_LOCAL, HAS_KAPPA_FISSION,
                HAS_SAB, HAS_SAB_CONT, HAS_SAB_EL, HAS_URR, HAS_FISSION, HAS_KM, HAS_CORR, HAS_NBODY,
                HAS_WW, WW_MESH_TYPE, WW_REG_ZUNB,
            )
            if IS_EIGENVALUE:
                local_kcol = local_kcol + add_kcol
                local_kabs = local_kabs + add_kabs
            ux = tl.where(is_col, ux_c, ux)
            uy = tl.where(is_col, uy_c, uy)
            uz = tl.where(is_col, uz_c, uz)
            inv_ux = tl.where(is_col, _safe_inv(ux, INF_DIST), inv_ux)
            inv_uy = tl.where(is_col, _safe_inv(uy, INF_DIST), inv_uy)
            inv_uz = tl.where(is_col, _safe_inv(uz, INF_DIST), inv_uz)
            E = tl.where(is_col, E_c, E)
            wgt = tl.where(is_col, wgt_c, wgt)
            rng = tl.where(is_col, rng_c, rng)
            if HAS_URR:
                urr_seed = tl.where(is_col, urr_c, urr_seed)
            alive = tl.where(is_col, alive_c, alive)
            last_surf = tl.where(is_col, -1, last_surf)
            cached_mat = tl.where(is_col, -2, cached_mat)

        # Event limit guard
        alive = alive & (~(alive & (events >= max_particle_events)))

        # Dynamic lane refill from global work queue
        dead_mask = ~alive
        n_dead = tl.sum(dead_mask.to(tl.int32), axis=0)
        if (n_dead >= REFILL_THRESH) & (next_hint < n_wave):
            grab_base = tl.atomic_add(work_counter_ptr, n_dead)
            next_hint = grab_base + n_dead
            dead_rank = tl.cumsum(dead_mask.to(tl.int32), axis=0) - 1
            new_pidx = grab_base + dead_rank
            do_refill = dead_mask & (new_pidx < n_wave)
            if tl.sum(do_refill.to(tl.int32), axis=0) > 0:
                sn = tl.where(do_refill, new_pidx, 0)
                nrx = tl.load(wave_rx_ptr + sn, mask=do_refill, other=0.0)
                nry = tl.load(wave_ry_ptr + sn, mask=do_refill, other=0.0)
                nrz = tl.load(wave_rz_ptr + sn, mask=do_refill, other=0.0)
                nux = tl.load(wave_ux_ptr + sn, mask=do_refill, other=1.0)
                nuy = tl.load(wave_uy_ptr + sn, mask=do_refill, other=0.0)
                nuz = tl.load(wave_uz_ptr + sn, mask=do_refill, other=0.0)
                nE = tl.load(wave_E_ptr + sn, mask=do_refill, other=1.0e6)
                nwgt = tl.load(wave_wgt_ptr + sn, mask=do_refill, other=0.0)
                nrng = tl.load(wave_rng_ptr + sn, mask=do_refill, other=tl.full([], 1, tl.uint64))
                nls = tl.load(wave_last_surf_ptr + sn, mask=do_refill, other=-1)

                rx = tl.where(do_refill, nrx, rx)
                ry = tl.where(do_refill, nry, ry)
                rz = tl.where(do_refill, nrz, rz)
                ux = tl.where(do_refill, nux, ux)
                uy = tl.where(do_refill, nuy, uy)
                uz = tl.where(do_refill, nuz, uz)
                inv_ux = tl.where(do_refill, _safe_inv(nux, INF_DIST), inv_ux)
                inv_uy = tl.where(do_refill, _safe_inv(nuy, INF_DIST), inv_uy)
                inv_uz = tl.where(do_refill, _safe_inv(nuz, INF_DIST), inv_uz)
                E = tl.where(do_refill, nE, E)
                wgt = tl.where(do_refill, nwgt, wgt)
                rng = tl.where(do_refill, nrng, rng)
                if HAS_URR:
                    urr_seed = tl.where(do_refill, nrng ^ urr_xor, urr_seed)
                last_surf = tl.where(do_refill, nls, last_surf)
                events = tl.where(do_refill, 0, events)
                cached_mat = tl.where(do_refill, -2, cached_mat)
                alive = alive | do_refill

    if any_processed:
        if IS_EIGENVALUE:
            b_kcol = tl.sum(local_kcol, axis=0)
            if b_kcol != 0.0:
                tl.atomic_add(gt_batch_ptr + 0, b_kcol)
            b_kabs = tl.sum(local_kabs, axis=0)
            if b_kabs != 0.0:
                tl.atomic_add(gt_batch_ptr + 1, b_kabs)
            b_ktra = tl.sum(local_ktra, axis=0)
            if b_ktra != 0.0:
                tl.atomic_add(gt_batch_ptr + 2, b_ktra)
        b_leak = tl.sum(local_leak, axis=0)
        if b_leak != 0.0:
            tl.atomic_add(gt_batch_ptr + 3, b_leak)
        b_lost = tl.sum(local_lost, axis=0)
        if b_lost > 0:
            tl.atomic_add(lost_count_ptr, b_lost)


# ==============================================================================
# Kernel 4: CE Fission Bank Combing (Eigenvalue Mode)
# ==============================================================================


@triton.jit(
    do_not_specialize=("n_particles", "n_fission", "pid_offset", "base_seed", "gen_id")
)
def ce_comb_fission_bank_kernel(
    n_particles, n_fission, pid_offset, base_seed, gen_id,
    fb_rx_ptr, fb_ry_ptr, fb_rz_ptr,
    fb_ux_ptr, fb_uy_ptr, fb_uz_ptr,
    fb_E_ptr,
    out_rx_ptr, out_ry_ptr, out_rz_ptr,
    out_ux_ptr, out_uy_ptr, out_uz_ptr,
    out_E_ptr, out_wgt_ptr, out_rng_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """Uniformly comb n_fission sites into n_particles for the next generation."""
    pid = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = pid < n_particles
    rng = _splitmix64_seed(pid, pid_offset, base_seed, gen_id)
    rng, xi = _pcg64_next(rng, True)
    stride = n_fission.to(tl.float64) / n_particles.to(tl.float64)
    fidx = tl.math.floor((pid.to(tl.float64) + xi) * stride).to(tl.int32)
    fidx = tl.minimum(tl.maximum(fidx, 0), tl.maximum(n_fission - 1, 0))

    tl.store(out_rx_ptr + pid, tl.load(fb_rx_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_ry_ptr + pid, tl.load(fb_ry_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_rz_ptr + pid, tl.load(fb_rz_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_ux_ptr + pid, tl.load(fb_ux_ptr + fidx, mask=active, other=1.0), mask=active)
    tl.store(out_uy_ptr + pid, tl.load(fb_uy_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_uz_ptr + pid, tl.load(fb_uz_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_E_ptr + pid, tl.load(fb_E_ptr + fidx, mask=active, other=1.0e6), mask=active)
    tl.store(out_wgt_ptr + pid, tl.full([BLOCK_SIZE], 1.0, tl.float64), mask=active)
    tl.store(out_rng_ptr + pid, rng, mask=active)


@triton.jit(
    do_not_specialize=(
        "n_avail", "n_dst", "teeth_offset", "teeth_distance",
        "global_dst_start", "bank_prefix_start", "dst_write_offset",
        "pid_offset", "base_seed", "gen_id",
    )
)
def ce_comb_slice_kernel(
    n_avail, n_dst, teeth_offset, teeth_distance,
    global_dst_start, bank_prefix_start, dst_write_offset,
    pid_offset, base_seed, gen_id,
    fb_rx_ptr, fb_ry_ptr, fb_rz_ptr,
    fb_ux_ptr, fb_uy_ptr, fb_uz_ptr,
    fb_E_ptr,
    out_rx_ptr, out_ry_ptr, out_rz_ptr,
    out_ux_ptr, out_uy_ptr, out_uz_ptr,
    out_E_ptr, out_wgt_ptr, out_rng_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    """Comb a contiguous slice of global Uniform Combing teeth from a local fission bank."""
    tid = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = tid < n_dst
    g_pos = (global_dst_start + tid).to(tl.float64)
    g_tooth = tl.math.floor(teeth_offset + g_pos * teeth_distance).to(tl.int32)
    fidx = tl.minimum(tl.maximum(g_tooth - bank_prefix_start, 0), tl.maximum(n_avail - 1, 0))
    dst_idx = dst_write_offset + tid
    rng = _splitmix64_seed(tid, global_dst_start, base_seed, gen_id)

    tl.store(out_rx_ptr + dst_idx, tl.load(fb_rx_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_ry_ptr + dst_idx, tl.load(fb_ry_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_rz_ptr + dst_idx, tl.load(fb_rz_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_ux_ptr + dst_idx, tl.load(fb_ux_ptr + fidx, mask=active, other=1.0), mask=active)
    tl.store(out_uy_ptr + dst_idx, tl.load(fb_uy_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_uz_ptr + dst_idx, tl.load(fb_uz_ptr + fidx, mask=active, other=0.0), mask=active)
    tl.store(out_E_ptr + dst_idx, tl.load(fb_E_ptr + fidx, mask=active, other=1.0e6), mask=active)
    tl.store(out_wgt_ptr + dst_idx, tl.full([BLOCK_SIZE], 1.0, tl.float64), mask=active)
    tl.store(out_rng_ptr + dst_idx, rng, mask=active)
