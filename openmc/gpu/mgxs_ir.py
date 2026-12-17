"""Compile OpenMC Multi-Group Cross Section (MGXS) HDF5 library to GPU tensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np
import torch

import openmc

K_BOLTZMANN = 8.617333262e-5  # eV / K


@dataclass
class CompiledMGXS:
    """Flat GPU-resident multi-group macroscopic cross sections."""

    n_materials: int
    n_groups: int
    material_id_to_idx: dict[int, int]
    group_edges_asc: np.ndarray  # ascending eV, length G+1
    energy_bin_avg: np.ndarray  # group 0 = highest energy, length G

    # Per-material, per-group tensors: shape [M, G] (flattened [M * G] in kernels)
    xs_total: torch.Tensor
    xs_absorption: torch.Tensor
    xs_fission: torch.Tensor
    xs_nu_fission: torch.Tensor
    xs_scatter: torch.Tensor
    xs_weight_mult: torch.Tensor
    xs_fissionable: torch.Tensor  # int32 [M]

    # Cumulative distribution tensors: shape [M, G, G]
    xs_scatter_cdf: torch.Tensor
    xs_chi_cdf: torch.Tensor

    # Precomputed division-free reciprocals & collision ratios
    xs_inv_total: torch.Tensor    # float_dtype [M, G]: 1 / sig_t
    xs_inv_total64: torch.Tensor  # float64 [M, G]: 1 / sig_t (collision estimator)
    xs_kcol_ratio: torch.Tensor   # float64 [M, G]: sig_nf / sig_t
    xs_kabs_ratio: torch.Tensor   # float64 [M, G]: sig_nf / sig_a
    xs_abs_prob: torch.Tensor     # float64 [M, G]: sig_a / sig_t


def _select_temp_group(mat_group: h5py.Group, target_temp_k: float) -> h5py.Group:
    """Select the nearest temperature group inside an MGXS HDF5 dataset."""
    kt_group = mat_group["kTs"]
    best_name = None
    best_diff = float("inf")
    for name in kt_group.keys():
        kt_val = float(kt_group[name][()])
        temp_k = round(kt_val / K_BOLTZMANN)
        diff = abs(temp_k - target_temp_k)
        if diff < best_diff:
            best_diff = diff
            best_name = name
    if best_name is None:
        raise ValueError(f"No temperatures found in MGXS group {mat_group.name}")
    return mat_group[best_name]


def _decode_scatter_p0(
    t_group: h5py.Group, n_groups: int, order: int, scatter_format: str
) -> tuple[np.ndarray, np.ndarray]:
    """Decode compressed HDF5 scatter_data into dense P0 scatter & multiplicity [G, G]."""
    sd = t_group["scatter_data"]
    g_min = np.asarray(sd["g_min"][()], dtype=np.int64) - 1  # 1-based -> 0-based
    g_max = np.asarray(sd["g_max"][()], dtype=np.int64) - 1
    sflat = np.asarray(sd["scatter_matrix"][()], dtype=np.float64)

    has_mult = "multiplicity_matrix" in sd
    mflat = np.asarray(sd["multiplicity_matrix"][()], dtype=np.float64) if has_mult else None

    if scatter_format == "legendre":
        stride = order + 1
    else:
        raise NotImplementedError(
            f"MGXS scatter_format='{scatter_format}' is not yet supported on GPU (use 'legendre')."
        )
    if order > 0:
        raise NotImplementedError(
            f"Anisotropic MGXS order={order} > 0 is not yet supported in this GPU kernel."
        )

    smat = np.zeros((n_groups, n_groups), dtype=np.float64)
    mmat = np.ones((n_groups, n_groups), dtype=np.float64)

    pos = 0
    mpos = 0
    for gin in range(n_groups):
        lo = int(g_min[gin])
        hi = int(g_max[gin])
        for gout in range(lo, hi + 1):
            smat[gin, gout] = sflat[pos]
            pos += stride
            if has_mult:
                val = mflat[mpos]
                mmat[gin, gout] = val if val != 0.0 else 1.0
                mpos += 1
    return smat, mmat


def compile_mgxs(
    model: openmc.Model,
    mgxs_path: str | Path,
    device: torch.device,
    float_dtype: torch.dtype,
) -> CompiledMGXS:
    """Load an OpenMC MGXSLibrary HDF5 file and compile material XS to GPU tensors."""
    mgxs_path = Path(mgxs_path)
    if not mgxs_path.exists():
        raise FileNotFoundError(f"MGXS library file not found: {mgxs_path}")

    # Collect all materials from model (preferring model.materials if populated)
    if model.materials:
        mat_list = list(model.materials)
    else:
        mat_list = list(model.geometry.get_all_materials().values())
    mat_list.sort(key=lambda m: m.id)
    material_id_to_idx = {m.id: i for i, m in enumerate(mat_list)}
    n_mats = len(mat_list)

    target_temp = 294.0
    if model.settings.temperature and "default" in model.settings.temperature:
        target_temp = float(model.settings.temperature["default"])

    with h5py.File(mgxs_path, "r") as fh:
        n_groups = int(fh.attrs["energy_groups"])
        group_edges_asc = np.asarray(fh.attrs["group structure"][()], dtype=np.float64)
        # OpenMC MG group 0 is highest energy; group G-1 is lowest energy
        rev_edges = group_edges_asc[::-1]
        energy_bin_avg = 0.5 * (rev_edges[:-1] + rev_edges[1:])

        xs_total = np.zeros((n_mats, n_groups), dtype=np.float64)
        xs_abs = np.zeros((n_mats, n_groups), dtype=np.float64)
        xs_fiss = np.zeros((n_mats, n_groups), dtype=np.float64)
        xs_nufiss = np.zeros((n_mats, n_groups), dtype=np.float64)
        xs_scatt = np.zeros((n_mats, n_groups), dtype=np.float64)
        xs_wmult = np.ones((n_mats, n_groups), dtype=np.float64)
        xs_fissionable = np.zeros(n_mats, dtype=np.int32)
        xs_scatt_cdf = np.zeros((n_mats, n_groups, n_groups), dtype=np.float64)
        xs_chi_cdf = np.zeros((n_mats, n_groups, n_groups), dtype=np.float64)

        # Cache decoded HDF5 datasets by (macroscopic_name, temp_k) for fast compilation
        # when models contain thousands of materials sharing a macroscopic dataset.
        macro_cache: dict[tuple[str, float], tuple] = {}

        for mi, mat in enumerate(mat_list):
            macro_val = getattr(mat, "_macroscopic", None)
            if not macro_val:
                raise NotImplementedError(
                    f"Material {mat.id} ('{mat.name}') has no macroscopic MGXS dataset; "
                    "GPU backend currently supports macroscopic multi-group materials."
                )
            macros = [macro_val] if isinstance(macro_val, (str, openmc.Macroscopic)) else list(macro_val)
            density_scale = float(mat.density) if (mat.density is not None and mat.density_units == "macro") else 1.0
            mat_temp = float(mat.temperature) if mat.temperature is not None else target_temp

            # Sum contributions if multiple macroscopics are assigned
            smat_acc = np.zeros((n_groups, n_groups), dtype=np.float64)
            smat_p0_acc = np.zeros((n_groups, n_groups), dtype=np.float64)
            chi_acc = np.zeros((n_groups, n_groups), dtype=np.float64)
            has_fiss = False

            for macro in macros:
                mname = macro.name if hasattr(macro, "name") else str(macro)
                ckey = (mname, mat_temp)
                cached = macro_cache.get(ckey)
                if cached is None:
                    if mname not in fh:
                        raise KeyError(f"Macroscopic dataset '{mname}' not found in {mgxs_path}")
                    mg = fh[mname]
                    order = int(mg.attrs.get("order", 0))
                    sfmt = mg.attrs.get("scatter_format", b"legendre")
                    if isinstance(sfmt, bytes):
                        sfmt = sfmt.decode()
                    sfmt = sfmt.strip().lower()
                    rep = mg.attrs.get("representation", b"isotropic")
                    if isinstance(rep, bytes):
                        rep = rep.decode()
                    if rep.strip().lower() != "isotropic":
                        raise NotImplementedError(
                            f"Angle-dependent MGXS representation '{rep}' is not yet supported on GPU."
                        )

                    tg = _select_temp_group(mg, mat_temp)
                    c_tot = np.asarray(tg["total"][()], dtype=np.float64)
                    c_abs = np.asarray(tg["absorption"][()], dtype=np.float64)
                    c_smat, c_mmat = _decode_scatter_p0(tg, n_groups, order, sfmt)
                    c_smat_p0 = c_smat / c_mmat

                    c_has_fiss = bool(mg.attrs.get("fissionable", False)) or "nu-fission" in tg
                    c_fiss = np.zeros(n_groups, dtype=np.float64)
                    c_nf_row = np.zeros(n_groups, dtype=np.float64)
                    c_chi_mat = np.zeros((n_groups, n_groups), dtype=np.float64)
                    if c_has_fiss:
                        if "fission" in tg:
                            c_fiss = np.asarray(tg["fission"][()], dtype=np.float64)
                        nf = np.asarray(tg["nu-fission"][()], dtype=np.float64)
                        if nf.ndim == 2:
                            c_nf_row = nf.sum(axis=1)
                            c_chi_mat = nf
                        else:
                            c_nf_row = nf
                            if "chi" in tg:
                                chi_vec = np.asarray(tg["chi"][()], dtype=np.float64)
                            elif "chi-prompt" in tg:
                                chi_vec = np.asarray(tg["chi-prompt"][()], dtype=np.float64)
                            else:
                                raise ValueError(f"Fissionable dataset '{mname}' has no chi vector.")
                            if chi_vec.ndim == 1:
                                c_chi_mat = nf[:, None] * chi_vec[None, :]
                            else:
                                c_chi_mat = nf[:, None] * chi_vec
                    cached = (c_tot, c_abs, c_smat, c_smat_p0, c_has_fiss, c_fiss, c_nf_row, c_chi_mat)
                    macro_cache[ckey] = cached

                c_tot, c_abs, c_smat, c_smat_p0, c_has_fiss, c_fiss, c_nf_row, c_chi_mat = cached
                xs_total[mi] += density_scale * c_tot
                xs_abs[mi] += density_scale * c_abs
                smat_acc += density_scale * c_smat
                smat_p0_acc += density_scale * c_smat_p0
                if c_has_fiss:
                    has_fiss = True
                    xs_fiss[mi] += density_scale * c_fiss
                    xs_nufiss[mi] += density_scale * c_nf_row
                    chi_acc += density_scale * c_chi_mat

            # Normalize scatter rows (matches OpenMC ScattData::base_init)
            for gin in range(n_groups):
                row_nu = smat_acc[gin]
                row_sc = smat_p0_acc[gin]
                norm_nu = float(row_nu.sum())
                norm_sc = float(row_sc.sum())
                xs_scatt[mi, gin] = norm_sc
                if norm_nu > 0.0:
                    xs_wmult[mi, gin] = norm_nu / norm_sc if norm_sc > 0.0 else 1.0
                    probs = row_nu / norm_nu
                    cdf = np.cumsum(probs)
                    cdf[-1] = 1.0
                    xs_scatt_cdf[mi, gin] = cdf
                else:
                    xs_wmult[mi, gin] = 1.0
                    xs_scatt_cdf[mi, gin, gin:] = 1.0

            # Normalize fission chi rows
            if has_fiss and float(xs_nufiss[mi].sum()) > 0.0:
                xs_fissionable[mi] = 1
                for gin in range(n_groups):
                    crow = chi_acc[gin]
                    csum = float(crow.sum())
                    if csum > 0.0:
                        cdf = np.cumsum(crow / csum)
                        cdf[-1] = 1.0
                        xs_chi_cdf[mi, gin] = cdf
                    else:
                        xs_chi_cdf[mi, gin, :] = 1.0

    def _tf(arr):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=float_dtype, device=device)

    def _tf64(arr):
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float64, device=device)

    xs_inv_total = np.where(xs_total > 0.0, 1.0 / np.where(xs_total > 0.0, xs_total, 1.0), 0.0)
    xs_kcol_ratio = np.where(xs_total > 0.0, xs_nufiss / np.where(xs_total > 0.0, xs_total, 1.0), 0.0)
    xs_kabs_ratio = np.where(xs_abs > 0.0, xs_nufiss / np.where(xs_abs > 0.0, xs_abs, 1.0), 0.0)
    xs_abs_prob = np.where(xs_total > 0.0, xs_abs / np.where(xs_total > 0.0, xs_total, 1.0), 0.0)

    return CompiledMGXS(
        n_materials=n_mats,
        n_groups=n_groups,
        material_id_to_idx=material_id_to_idx,
        group_edges_asc=group_edges_asc,
        energy_bin_avg=energy_bin_avg,
        xs_total=_tf(xs_total),
        xs_absorption=_tf(xs_abs),
        xs_fission=_tf(xs_fiss),
        xs_nu_fission=_tf(xs_nufiss),
        xs_scatter=_tf(xs_scatt),
        xs_weight_mult=_tf(xs_wmult),
        xs_fissionable=torch.as_tensor(xs_fissionable, dtype=torch.int32, device=device),
        xs_scatter_cdf=_tf(xs_scatt_cdf),
        xs_chi_cdf=_tf(xs_chi_cdf),
        xs_inv_total=_tf(xs_inv_total),
        xs_inv_total64=_tf64(xs_inv_total),
        xs_kcol_ratio=_tf64(xs_kcol_ratio),
        xs_kabs_ratio=_tf64(xs_kabs_ratio),
        xs_abs_prob=_tf64(xs_abs_prob),
    )
