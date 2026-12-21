"""Compile OpenMC Continuous-Energy (CE) HDF5 nuclear data into flat GPU FP64 tensors."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import torch

import openmc

# Log-energy hash table resolution per nuclide (matches OpenMC Unionized/Log-Grid concept)
N_HASH = 4096

# Function1D types
FUNC_POLY = 0
FUNC_TAB1D = 1

# ENDF interpolation codes
INTERP_HIST = 1
INTERP_LIN_LIN = 2
INTERP_LIN_LOG = 3
INTERP_LOG_LIN = 4
INTERP_LOG_LOG = 5

# Secondary product distribution types
DIST_UNCORR = 0
DIST_KALBACH_MANN = 1
DIST_CORRELATED = 2
DIST_NBODY = 3

# Uncorrelated energy distribution types
EDIST_NONE = 0
EDIST_LEVEL = 1
EDIST_CONTINUOUS = 2
EDIST_MAXWELL = 3
EDIST_EVAPORATION = 4
EDIST_WATT = 5

# S(alpha, beta) elastic scattering types
SAB_EL_NONE = 0
SAB_EL_COHERENT = 1
SAB_EL_INCOHERENT = 2

# Boltzmann constant in eV/K (matches OpenMC K_BOLTZMANN = 8.617333262e-5)
K_BOLTZMANN_EV_K = 8.617333262e-5


def is_fission_mt(mt: int) -> bool:
    """Match OpenMC src/endf.cpp is_fission(mt)."""
    return mt in (18, 19, 20, 21, 38)


def is_disappearance_mt(mt: int) -> bool:
    """Match OpenMC src/endf.cpp is_disappearance(mt)."""
    return (
        (101 <= mt <= 117)
        or (600 <= mt <= 849)
        or mt in (155, 182, 191, 192, 193, 197)
    )


def is_inelastic_scatter_mt(mt: int) -> bool:
    """Match OpenMC src/endf.cpp is_inelastic_scatter(mt)."""
    if 5 <= mt < 100 and mt != 27 and not is_fission_mt(mt):
        return True
    if 100 <= mt <= 200 and not is_disappearance_mt(mt):
        return True
    if 875 <= mt <= 891:
        return True
    return False


def _resolve_cross_sections_xml(model: openmc.Model) -> Path:
    """Locate cross_sections.xml via model, openmc.config, or OPENMC_CROSS_SECTIONS."""
    candidates: list[Path] = []
    mat_cs = getattr(model.materials, "cross_sections", None)
    if mat_cs:
        candidates.append(Path(mat_cs))
    cfg_cs = openmc.config.get("cross_sections")
    if cfg_cs:
        candidates.append(Path(cfg_cs))
    env_cs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if env_cs:
        candidates.append(Path(env_cs))

    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not locate cross_sections.xml. Set the OPENMC_CROSS_SECTIONS "
        "environment variable or model.materials.cross_sections."
    )


def _parse_cross_sections_xml(xml_path: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Parse cross_sections.xml into (neutron_nuclide_paths, thermal_sab_paths)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    base_dir = xml_path.parent
    dir_elem = root.find("directory")
    if dir_elem is not None and dir_elem.text:
        d = Path(dir_elem.text.strip())
        base_dir = d if d.is_absolute() else (xml_path.parent / d)

    neutron_map: dict[str, Path] = {}
    thermal_map: dict[str, Path] = {}
    for lib in root.findall("library"):
        ltype = lib.attrib.get("type", "")
        rel_path = lib.attrib.get("path", "")
        mats = lib.attrib.get("materials", "").split()
        if not rel_path or not mats:
            continue
        p = Path(rel_path)
        full_p = p if p.is_absolute() else (base_dir / p)
        if ltype == "neutron":
            for m in mats:
                neutron_map.setdefault(m, full_p)
        elif ltype == "thermal":
            for m in mats:
                thermal_map.setdefault(m, full_p)
    return neutron_map, thermal_map


def _select_temperature_key(kts_group: h5py.Group, target_temp_K: float) -> tuple[str, float]:
    """Select the HDF5 temperature dataset key closest to target_temp_K."""
    kts = {k: float(kts_group[k][()]) for k in kts_group.keys()}
    return _pick_closest_tkey(kts, target_temp_K)


def _probe_h5_kts(h5_path: Path) -> dict[str, float]:
    """Read available {tkey: kT_eV} mapping from an HDF5 nuclide or S(a,b) file."""
    with h5py.File(h5_path, "r") as f:
        root_key = list(f.keys())[0]
        kts_group = f[root_key]["kTs"]
        return {k: float(kts_group[k][()]) for k in kts_group.keys()}


def _pick_closest_tkey(kts: dict[str, float], target_temp_K: float) -> tuple[str, float]:
    """Select the (tkey, kT_eV) closest to target_temp_K from a pre-probed kTs dict."""
    target_kT = target_temp_K * K_BOLTZMANN_EV_K
    best_key = None
    best_kT = 0.025301
    best_diff = float("inf")
    for k, val in kts.items():
        diff = abs(val - target_kT)
        if diff < best_diff:
            best_diff = diff
            best_key = k
            best_kT = val
    if best_key is None:
        raise ValueError("No temperature datasets found in HDF5 kTs group.")
    return best_key, best_kT


def _eval_tab1d_np(x_arr: np.ndarray, y_arr: np.ndarray, interp: int, x: np.ndarray) -> np.ndarray:
    """Evaluate a 1D tabulated function on numpy array x (matching OpenMC Tabulated1D)."""
    n = len(x_arr)
    if n == 0:
        return np.zeros_like(x, dtype=np.float64)
    if n == 1:
        return np.full_like(x, float(y_arr[0]), dtype=np.float64)
    x_clamped = np.clip(x, x_arr[0], x_arr[-1])
    idx = np.searchsorted(x_arr, x_clamped, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    x0 = x_arr[idx]
    x1 = x_arr[idx + 1]
    y0 = y_arr[idx]
    y1 = y_arr[idx + 1]
    if interp == INTERP_HIST:
        out = y0.copy()
    elif interp == INTERP_LIN_LOG:
        denom = np.where(x1 > x0, np.log(np.maximum(x1, 1e-300) / np.maximum(x0, 1e-300)), 1.0)
        r = np.log(np.maximum(x_clamped, 1e-300) / np.maximum(x0, 1e-300)) / denom
        out = y0 + r * (y1 - y0)
    elif interp == INTERP_LOG_LIN:
        denom = np.where(x1 > x0, x1 - x0, 1.0)
        r = (x_clamped - x0) / denom
        out = np.where((y0 > 0) & (y1 > 0), y0 * np.exp(r * np.log(np.maximum(y1, 1e-300) / np.maximum(y0, 1e-300))), y0 + r * (y1 - y0))
    elif interp == INTERP_LOG_LOG:
        denom = np.where(x1 > x0, np.log(np.maximum(x1, 1e-300) / np.maximum(x0, 1e-300)), 1.0)
        r = np.log(np.maximum(x_clamped, 1e-300) / np.maximum(x0, 1e-300)) / denom
        out = np.where((y0 > 0) & (y1 > 0), y0 * np.exp(r * np.log(np.maximum(y1, 1e-300) / np.maximum(y0, 1e-300))), y0 + r * (y1 - y0))
    else:
        denom = np.where(x1 > x0, x1 - x0, 1.0)
        r = (x_clamped - x0) / denom
        out = y0 + r * (y1 - y0)
    out = np.where(x <= x_arr[0], y_arr[0], out)
    out = np.where(x >= x_arr[-1], y_arr[-1], out)
    return out


def _eval_h5_func1d_np(dset: h5py.Dataset, x: np.ndarray) -> np.ndarray:
    """Evaluate an HDF5 Function1D (Polynomial or Tabulated1D) on numpy array x."""
    ftype = dset.attrs.get("type", b"Tabulated1D")
    if isinstance(ftype, bytes):
        ftype = ftype.decode("ascii")
    data = np.asarray(dset[()], dtype=np.float64)
    if ftype == "Polynomial":
        # Horner's method: c[0] + c[1]*x + c[2]*x^2 + ...
        out = np.zeros_like(x, dtype=np.float64)
        for c in reversed(data.ravel()):
            out = out * x + float(c)
        return out
    elif ftype == "Tabulated1D":
        x_arr = data[0]
        y_arr = data[1]
        interps = np.asarray(dset.attrs.get("interpolation", [2]), dtype=np.int32).ravel()
        bpts = np.asarray(dset.attrs.get("breakpoints", [len(x_arr)]), dtype=np.int32).ravel()
        if len(interps) == 1:
            return _eval_tab1d_np(x_arr, y_arr, int(interps[0]), x)
        # Piecewise regions
        out = np.empty_like(x, dtype=np.float64)
        start = 0
        for reg_i, bp in enumerate(bpts):
            end = min(int(bp), len(x_arr))
            if reg_i == 0:
                mask = x <= x_arr[end - 1]
            elif reg_i == len(bpts) - 1:
                mask = x >= x_arr[start]
            else:
                mask = (x >= x_arr[start]) & (x <= x_arr[end - 1])
            if np.any(mask):
                out[mask] = _eval_tab1d_np(x_arr[start:end], y_arr[start:end], int(interps[reg_i]), x[mask])
            start = max(0, end - 1)
        return out
    else:
        raise NotImplementedError(f"Unsupported Function1D type '{ftype}' in HDF5 nuclear data.")


class _CEBuilder:
    """Accumulates flattened CPU lists before packing into contiguous GPU FP64/INT32 tensors."""

    def __init__(self) -> None:
        # Function1D pool (Polynomial or Tabulated1D)
        self.func_type: list[int] = []
        self.func_interp: list[int] = []
        self.func_start: list[int] = []
        self.func_count: list[int] = []
        self.func_x: list[float] = []  # for Polynomial: unused (0.0); for Tabulated1D: x
        self.func_y: list[float] = []  # for Polynomial: coeff; for Tabulated1D: y

        # AngleDistribution pool (tabulated mu(E_in))
        self.ang_e_start: list[int] = []
        self.ang_e_count: list[int] = []
        self.ang_e: list[float] = []
        self.ang_tab_start: list[int] = []
        self.ang_tab_count: list[int] = []
        self.ang_tab_interp: list[int] = []
        self.ang_mu_x: list[float] = []
        self.ang_mu_p: list[float] = []
        self.ang_mu_c: list[float] = []

        # Uncorrelated EnergyDistribution pool
        self.edist_type: list[int] = []
        self.edist_p0: list[float] = []  # LEVEL: threshold; MAXWELL/EVAP/WATT: u
        self.edist_p1: list[float] = []  # LEVEL: mass_ratio
        self.edist_f0: list[int] = []    # MAXWELL/EVAP: theta func; WATT: a func
        self.edist_f1: list[int] = []    # WATT: b func
        self.edist_ct_idx: list[int] = []  # CONTINUOUS: index into CT pool

        # ContinuousTabular pool
        self.ct_e_start: list[int] = []
        self.ct_e_count: list[int] = []
        self.ct_hist_e: list[int] = []
        self.ct_e: list[float] = []
        self.ct_tab_start: list[int] = []
        self.ct_tab_count: list[int] = []
        self.ct_tab_interp: list[int] = []
        self.ct_tab_ndisc: list[int] = []
        self.ct_eout: list[float] = []
        self.ct_p: list[float] = []
        self.ct_c: list[float] = []

        # KalbachMann pool
        self.km_e_start: list[int] = []
        self.km_e_count: list[int] = []
        self.km_hist_e: list[int] = []
        self.km_e: list[float] = []
        self.km_tab_start: list[int] = []
        self.km_tab_count: list[int] = []
        self.km_tab_interp: list[int] = []
        self.km_tab_ndisc: list[int] = []
        self.km_eout: list[float] = []
        self.km_p: list[float] = []
        self.km_c: list[float] = []
        self.km_r: list[float] = []
        self.km_a: list[float] = []

        # CorrelatedAngleEnergy pool
        self.corr_e_start: list[int] = []
        self.corr_e_count: list[int] = []
        self.corr_hist_e: list[int] = []
        self.corr_e: list[float] = []
        self.corr_tab_start: list[int] = []
        self.corr_tab_count: list[int] = []
        self.corr_tab_interp: list[int] = []
        self.corr_tab_ndisc: list[int] = []
        self.corr_eout: list[float] = []
        self.corr_p: list[float] = []
        self.corr_c: list[float] = []
        self.corr_mu_start: list[int] = []
        self.corr_mu_count: list[int] = []
        self.corr_mu_interp: list[int] = []
        self.corr_mu_x: list[float] = []
        self.corr_mu_p: list[float] = []
        self.corr_mu_c: list[float] = []

        # NBodyPhaseSpace pool
        self.nbody_n: list[int] = []
        self.nbody_mass_ratio: list[float] = []
        self.nbody_A: list[float] = []
        self.nbody_Q: list[float] = []

        # ProductDistribution pool (per distribution_k inside a product)
        self.pdist_app_func: list[int] = []
        self.pdist_type: list[int] = []
        self.pdist_idx: list[int] = []       # KM / CORR / NBODY index, or angle_idx for UNCORR
        self.pdist_edist_idx: list[int] = [] # energy_idx for UNCORR (-1 if none)

        # ReactionProduct pool
        self.prod_yield_func: list[int] = []
        self.prod_yield_const: list[float] = []
        self.prod_is_delayed: list[int] = []
        self.prod_dist_start: list[int] = []
        self.prod_dist_count: list[int] = []

        # Reaction pool (non-redundant inelastic + fission reactions)
        self.rx_mt: list[int] = []
        self.rx_cm: list[int] = []
        self.rx_q: list[float] = []
        self.rx_thresh_idx: list[int] = []
        self.rx_xs_start: list[int] = []
        self.rx_xs_count: list[int] = []
        self.rx_prod_start: list[int] = []
        self.rx_prod_count: list[int] = []
        self.rx_xs_data: list[float] = []

        # S(alpha, beta) thermal scattering pool (discrete + continuous incoherent_inelastic)
        self.sab_e_max: list[float] = []
        self.sab_awr: list[float] = []
        self.sab_e_start: list[int] = []
        self.sab_e_count: list[int] = []
        self.sab_n_eout: list[int] = []
        self.sab_n_mu: list[int] = []
        self.sab_skewed: list[int] = []
        self.sab_eout_offset: list[int] = []
        self.sab_mu_offset: list[int] = []
        self.sab_cont_idx: list[int] = []  # -1 if discrete, >=0 index into sab_c_*
        self.sab_e_in: list[float] = []
        self.sab_xs: list[float] = []
        self.sab_e_out: list[float] = []
        self.sab_mu_out: list[float] = []

        # Continuous S(alpha, beta) pool (incoherent_inelastic, matches IncoherentInelasticAE)
        self.sab_c_e_start: list[int] = []
        self.sab_c_e_count: list[int] = []
        self.sab_c_e_in: list[float] = []
        self.sab_c_tab_start: list[int] = []
        self.sab_c_tab_count: list[int] = []
        self.sab_c_tab_mu_start: list[int] = []
        self.sab_c_tab_nmu: list[int] = []
        self.sab_c_eout: list[float] = []
        self.sab_c_p: list[float] = []
        self.sab_c_c: list[float] = []
        self.sab_c_mu: list[float] = []

        # Elastic S(alpha, beta) pool (coherent Bragg edges + incoherent Debye-Waller)
        self.sab_el_type: list[int] = []
        self.sab_el_start: list[int] = []
        self.sab_el_count: list[int] = []
        self.sab_el_bound: list[float] = []
        self.sab_el_dw: list[float] = []
        self.sab_el_e: list[float] = []
        self.sab_el_s: list[float] = []

        # Unresolved Resonance Region (URR) probability tables pool
        self.urr_e_start: list[int] = []
        self.urr_e_count: list[int] = []
        self.urr_n_cdf: list[int] = []
        self.urr_interp: list[int] = []
        self.urr_mult_smooth: list[int] = []
        self.urr_e_min: list[float] = []
        self.urr_e_max: list[float] = []
        self.urr_tab_offset: list[int] = []
        self.urr_inel_thresh: list[int] = []
        self.urr_inel_start: list[int] = []
        self.urr_inel_count: list[int] = []
        self.urr_energy: list[float] = []
        self.urr_cdf: list[float] = []
        self.urr_el: list[float] = []
        self.urr_fiss: list[float] = []
        self.urr_ng: list[float] = []
        self.urr_inel_xs: list[float] = []

    def add_func1d_h5(self, dset: h5py.Dataset) -> tuple[int, float]:
        """Add HDF5 Function1D dataset. Returns (func_idx, const_val).

        If it is a degree-0 Polynomial (constant), returns (-1, c0) for a fast path.
        """
        ftype = dset.attrs.get("type", b"Tabulated1D")
        if isinstance(ftype, bytes):
            ftype = ftype.decode("ascii")
        data = np.asarray(dset[()], dtype=np.float64)
        if ftype == "Polynomial":
            coeffs = data.ravel()
            if len(coeffs) == 1:
                return -1, float(coeffs[0])
            idx = len(self.func_type)
            self.func_type.append(FUNC_POLY)
            self.func_interp.append(INTERP_LIN_LIN)
            self.func_start.append(len(self.func_y))
            self.func_count.append(len(coeffs))
            for c in coeffs:
                self.func_x.append(0.0)
                self.func_y.append(float(c))
            return idx, 0.0
        elif ftype == "Tabulated1D":
            xs = data[0]
            ys = data[1]
            # Fast-path constant Tabulated1D (common for applicability = [1.0, 1.0])
            if len(ys) >= 1 and np.all(ys == ys[0]):
                return -1, float(ys[0])
            interps = np.asarray(dset.attrs.get("interpolation", [2]), dtype=np.int32).ravel()
            # Use first region interpolation (most common); if multi-region with mixed interp,
            # resample onto lin-lin or keep primary interp.
            interp_code = int(interps[0]) if len(interps) > 0 else INTERP_LIN_LIN
            idx = len(self.func_type)
            self.func_type.append(FUNC_TAB1D)
            self.func_interp.append(interp_code)
            self.func_start.append(len(self.func_x))
            self.func_count.append(len(xs))
            self.func_x.extend(xs.tolist())
            self.func_y.extend(ys.tolist())
            return idx, 0.0
        else:
            raise NotImplementedError(f"Unsupported Function1D type '{ftype}'.")

    def add_angle_dist_h5(self, grp: h5py.Group) -> int:
        """Add HDF5 AngleDistribution group -> index into angle pool."""
        energies = np.asarray(grp["energy"][()], dtype=np.float64)
        mu_ds = grp["mu"]
        mu_data = np.asarray(mu_ds[()], dtype=np.float64)  # shape (3, total_pts)
        offsets = np.asarray(mu_ds.attrs["offsets"], dtype=np.int32)
        interps = np.asarray(mu_ds.attrs["interpolation"], dtype=np.int32)

        idx = len(self.ang_e_start)
        self.ang_e_start.append(len(self.ang_e))
        self.ang_e_count.append(len(energies))

        n_e = len(energies)
        total_pts = mu_data.shape[1]
        base_mu = len(self.ang_mu_x)

        self.ang_e.extend(energies.tolist())
        for i in range(n_e):
            o0 = int(offsets[i])
            o1 = int(offsets[i + 1]) if (i + 1 < n_e) else total_pts
            self.ang_tab_start.append(base_mu + o0)
            self.ang_tab_count.append(o1 - o0)
            interp_i = int(interps[i])
            self.ang_tab_interp.append(INTERP_HIST if interp_i <= 1 else INTERP_LIN_LIN)

        self.ang_mu_x.extend(mu_data[0].tolist())
        self.ang_mu_p.extend(mu_data[1].tolist())
        self.ang_mu_c.extend(mu_data[2].tolist())
        return idx

    def add_energy_dist_h5(self, grp: h5py.Group) -> int:
        """Add HDF5 uncorrelated EnergyDistribution group -> index into edist pool."""
        etype = grp.attrs.get("type", b"")
        if isinstance(etype, bytes):
            etype = etype.decode("ascii")

        idx = len(self.edist_type)
        if etype == "level":
            self.edist_type.append(EDIST_LEVEL)
            self.edist_p0.append(float(grp.attrs["threshold"]))
            self.edist_p1.append(float(grp.attrs["mass_ratio"]))
            self.edist_f0.append(-1)
            self.edist_f1.append(-1)
            self.edist_ct_idx.append(-1)
        elif etype == "continuous":
            ct_idx = self._add_continuous_tabular_h5(grp)
            self.edist_type.append(EDIST_CONTINUOUS)
            self.edist_p0.append(0.0)
            self.edist_p1.append(0.0)
            self.edist_f0.append(-1)
            self.edist_f1.append(-1)
            self.edist_ct_idx.append(ct_idx)
        elif etype == "maxwell":
            f_th, c_th = self.add_func1d_h5(grp["theta"])
            self.edist_type.append(EDIST_MAXWELL)
            self.edist_p0.append(float(grp.attrs["u"]))
            self.edist_p1.append(c_th)
            self.edist_f0.append(f_th)
            self.edist_f1.append(-1)
            self.edist_ct_idx.append(-1)
        elif etype == "evaporation":
            f_th, c_th = self.add_func1d_h5(grp["theta"])
            self.edist_type.append(EDIST_EVAPORATION)
            self.edist_p0.append(float(grp.attrs["u"]))
            self.edist_p1.append(c_th)
            self.edist_f0.append(f_th)
            self.edist_f1.append(-1)
            self.edist_ct_idx.append(-1)
        elif etype == "watt":
            f_a, c_a = self.add_func1d_h5(grp["a"])
            f_b, c_b = self.add_func1d_h5(grp["b"])
            # Pack constant fallback into p1 if f_a == -1 (rare; usually tabulated)
            if f_a == -1:
                f_a = self._add_const_func1d(c_a)
            if f_b == -1:
                f_b = self._add_const_func1d(c_b)
            self.edist_type.append(EDIST_WATT)
            self.edist_p0.append(float(grp.attrs["u"]))
            self.edist_p1.append(0.0)
            self.edist_f0.append(f_a)
            self.edist_f1.append(f_b)
            self.edist_ct_idx.append(-1)
        else:
            raise NotImplementedError(f"Unsupported uncorrelated energy distribution type '{etype}'.")
        return idx

    def _add_const_func1d(self, val: float) -> int:
        idx = len(self.func_type)
        self.func_type.append(FUNC_POLY)
        self.func_interp.append(INTERP_LIN_LIN)
        self.func_start.append(len(self.func_y))
        self.func_count.append(1)
        self.func_x.append(0.0)
        self.func_y.append(float(val))
        return idx

    def _add_continuous_tabular_h5(self, grp: h5py.Group) -> int:
        e_ds = grp["energy"]
        energies = np.asarray(e_ds[()], dtype=np.float64)
        e_interp_attr = np.asarray(e_ds.attrs["interpolation"], dtype=np.int32)
        hist_e = 1 if (e_interp_attr.shape[1] == 1 and int(e_interp_attr[1, 0]) == 1) else 0

        d_ds = grp["distribution"]
        d_data = np.asarray(d_ds[()], dtype=np.float64)  # (3, N)
        offsets = np.asarray(d_ds.attrs["offsets"], dtype=np.int32)
        interps = np.asarray(d_ds.attrs["interpolation"], dtype=np.int32)
        ndiscs = np.asarray(d_ds.attrs["n_discrete_lines"], dtype=np.int32)

        idx = len(self.ct_e_start)
        self.ct_e_start.append(len(self.ct_e))
        self.ct_e_count.append(len(energies))
        self.ct_hist_e.append(hist_e)

        n_e = len(energies)
        total_pts = d_data.shape[1]
        base = len(self.ct_eout)
        self.ct_e.extend(energies.tolist())
        for i in range(n_e):
            o0 = int(offsets[i])
            o1 = int(offsets[i + 1]) if (i + 1 < n_e) else total_pts
            self.ct_tab_start.append(base + o0)
            self.ct_tab_count.append(o1 - o0)
            self.ct_tab_interp.append(INTERP_HIST if int(interps[i]) <= 1 else INTERP_LIN_LIN)
            self.ct_tab_ndisc.append(int(ndiscs[i]))

        self.ct_eout.extend(d_data[0].tolist())
        self.ct_p.extend(d_data[1].tolist())
        self.ct_c.extend(d_data[2].tolist())
        return idx

    def add_kalbach_mann_h5(self, grp: h5py.Group) -> int:
        e_ds = grp["energy"]
        energies = np.asarray(e_ds[()], dtype=np.float64)
        e_interp_attr = np.asarray(e_ds.attrs["interpolation"], dtype=np.int32)
        hist_e = 1 if (e_interp_attr.shape[1] == 1 and int(e_interp_attr[1, 0]) == 1) else 0

        d_ds = grp["distribution"]
        d_data = np.asarray(d_ds[()], dtype=np.float64)  # (5, N)
        offsets = np.asarray(d_ds.attrs["offsets"], dtype=np.int32)
        interps = np.asarray(d_ds.attrs["interpolation"], dtype=np.int32)
        ndiscs = np.asarray(d_ds.attrs["n_discrete_lines"], dtype=np.int32)

        idx = len(self.km_e_start)
        self.km_e_start.append(len(self.km_e))
        self.km_e_count.append(len(energies))
        self.km_hist_e.append(hist_e)

        n_e = len(energies)
        total_pts = d_data.shape[1]
        base = len(self.km_eout)
        self.km_e.extend(energies.tolist())
        for i in range(n_e):
            o0 = int(offsets[i])
            o1 = int(offsets[i + 1]) if (i + 1 < n_e) else total_pts
            self.km_tab_start.append(base + o0)
            self.km_tab_count.append(o1 - o0)
            self.km_tab_interp.append(INTERP_HIST if int(interps[i]) <= 1 else INTERP_LIN_LIN)
            self.km_tab_ndisc.append(int(ndiscs[i]))

        self.km_eout.extend(d_data[0].tolist())
        self.km_p.extend(d_data[1].tolist())
        self.km_c.extend(d_data[2].tolist())
        self.km_r.extend(d_data[3].tolist())
        self.km_a.extend(d_data[4].tolist())
        return idx

    def add_correlated_h5(self, grp: h5py.Group) -> int:
        e_ds = grp["energy"]
        energies = np.asarray(e_ds[()], dtype=np.float64)
        e_interp_attr = np.asarray(e_ds.attrs["interpolation"], dtype=np.int32)
        hist_e = 1 if (e_interp_attr.shape[1] == 1 and int(e_interp_attr[1, 0]) == 1) else 0

        eo_ds = grp["energy_out"]
        eo_data = np.asarray(eo_ds[()], dtype=np.float64)  # (5, N_eout)
        offsets = np.asarray(eo_ds.attrs["offsets"], dtype=np.int32)
        interps = np.asarray(eo_ds.attrs["interpolation"], dtype=np.int32)
        ndiscs = np.asarray(eo_ds.attrs["n_discrete_lines"], dtype=np.int32)

        mu_data = np.asarray(grp["mu"][()], dtype=np.float64)  # (3, N_mu)

        idx = len(self.corr_e_start)
        self.corr_e_start.append(len(self.corr_e))
        self.corr_e_count.append(len(energies))
        self.corr_hist_e.append(hist_e)

        n_e = len(energies)
        n_eo = eo_data.shape[1]
        n_mu = mu_data.shape[1]
        base_eo = len(self.corr_eout)
        base_mu = len(self.corr_mu_x)

        self.corr_e.extend(energies.tolist())
        for i in range(n_e):
            o0 = int(offsets[i])
            o1 = int(offsets[i + 1]) if (i + 1 < n_e) else n_eo
            self.corr_tab_start.append(base_eo + o0)
            self.corr_tab_count.append(o1 - o0)
            self.corr_tab_interp.append(INTERP_HIST if int(interps[i]) <= 1 else INTERP_LIN_LIN)
            self.corr_tab_ndisc.append(int(ndiscs[i]))

        self.corr_eout.extend(eo_data[0].tolist())
        self.corr_p.extend(eo_data[1].tolist())
        self.corr_c.extend(eo_data[2].tolist())

        # Per outgoing-energy angle distribution slice (rows 3=interp, 4=offset into mu)
        for k in range(n_eo):
            im = int(round(float(eo_data[3, k])))
            om0 = int(round(float(eo_data[4, k])))
            om1 = int(round(float(eo_data[4, k + 1]))) if (k + 1 < n_eo) else n_mu
            self.corr_mu_start.append(base_mu + om0)
            self.corr_mu_count.append(max(1, om1 - om0))
            self.corr_mu_interp.append(INTERP_HIST if im <= 1 else INTERP_LIN_LIN)

        self.corr_mu_x.extend(mu_data[0].tolist())
        self.corr_mu_p.extend(mu_data[1].tolist())
        self.corr_mu_c.extend(mu_data[2].tolist())
        return idx

    def add_nbody_h5(self, grp: h5py.Group) -> int:
        idx = len(self.nbody_n)
        self.nbody_n.append(int(grp.attrs["n_particles"]))
        self.nbody_mass_ratio.append(float(grp.attrs["total_mass"]))
        self.nbody_A.append(float(grp.attrs["atomic_weight_ratio"]))
        self.nbody_Q.append(float(grp.attrs["q_value"]))
        return idx

    def add_product_h5(self, pgrp: h5py.Group) -> int:
        """Add a neutron ReactionProduct group -> index into product pool."""
        y_f, y_c = self.add_func1d_h5(pgrp["yield"])
        em = pgrp.attrs.get("emission_mode", b"prompt")
        if isinstance(em, bytes):
            em = em.decode("ascii")
        is_delayed = 1 if em == "delayed" else 0

        dist_keys = sorted(
            (k for k in pgrp.keys() if k.startswith("distribution_")),
            key=lambda s: int(s.split("_")[1]),
        )
        d_start = len(self.pdist_type)
        for dk in dist_keys:
            dgrp = pgrp[dk]
            dtype_str = dgrp.attrs.get("type", b"uncorrelated")
            if isinstance(dtype_str, bytes):
                dtype_str = dtype_str.decode("ascii")

            if "applicability" in dgrp and len(dist_keys) > 1:
                app_f, app_c = self.add_func1d_h5(dgrp["applicability"])
                if app_f == -1 and app_c != 1.0:
                    app_f = self._add_const_func1d(app_c)
            else:
                app_f = -1  # always 1.0

            if dtype_str == "uncorrelated":
                ang_idx = self.add_angle_dist_h5(dgrp["angle"]) if "angle" in dgrp else -1
                ed_idx = self.add_energy_dist_h5(dgrp["energy"]) if "energy" in dgrp else -1
                self.pdist_app_func.append(app_f)
                self.pdist_type.append(DIST_UNCORR)
                self.pdist_idx.append(ang_idx)
                self.pdist_edist_idx.append(ed_idx)
            elif dtype_str == "kalbach-mann":
                km_idx = self.add_kalbach_mann_h5(dgrp)
                self.pdist_app_func.append(app_f)
                self.pdist_type.append(DIST_KALBACH_MANN)
                self.pdist_idx.append(km_idx)
                self.pdist_edist_idx.append(-1)
            elif dtype_str == "correlated":
                co_idx = self.add_correlated_h5(dgrp)
                self.pdist_app_func.append(app_f)
                self.pdist_type.append(DIST_CORRELATED)
                self.pdist_idx.append(co_idx)
                self.pdist_edist_idx.append(-1)
            elif dtype_str == "nbody":
                nb_idx = self.add_nbody_h5(dgrp)
                self.pdist_app_func.append(app_f)
                self.pdist_type.append(DIST_NBODY)
                self.pdist_idx.append(nb_idx)
                self.pdist_edist_idx.append(-1)
            else:
                raise NotImplementedError(f"Unsupported secondary distribution type '{dtype_str}'.")

        p_idx = len(self.prod_yield_func)
        self.prod_yield_func.append(y_f)
        self.prod_yield_const.append(y_c)
        self.prod_is_delayed.append(is_delayed)
        self.prod_dist_start.append(d_start)
        self.prod_dist_count.append(len(dist_keys))
        return p_idx

    def add_sab_h5(
        self,
        sab_path: Path,
        target_temp_K: float,
        tkey_override: str | None = None,
    ) -> tuple[int, list[str]]:
        """Add an S(alpha, beta) thermal scattering HDF5 file -> (sab_idx, target_nuclide_names)."""
        with h5py.File(sab_path, "r") as f:
            root_key = list(f.keys())[0]
            g = f[root_key]
            awr = float(g.attrs["atomic_weight_ratio"])
            e_max = float(g.attrs["energy_max"])
            nucs_raw = g.attrs["nuclides"]
            nuc_names = [
                n.decode("ascii") if isinstance(n, bytes) else str(n)
                for n in np.atleast_1d(nucs_raw)
            ]
            if tkey_override is not None:
                tkey = tkey_override
            else:
                tkey, _ = _select_temperature_key(g["kTs"], target_temp_K)
            tg = g[tkey]
            if "inelastic" not in tg:
                raise NotImplementedError(f"S(a,b) file {sab_path} missing inelastic group.")
            inel = tg["inelastic"]
            xs_data = np.asarray(inel["xs"][()], dtype=np.float64)  # (2, n_e)
            dist = inel["distribution"]
            dtype_str = dist.attrs.get("type", b"")
            if isinstance(dtype_str, bytes):
                dtype_str = dtype_str.decode("ascii")

            idx = len(self.sab_e_max)
            n_e = xs_data.shape[1]
            self.sab_e_max.append(e_max)
            self.sab_awr.append(awr)
            self.sab_e_start.append(len(self.sab_e_in))
            self.sab_e_count.append(n_e)
            self.sab_e_in.extend(xs_data[0].tolist())
            self.sab_xs.extend(xs_data[1].tolist())

            if dtype_str == "incoherent_inelastic_discrete":
                e_out = np.asarray(dist["energy_out"][()], dtype=np.float64)  # (n_e, n_eout)
                mu_out = np.asarray(dist["mu_out"][()], dtype=np.float64)     # (n_e, n_eout, n_mu)
                skewed = 1 if bool(dist["skewed"][()]) else 0
                n_eout = e_out.shape[1]
                n_mu = mu_out.shape[2]
                self.sab_n_eout.append(n_eout)
                self.sab_n_mu.append(n_mu)
                self.sab_skewed.append(skewed)
                self.sab_eout_offset.append(len(self.sab_e_out))
                self.sab_mu_offset.append(len(self.sab_mu_out))
                self.sab_cont_idx.append(-1)
                self.sab_e_out.extend(e_out.ravel().tolist())
                self.sab_mu_out.extend(mu_out.ravel().tolist())
            elif dtype_str == "incoherent_inelastic":
                self.sab_n_eout.append(1)
                self.sab_n_mu.append(1)
                self.sab_skewed.append(0)
                self.sab_eout_offset.append(0)
                self.sab_mu_offset.append(0)

                d_e = np.asarray(dist["energy"][()], dtype=np.float64)
                eo_ds = dist["energy_out"]
                eo_data = np.asarray(eo_ds[()], dtype=np.float64)  # (5, n_eo)
                offsets = np.asarray(eo_ds.attrs["offsets"], dtype=np.int32)
                mu_data = np.asarray(dist["mu"][()], dtype=np.float64)  # (3, n_mu_tot)

                c_idx = len(self.sab_c_e_start)
                self.sab_cont_idx.append(c_idx)
                n_ce = len(d_e)
                n_eo = eo_data.shape[1]
                n_mu_tot = mu_data.shape[1]
                base_eo = len(self.sab_c_eout)
                base_mu = len(self.sab_c_mu)

                self.sab_c_e_start.append(len(self.sab_c_e_in))
                self.sab_c_e_count.append(n_ce)
                self.sab_c_e_in.extend(d_e.tolist())

                for i in range(n_ce):
                    o0 = int(offsets[i])
                    o1 = int(offsets[i + 1]) if (i + 1 < n_ce) else n_eo
                    m0 = int(round(float(eo_data[4, o0])))
                    m1 = int(round(float(eo_data[4, o0 + 1]))) if (o0 + 1 < n_eo) else n_mu_tot
                    n_mu_i = max(1, m1 - m0)
                    self.sab_c_tab_start.append(base_eo + o0)
                    self.sab_c_tab_count.append(o1 - o0)
                    self.sab_c_tab_mu_start.append(base_mu + m0)
                    self.sab_c_tab_nmu.append(n_mu_i)

                self.sab_c_eout.extend(eo_data[0].tolist())
                self.sab_c_p.extend(eo_data[1].tolist())
                self.sab_c_c.extend(eo_data[2].tolist())
                self.sab_c_mu.extend(mu_data[0].tolist())
            else:
                raise NotImplementedError(
                    f"S(a,b) distribution type '{dtype_str}' in {sab_path} is not yet supported."
                )

            if "elastic" in tg:
                el_grp = tg["elastic"]
                el_dist = el_grp["distribution"]
                el_dtype = el_dist.attrs.get("type", b"")
                if isinstance(el_dtype, bytes):
                    el_dtype = el_dtype.decode("ascii")
                if el_dtype == "coherent_elastic":
                    coh = np.asarray(el_grp["xs"][()], dtype=np.float64)
                    self.sab_el_type.append(SAB_EL_COHERENT)
                    self.sab_el_start.append(len(self.sab_el_e))
                    self.sab_el_count.append(int(coh.shape[1]))
                    self.sab_el_bound.append(0.0)
                    self.sab_el_dw.append(0.0)
                    self.sab_el_e.extend(coh[0].tolist())
                    self.sab_el_s.extend(coh[1].tolist())
                elif el_dtype == "incoherent_elastic":
                    inc = np.asarray(el_grp["xs"][()], dtype=np.float64).ravel()
                    self.sab_el_type.append(SAB_EL_INCOHERENT)
                    self.sab_el_start.append(0)
                    self.sab_el_count.append(0)
                    self.sab_el_bound.append(float(inc[0]))
                    self.sab_el_dw.append(float(inc[1]))
                else:
                    raise NotImplementedError(
                        f"S(a,b) elastic distribution type '{el_dtype}' in {sab_path} is not yet supported."
                    )
            else:
                self.sab_el_type.append(SAB_EL_NONE)
                self.sab_el_start.append(0)
                self.sab_el_count.append(0)
                self.sab_el_bound.append(0.0)
                self.sab_el_dw.append(0.0)
            return idx, nuc_names


@dataclass
class CompiledCEXS:
    """GPU-resident flat FP64/INT32 representation of all CE nuclear data for a model."""

    n_materials: int
    n_nuclides: int
    n_sab: int
    material_id_to_idx: dict[int, int]
    nuclide_name_to_idx: dict[str, int]

    # Material composition CSR tables
    mat_nuc_start: torch.Tensor     # int32 [M]
    mat_nuc_count: torch.Tensor     # int32 [M]
    mat_is_fissionable: torch.Tensor  # int32 [M]
    mat_kT: torch.Tensor            # float64 [M] (material temperature kT in eV)
    mat_nuc_idx: torch.Tensor       # int32 [total_mat_nucs]
    mat_nuc_density: torch.Tensor   # float64 [total_mat_nucs] (atoms / b-cm)
    mat_nuc_sab_idx: torch.Tensor   # int32 [total_mat_nucs] (-1 if no S(a,b))
    mat_nuc_sab_frac: torch.Tensor  # float64 [total_mat_nucs]

    # Material-level unionized macroscopic XS tables (1-lookup fast path)
    mat_has_macro: torch.Tensor     # int32 [M]
    mat_e_start: torch.Tensor       # int32 [M]
    mat_e_count: torch.Tensor       # int32 [M]
    mat_log_e_min: torch.Tensor     # float64 [M]
    mat_inv_dlog_e: torch.Tensor    # float64 [M]
    mat_hash_table: torch.Tensor    # int32 [M * N_HASH]
    mat_urr_emin: torch.Tensor      # float64 [M]
    mat_urr_emax: torch.Tensor      # float64 [M]
    mat_urr_start: torch.Tensor     # int32 [M]
    mat_urr_count: torch.Tensor     # int32 [M]
    mat_urr_nuc_idx: torch.Tensor   # int32 [total_mat_urr_nucs]
    mat_urr_density: torch.Tensor   # float64 [total_mat_urr_nucs]
    mat_e_grid: torch.Tensor        # float64 [total_mat_E]
    mat_xs_total: torch.Tensor      # float64 [total_mat_E]
    mat_xs_absorption: torch.Tensor # float64 [total_mat_E]
    mat_xs_fission: torch.Tensor    # float64 [total_mat_E]
    mat_xs_nu_fission: torch.Tensor # float64 [total_mat_E]
    mat_xs_kappa_fission: torch.Tensor  # float64 [total_mat_E] or [1]
    mat_xs_hl_901: torch.Tensor     # float64 [total_mat_E] or [1]
    mat_xs_hl_kfiss: torch.Tensor   # float64 [total_mat_E] or [1]

    # Nuclide metadata & energy grids
    nuc_awr: torch.Tensor           # float64 [N]
    nuc_kT: torch.Tensor            # float64 [N]
    nuc_fissionable: torch.Tensor   # int32 [N]
    nuc_fiss_q: torch.Tensor        # float64 [N] (MT=18 q_reaction in eV for kappa-fission)
    nuc_e_start: torch.Tensor       # int32 [N]
    nuc_e_count: torch.Tensor       # int32 [N]
    nuc_log_e_min: torch.Tensor     # float64 [N]
    nuc_inv_dlog_e: torch.Tensor    # float64 [N]
    nuc_hash_table: torch.Tensor    # int32 [N * N_HASH] (lower grid index for each hash bin)
    nuc_elastic_angle: torch.Tensor # int32 [N] (-1 if isotropic)
    nuc_rx_start: torch.Tensor      # int32 [N] (inelastic reactions)
    nuc_rx_count: torch.Tensor      # int32 [N]
    nuc_fiss_rx_start: torch.Tensor # int32 [N] (fission reactions)
    nuc_fiss_rx_count: torch.Tensor # int32 [N]
    nuc_total_nu_func: torch.Tensor # int32 [N] (-1 if non-fissionable or const)
    nuc_total_nu_const: torch.Tensor  # float64 [N]
    nuc_urr_idx: torch.Tensor       # int32 [N] (-1 if no URR ptable)

    # Concatenated per-nuclide energy grids and 5-channel microscopic XS (barns)
    e_grid: torch.Tensor            # float64 [total_E]
    xs_total: torch.Tensor          # float64 [total_E]
    xs_elastic: torch.Tensor        # float64 [total_E]
    xs_absorption: torch.Tensor     # float64 [total_E]
    xs_fission: torch.Tensor        # float64 [total_E]
    xs_nu_fission: torch.Tensor     # float64 [total_E]
    xs_hl_901: torch.Tensor         # float64 [total_E] or [1] (MT=901 eV-barns)
    xs_hl_qfiss: torch.Tensor       # float64 [total_E] or [1] (fission kerma Q in eV)

    # Reaction tables (inelastic + fission)
    rx_mt: torch.Tensor             # int32 [R]
    rx_cm: torch.Tensor             # int32 [R]
    rx_q: torch.Tensor              # float64 [R]
    rx_thresh_idx: torch.Tensor     # int32 [R]
    rx_xs_start: torch.Tensor       # int32 [R]
    rx_xs_count: torch.Tensor       # int32 [R]
    rx_prod_start: torch.Tensor     # int32 [R]
    rx_prod_count: torch.Tensor     # int32 [R]
    rx_xs_data: torch.Tensor        # float64 [total_rx_xs]

    # Product & distribution tables
    prod_yield_func: torch.Tensor   # int32 [P]
    prod_yield_const: torch.Tensor  # float64 [P]
    prod_is_delayed: torch.Tensor   # int32 [P]
    prod_dist_start: torch.Tensor   # int32 [P]
    prod_dist_count: torch.Tensor   # int32 [P]

    pdist_app_func: torch.Tensor    # int32 [PD]
    pdist_type: torch.Tensor        # int32 [PD]
    pdist_idx: torch.Tensor         # int32 [PD]
    pdist_edist_idx: torch.Tensor   # int32 [PD]

    # Function1D tables
    func_type: torch.Tensor
    func_interp: torch.Tensor
    func_start: torch.Tensor
    func_count: torch.Tensor
    func_x: torch.Tensor
    func_y: torch.Tensor

    # AngleDistribution tables
    ang_e_start: torch.Tensor
    ang_e_count: torch.Tensor
    ang_e: torch.Tensor
    ang_tab_start: torch.Tensor
    ang_tab_count: torch.Tensor
    ang_tab_interp: torch.Tensor
    ang_mu_x: torch.Tensor
    ang_mu_p: torch.Tensor
    ang_mu_c: torch.Tensor

    # Uncorrelated EnergyDistribution tables
    edist_type: torch.Tensor
    edist_p0: torch.Tensor
    edist_p1: torch.Tensor
    edist_f0: torch.Tensor
    edist_f1: torch.Tensor
    edist_ct_idx: torch.Tensor

    # ContinuousTabular tables
    ct_e_start: torch.Tensor
    ct_e_count: torch.Tensor
    ct_hist_e: torch.Tensor
    ct_e: torch.Tensor
    ct_tab_start: torch.Tensor
    ct_tab_count: torch.Tensor
    ct_tab_interp: torch.Tensor
    ct_tab_ndisc: torch.Tensor
    ct_eout: torch.Tensor
    ct_p: torch.Tensor
    ct_c: torch.Tensor

    # KalbachMann tables
    km_e_start: torch.Tensor
    km_e_count: torch.Tensor
    km_hist_e: torch.Tensor
    km_e: torch.Tensor
    km_tab_start: torch.Tensor
    km_tab_count: torch.Tensor
    km_tab_interp: torch.Tensor
    km_tab_ndisc: torch.Tensor
    km_eout: torch.Tensor
    km_p: torch.Tensor
    km_c: torch.Tensor
    km_r: torch.Tensor
    km_a: torch.Tensor

    # CorrelatedAngleEnergy tables
    corr_e_start: torch.Tensor
    corr_e_count: torch.Tensor
    corr_hist_e: torch.Tensor
    corr_e: torch.Tensor
    corr_tab_start: torch.Tensor
    corr_tab_count: torch.Tensor
    corr_tab_interp: torch.Tensor
    corr_tab_ndisc: torch.Tensor
    corr_eout: torch.Tensor
    corr_p: torch.Tensor
    corr_c: torch.Tensor
    corr_mu_start: torch.Tensor
    corr_mu_count: torch.Tensor
    corr_mu_interp: torch.Tensor
    corr_mu_x: torch.Tensor
    corr_mu_p: torch.Tensor
    corr_mu_c: torch.Tensor

    # NBodyPhaseSpace tables
    nbody_n: torch.Tensor
    nbody_mass_ratio: torch.Tensor
    nbody_A: torch.Tensor
    nbody_Q: torch.Tensor

    # S(alpha, beta) thermal scattering tables
    sab_e_max: torch.Tensor
    sab_awr: torch.Tensor
    sab_e_start: torch.Tensor
    sab_e_count: torch.Tensor
    sab_n_eout: torch.Tensor
    sab_n_mu: torch.Tensor
    sab_skewed: torch.Tensor
    sab_eout_offset: torch.Tensor
    sab_mu_offset: torch.Tensor
    sab_cont_idx: torch.Tensor
    sab_e_in: torch.Tensor
    sab_xs: torch.Tensor
    sab_e_out: torch.Tensor
    sab_mu_out: torch.Tensor

    # Continuous S(alpha, beta) tables (incoherent_inelastic)
    sab_c_e_start: torch.Tensor
    sab_c_e_count: torch.Tensor
    sab_c_e_in: torch.Tensor
    sab_c_tab_start: torch.Tensor
    sab_c_tab_count: torch.Tensor
    sab_c_tab_mu_start: torch.Tensor
    sab_c_tab_nmu: torch.Tensor
    sab_c_eout: torch.Tensor
    sab_c_p: torch.Tensor
    sab_c_c: torch.Tensor
    sab_c_mu: torch.Tensor

    # Elastic S(alpha, beta) tables (coherent Bragg + incoherent Debye-Waller)
    sab_el_type: torch.Tensor
    sab_el_start: torch.Tensor
    sab_el_count: torch.Tensor
    sab_el_bound: torch.Tensor
    sab_el_dw: torch.Tensor
    sab_el_e: torch.Tensor
    sab_el_s: torch.Tensor

    # Unresolved Resonance Region (URR) probability tables
    urr_e_start: torch.Tensor
    urr_e_count: torch.Tensor
    urr_n_cdf: torch.Tensor
    urr_interp: torch.Tensor
    urr_mult_smooth: torch.Tensor
    urr_e_min: torch.Tensor
    urr_e_max: torch.Tensor
    urr_tab_offset: torch.Tensor
    urr_inel_thresh: torch.Tensor
    urr_inel_start: torch.Tensor
    urr_inel_count: torch.Tensor
    urr_energy: torch.Tensor
    urr_cdf: torch.Tensor
    urr_el: torch.Tensor
    urr_fiss: torch.Tensor
    urr_ng: torch.Tensor
    urr_inel_xs: torch.Tensor

    # Feature flags for Triton dead-code elimination
    has_mat_macro: bool = False
    has_sab: bool = False
    has_sab_cont: bool = False
    has_sab_el: bool = False
    has_urr: bool = False
    has_fission: bool = False
    has_km: bool = False
    has_corr: bool = False
    has_nbody: bool = False
    has_kappa_fission: bool = False
    has_heating_local: bool = False


def _build_log_hash_table(e_grid: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Build an N_HASH-entry log-energy lookup table storing the starting grid index per bin."""
    e_min = max(float(e_grid[0]), 1e-11)
    e_max = max(float(e_grid[-1]), e_min * 1.001)
    log_min = math.log(e_min)
    log_max = math.log(e_max)
    inv_dlog = float(N_HASH) / max(log_max - log_min, 1e-12)
    edges = np.exp(log_min + np.arange(N_HASH, dtype=np.float64) / inv_dlog)
    # For each hash bin k, find the largest index i such that e_grid[i] <= edges[k]
    idxs = np.searchsorted(e_grid, edges, side="right") - 1
    idxs = np.clip(idxs, 0, len(e_grid) - 2).astype(np.int32)
    return log_min, inv_dlog, idxs


def compile_ce_xs(
    model: openmc.Model,
    device: torch.device,
    *,
    need_heating_local: bool | None = None,
    need_kappa_fission: bool | None = None,
) -> CompiledCEXS:
    """Compile all materials, nuclides, reactions, and S(a,b) tables in model to GPU FP64."""
    xml_path = _resolve_cross_sections_xml(model)
    neutron_map, thermal_map = _parse_cross_sections_xml(xml_path)

    # Auto-detect optional extra XS channels from model.tallies if not explicitly passed
    if need_heating_local is None or need_kappa_fission is None:
        all_scores: set[str] = set()
        for t in getattr(model, "tallies", []) or []:
            all_scores.update(getattr(t, "scores", []) or [])
        if need_heating_local is None:
            need_heating_local = "heating-local" in all_scores
        if need_kappa_fission is None:
            need_kappa_fission = "kappa-fission" in all_scores
    need_heating_local = bool(need_heating_local)
    need_kappa_fission = bool(need_kappa_fission)

    # Determine default temperature (OpenMC default: 293.6 K) and URR ptables flag
    temp_cfg = getattr(model.settings, "temperature", None) or {}
    default_temp_K = float(temp_cfg.get("default", 293.6) or 293.6)
    use_urr = getattr(model.settings, "ptables", True) is not False

    # Collect all materials used in geometry (plus model.materials)
    mat_dict: dict[int, openmc.Material] = {}
    for m in model.materials:
        mat_dict[m.id] = m
    for m in model.geometry.get_all_materials().values():
        mat_dict[m.id] = m
    mat_list = [mat_dict[k] for k in sorted(mat_dict)]
    material_id_to_idx = {m.id: i for i, m in enumerate(mat_list)}

    # Collect unique nuclides, S(a,b) tables, and per-material temperatures
    mat_densities: list[dict[str, float]] = []
    mat_temps: list[float] = []
    mat_sabs: list[list[tuple[str, float]]] = []
    nuc_names_raw: set[str] = set()
    sab_names_raw: set[str] = set()

    for m in mat_list:
        dens = m.get_nuclide_atom_densities()
        mat_densities.append({str(k): float(v) for k, v in dens.items() if float(v) > 0.0})
        nuc_names_raw.update(mat_densities[-1].keys())
        t_m = float(m.temperature) if m.temperature is not None else default_temp_K
        mat_temps.append(t_m)
        sabs = [(str(name), float(frac)) for name, frac in getattr(m, "_sab", [])]
        mat_sabs.append(sabs)
        for sname, _ in sabs:
            sab_names_raw.add(sname)

    # Probe available kTs once per nuclide / S(a,b) HDF5 file to resolve per-material tkeys
    nuc_kts_cache: dict[str, dict[str, float]] = {}
    for nname in sorted(nuc_names_raw):
        if nname not in neutron_map:
            raise FileNotFoundError(
                f"Nuclide '{nname}' not found in {xml_path}."
            )
        nuc_kts_cache[nname] = _probe_h5_kts(neutron_map[nname])

    sab_kts_cache: dict[str, dict[str, float]] = {}
    for sname in sorted(sab_names_raw):
        if sname not in thermal_map:
            raise FileNotFoundError(
                f"Thermal scattering table '{sname}' not found in {xml_path}."
            )
        sab_kts_cache[sname] = _probe_h5_kts(thermal_map[sname])

    # Resolve (nuclide, tkey) and (sab, tkey) per material
    mat_nuc_tkeys: list[dict[str, str]] = []
    mat_sab_tkeys: list[dict[str, str]] = []
    nuc_keys_set: set[tuple[str, str]] = set()
    sab_keys_set: set[tuple[str, str]] = set()

    for m_idx in range(len(mat_list)):
        t_m = mat_temps[m_idx]
        nt_map: dict[str, str] = {}
        for nname in mat_densities[m_idx]:
            tk, _ = _pick_closest_tkey(nuc_kts_cache[nname], t_m)
            nt_map[nname] = tk
            nuc_keys_set.add((nname, tk))
        mat_nuc_tkeys.append(nt_map)

        st_map: dict[str, str] = {}
        for sname, _ in mat_sabs[m_idx]:
            stk, _ = _pick_closest_tkey(sab_kts_cache[sname], t_m)
            st_map[sname] = stk
            sab_keys_set.add((sname, stk))
        mat_sab_tkeys.append(st_map)

    nuc_keys = sorted(nuc_keys_set)
    nuc_key_to_idx: dict[tuple[str, str], int] = {k: i for i, k in enumerate(nuc_keys)}
    nuclide_name_to_idx: dict[str, int] = {}
    for i, (nname, _) in enumerate(nuc_keys):
        nuclide_name_to_idx.setdefault(nname, i)

    builder = _CEBuilder()

    # Load S(alpha, beta) tables keyed by (sab_name, tkey)
    sab_key_to_info: dict[tuple[str, str], tuple[int, set[str]]] = {}
    for sname, stk in sorted(sab_keys_set):
        sab_idx, target_nucs = builder.add_sab_h5(
            thermal_map[sname], default_temp_K, tkey_override=stk
        )
        sab_key_to_info[(sname, stk)] = (sab_idx, set(target_nucs))

    # Load each (nuclide, tkey) from HDF5
    n_nucs = len(nuc_keys)
    nuc_awr = np.zeros(max(1, n_nucs), dtype=np.float64)
    nuc_kT = np.full(max(1, n_nucs), 0.025301, dtype=np.float64)
    nuc_fissionable = np.zeros(max(1, n_nucs), dtype=np.int32)
    nuc_fiss_q = np.zeros(max(1, n_nucs), dtype=np.float64)
    nuc_e_start = np.zeros(max(1, n_nucs), dtype=np.int32)
    nuc_e_count = np.ones(max(1, n_nucs), dtype=np.int32)
    nuc_log_e_min = np.zeros(max(1, n_nucs), dtype=np.float64)
    nuc_inv_dlog_e = np.ones(max(1, n_nucs), dtype=np.float64)
    nuc_hash_table = np.zeros((max(1, n_nucs), N_HASH), dtype=np.int32)
    nuc_elastic_angle = np.full(max(1, n_nucs), -1, dtype=np.int32)
    nuc_rx_start = np.zeros(max(1, n_nucs), dtype=np.int32)
    nuc_rx_count = np.zeros(max(1, n_nucs), dtype=np.int32)
    nuc_fiss_rx_start = np.zeros(max(1, n_nucs), dtype=np.int32)
    nuc_fiss_rx_count = np.zeros(max(1, n_nucs), dtype=np.int32)
    nuc_total_nu_func = np.full(max(1, n_nucs), -1, dtype=np.int32)
    nuc_total_nu_const = np.zeros(max(1, n_nucs), dtype=np.float64)
    nuc_urr_idx = np.full(max(1, n_nucs), -1, dtype=np.int32)
    nuc_xs_proxy = np.ones(max(1, n_nucs), dtype=np.float64)

    e_grid_chunks: list[np.ndarray] = []
    xs_tot_chunks: list[np.ndarray] = []
    xs_el_chunks: list[np.ndarray] = []
    xs_abs_chunks: list[np.ndarray] = []
    xs_fiss_chunks: list[np.ndarray] = []
    xs_nufiss_chunks: list[np.ndarray] = []
    xs_hl_901_chunks: list[np.ndarray] = []
    xs_hl_qfiss_chunks: list[np.ndarray] = []
    e_cursor = 0

    for n_idx, (nname, tkey) in enumerate(nuc_keys):
        h5_path = neutron_map[nname]
        kT_val = nuc_kts_cache[nname][tkey]
        with h5py.File(h5_path, "r") as f:
            root_key = list(f.keys())[0]
            g = f[root_key]
            awr = float(g.attrs["atomic_weight_ratio"])
            eg = np.asarray(g["energy"][tkey][()], dtype=np.float64)
            n_e = len(eg)

            nuc_awr[n_idx] = awr
            nuc_kT[n_idx] = kT_val
            nuc_e_start[n_idx] = e_cursor
            nuc_e_count[n_idx] = n_e
            lmin, idlog, htab = _build_log_hash_table(eg)
            nuc_log_e_min[n_idx] = lmin
            nuc_inv_dlog_e[n_idx] = idlog
            nuc_hash_table[n_idx] = htab

            xs_el = np.zeros(n_e, dtype=np.float64)
            xs_abs = np.zeros(n_e, dtype=np.float64)
            xs_fiss = np.zeros(n_e, dtype=np.float64)
            xs_inel_sum = np.zeros(n_e, dtype=np.float64)
            xs_hl_901 = np.zeros(n_e, dtype=np.float64) if need_heating_local else None
            xs_hl_qfiss = np.zeros(n_e, dtype=np.float64) if need_heating_local else None
            has_mt901 = False

            inel_rxs: list[tuple[int, h5py.Group]] = []
            fiss_rxs: list[tuple[int, h5py.Group]] = []

            rxs_grp = g["reactions"]
            for rk in sorted(rxs_grp.keys()):
                rx = rxs_grp[rk]
                mt = int(rx.attrs["mt"])
                # MT=901 (heating-local) has redundant=1; read before skipping redundant reactions
                if need_heating_local and mt == 901 and tkey in rx:
                    xs_ds = rx[tkey]["xs"]
                    thresh = int(xs_ds.attrs.get("threshold_idx", 0))
                    vals = np.asarray(xs_ds[()], dtype=np.float64)
                    end = min(n_e, thresh + len(vals))
                    xs_hl_901[thresh:end] = vals[: end - thresh]
                    has_mt901 = True
                redundant = int(rx.attrs.get("redundant", 0))
                if redundant != 0:
                    continue
                if tkey not in rx:
                    continue
                xs_ds = rx[tkey]["xs"]
                thresh = int(xs_ds.attrs.get("threshold_idx", 0))
                vals = np.asarray(xs_ds[()], dtype=np.float64)
                end = min(n_e, thresh + len(vals))
                if mt == 2:
                    xs_el[thresh:end] += vals[: end - thresh]
                    # Extract elastic angle distribution if present
                    if "product_0" in rx and "distribution_0" in rx["product_0"]:
                        d0 = rx["product_0"]["distribution_0"]
                        if "angle" in d0:
                            nuc_elastic_angle[n_idx] = builder.add_angle_dist_h5(d0["angle"])
                elif is_fission_mt(mt):
                    xs_fiss[thresh:end] += vals[: end - thresh]
                    xs_abs[thresh:end] += vals[: end - thresh]
                    fiss_rxs.append((mt, rx))
                elif is_disappearance_mt(mt):
                    xs_abs[thresh:end] += vals[: end - thresh]
                elif is_inelastic_scatter_mt(mt):
                    xs_inel_sum[thresh:end] += vals[: end - thresh]
                    inel_rxs.append((mt, rx))

            # Build nu-fission cross section, kappa-fission Q-value, and fission kerma Q(E)
            xs_nufiss = np.zeros(n_e, dtype=np.float64)
            if fiss_rxs:
                fiss_rxs.sort(key=lambda item: item[0])
                nuc_fissionable[n_idx] = 1
                first_frx = fiss_rxs[0][1]
                if "q_reaction" in first_frx.attrs:
                    nuc_fiss_q[n_idx] = float(first_frx.attrs["q_reaction"])
                elif "Q_value" in first_frx.attrs:
                    nuc_fiss_q[n_idx] = float(first_frx.attrs["Q_value"])

                if need_heating_local and has_mt901 and "fission_energy_release" in g:
                    fer = g["fission_energy_release"]
                    if all(k in fer for k in ("fragments", "betas", "prompt_photons", "delayed_photons")):
                        xs_hl_qfiss = (
                            _eval_h5_func1d_np(fer["fragments"], eg)
                            + _eval_h5_func1d_np(fer["betas"], eg)
                            + _eval_h5_func1d_np(fer["prompt_photons"], eg)
                            + _eval_h5_func1d_np(fer["delayed_photons"], eg)
                        )

                if "total_nu" in g and "yield" in g["total_nu"]:
                    tn_ds = g["total_nu"]["yield"]
                    tn_f, tn_c = builder.add_func1d_h5(tn_ds)
                    nuc_total_nu_func[n_idx] = tn_f
                    nuc_total_nu_const[n_idx] = tn_c
                    nu_vals = _eval_h5_func1d_np(tn_ds, eg)
                    xs_nufiss = xs_fiss * nu_vals
                else:
                    # Fallback: sum yields from fission reaction products
                    nu_vals = np.zeros(n_e, dtype=np.float64)
                    for pk in sorted(first_frx.keys()):
                        if pk.startswith("product_") and first_frx[pk].attrs.get("particle") == b"neutron":
                            nu_vals += _eval_h5_func1d_np(first_frx[pk]["yield"], eg)
                    xs_nufiss = xs_fiss * nu_vals

            xs_tot = xs_el + xs_abs + xs_inel_sum

            # Compile inelastic reactions for this nuclide
            nuc_rx_start[n_idx] = len(builder.rx_mt)
            for mt, rx in inel_rxs:
                xs_ds = rx[tkey]["xs"]
                thresh = int(xs_ds.attrs.get("threshold_idx", 0))
                vals = np.asarray(xs_ds[()], dtype=np.float64)
                p_start = len(builder.prod_yield_func)
                p_count = 0
                for pk in sorted(
                    (k for k in rx.keys() if k.startswith("product_")),
                    key=lambda s: int(s.split("_")[1]),
                ):
                    pgrp = rx[pk]
                    if pgrp.attrs.get("particle") == b"neutron":
                        builder.add_product_h5(pgrp)
                        p_count += 1
                builder.rx_mt.append(mt)
                builder.rx_cm.append(int(rx.attrs.get("center_of_mass", 0)))
                builder.rx_q.append(float(rx.attrs.get("Q_value", 0.0)))
                builder.rx_thresh_idx.append(thresh)
                builder.rx_xs_start.append(len(builder.rx_xs_data))
                builder.rx_xs_count.append(len(vals))
                builder.rx_prod_start.append(p_start)
                builder.rx_prod_count.append(p_count)
                builder.rx_xs_data.extend(vals.tolist())
            nuc_rx_count[n_idx] = len(builder.rx_mt) - nuc_rx_start[n_idx]

            # Compile fission reactions for this nuclide
            nuc_fiss_rx_start[n_idx] = len(builder.rx_mt)
            for mt, rx in fiss_rxs:
                xs_ds = rx[tkey]["xs"]
                thresh = int(xs_ds.attrs.get("threshold_idx", 0))
                vals = np.asarray(xs_ds[()], dtype=np.float64)
                p_start = len(builder.prod_yield_func)
                p_count = 0
                for pk in sorted(
                    (k for k in rx.keys() if k.startswith("product_")),
                    key=lambda s: int(s.split("_")[1]),
                ):
                    pgrp = rx[pk]
                    if pgrp.attrs.get("particle") == b"neutron":
                        builder.add_product_h5(pgrp)
                        p_count += 1
                builder.rx_mt.append(mt)
                builder.rx_cm.append(int(rx.attrs.get("center_of_mass", 0)))
                builder.rx_q.append(float(rx.attrs.get("Q_value", 0.0)))
                builder.rx_thresh_idx.append(thresh)
                builder.rx_xs_start.append(len(builder.rx_xs_data))
                builder.rx_xs_count.append(len(vals))
                builder.rx_prod_start.append(p_start)
                builder.rx_prod_count.append(p_count)
                builder.rx_xs_data.extend(vals.tolist())
            nuc_fiss_rx_count[n_idx] = len(builder.rx_mt) - nuc_fiss_rx_start[n_idx]

            # Compile Unresolved Resonance Region (URR) probability tables if enabled & present
            if use_urr and "urr" in g and tkey in g["urr"]:
                ug = g["urr"][tkey]
                urr_e = np.asarray(ug["energy"][()], dtype=np.float64)
                urr_tab = np.asarray(ug["table"][()], dtype=np.float64)  # (n_ue, 6, n_cdf)
                n_ue = int(urr_e.shape[0])
                n_cdf = int(urr_tab.shape[2])
                u_interp = int(ug.attrs["interpolation"])
                u_mult = int(ug.attrs["multiply_smooth"])
                inel_mt = int(ug.attrs["inelastic"])

                ui_thr = -1
                ui_start = 0
                ui_count = 0
                if inel_mt > 0:
                    # Search ALL reactions (including redundant reactions like MT=4)
                    for rk in rxs_grp.keys():
                        rx_u = rxs_grp[rk]
                        if int(rx_u.attrs["mt"]) == inel_mt and tkey in rx_u:
                            ui_ds = rx_u[tkey]["xs"]
                            ui_thr = int(ui_ds.attrs.get("threshold_idx", 0))
                            ui_vals = np.asarray(ui_ds[()], dtype=np.float64)
                            ui_start = len(builder.urr_inel_xs)
                            ui_count = len(ui_vals)
                            builder.urr_inel_xs.extend(ui_vals.tolist())
                            break

                nuc_urr_idx[n_idx] = len(builder.urr_e_start)
                builder.urr_e_start.append(len(builder.urr_energy))
                builder.urr_e_count.append(n_ue)
                builder.urr_n_cdf.append(n_cdf)
                builder.urr_interp.append(u_interp)
                builder.urr_mult_smooth.append(u_mult)
                builder.urr_e_min.append(float(urr_e[0]))
                builder.urr_e_max.append(float(urr_e[-1]))
                builder.urr_tab_offset.append(len(builder.urr_cdf))
                builder.urr_inel_thresh.append(ui_thr)
                builder.urr_inel_start.append(ui_start)
                builder.urr_inel_count.append(ui_count)
                builder.urr_energy.extend(urr_e.tolist())
                builder.urr_cdf.extend(urr_tab[:, 0, :].ravel().tolist())
                builder.urr_el.extend(urr_tab[:, 2, :].ravel().tolist())
                builder.urr_fiss.extend(urr_tab[:, 3, :].ravel().tolist())
                builder.urr_ng.extend(urr_tab[:, 4, :].ravel().tolist())

            e_grid_chunks.append(eg)
            xs_tot_chunks.append(xs_tot)
            xs_el_chunks.append(xs_el)
            xs_abs_chunks.append(xs_abs)
            xs_fiss_chunks.append(xs_fiss)
            xs_nufiss_chunks.append(xs_nufiss)
            if need_heating_local:
                xs_hl_901_chunks.append(xs_hl_901)
                xs_hl_qfiss_chunks.append(xs_hl_qfiss)
            nuc_xs_proxy[n_idx] = (
                0.7 * float(np.interp(0.0253, eg, xs_tot))
                + 0.3 * float(np.interp(1.0e6, eg, xs_tot))
            )
            e_cursor += n_e

    # Compile material composition CSR tables (sorted by descending macro weight)
    n_mats = len(mat_list)
    mat_nuc_start = np.zeros(max(1, n_mats), dtype=np.int32)
    mat_nuc_count = np.zeros(max(1, n_mats), dtype=np.int32)
    mat_is_fissionable = np.zeros(max(1, n_mats), dtype=np.int32)
    mat_kT_arr = np.full(max(1, n_mats), 0.025301, dtype=np.float64)
    mat_nuc_idx_list: list[int] = []
    mat_nuc_dens_list: list[float] = []
    mat_nuc_sab_idx_list: list[int] = []
    mat_nuc_sab_frac_list: list[float] = []

    # Material-level unionized macroscopic XS tables (1-lookup fast path)
    mat_has_macro = np.zeros(max(1, n_mats), dtype=np.int32)
    mat_e_start = np.zeros(max(1, n_mats), dtype=np.int32)
    mat_e_count = np.ones(max(1, n_mats), dtype=np.int32)
    mat_log_e_min = np.zeros(max(1, n_mats), dtype=np.float64)
    mat_inv_dlog_e = np.ones(max(1, n_mats), dtype=np.float64)
    mat_hash_table = np.zeros((max(1, n_mats), N_HASH), dtype=np.int32)
    mat_urr_emin = np.full(max(1, n_mats), 1.0e30, dtype=np.float64)
    mat_urr_emax = np.full(max(1, n_mats), -1.0, dtype=np.float64)
    mat_urr_start = np.zeros(max(1, n_mats), dtype=np.int32)
    mat_urr_count = np.zeros(max(1, n_mats), dtype=np.int32)
    mat_urr_nuc_idx_list: list[int] = []
    mat_urr_dens_list: list[float] = []
    mat_e_chunks: list[np.ndarray] = []
    mat_tot_chunks: list[np.ndarray] = []
    mat_abs_chunks: list[np.ndarray] = []
    mat_fiss_chunks: list[np.ndarray] = []
    mat_nuf_chunks: list[np.ndarray] = []
    mat_kf_chunks: list[np.ndarray] = []
    mat_hl901_chunks: list[np.ndarray] = []
    mat_hlkf_chunks: list[np.ndarray] = []
    mat_e_cursor = 0

    if device.type == "cuda":
        free_b, _ = torch.cuda.mem_get_info(device)
        macro_budget_bytes = max(256 * 1024 * 1024, min(int(free_b * 0.25), 4 * 1024 * 1024 * 1024))
    else:
        macro_budget_bytes = 512 * 1024 * 1024
    macro_used_bytes = 0
    n_macro_channels = 5 + (1 if need_kappa_fission else 0) + (2 if need_heating_local else 0)

    for m_idx in range(n_mats):
        mat_nuc_start[m_idx] = len(mat_nuc_idx_list)
        mat_kT_arr[m_idx] = mat_temps[m_idx] * K_BOLTZMANN_EV_K
        # Map nuclide name -> (sab_idx, frac) for this material at its temperature
        local_sab: dict[str, tuple[int, float]] = {}
        for sname, sfrac in mat_sabs[m_idx]:
            stk = mat_sab_tkeys[m_idx][sname]
            s_idx, target_nucs = sab_key_to_info[(sname, stk)]
            for tn in target_nucs:
                local_sab[tn] = (s_idx, sfrac)

        # Sort nuclides by descending macroscopic weight proxy (dominant scatterers first)
        nt_map = mat_nuc_tkeys[m_idx]
        sorted_items = sorted(
            mat_densities[m_idx].items(),
            key=lambda kv: (-kv[1] * nuc_xs_proxy[nuc_key_to_idx[(kv[0], nt_map[kv[0]])]], kv[0]),
        )

        fiss_flag = 0
        m_items_compiled: list[tuple[int, float, int, float]] = []
        u_emin = 1.0e30
        u_emax = -1.0
        mat_urr_start[m_idx] = len(mat_urr_nuc_idx_list)
        for nname, dens in sorted_items:
            ni = nuc_key_to_idx[(nname, nt_map[nname])]
            mat_nuc_idx_list.append(ni)
            mat_nuc_dens_list.append(dens)
            if nname in local_sab:
                s_idx, sfrac = local_sab[nname]
                mat_nuc_sab_idx_list.append(s_idx)
                mat_nuc_sab_frac_list.append(sfrac)
            else:
                s_idx, sfrac = -1, 0.0
                mat_nuc_sab_idx_list.append(-1)
                mat_nuc_sab_frac_list.append(0.0)
            m_items_compiled.append((ni, dens, s_idx, sfrac))
            if nuc_fissionable[ni]:
                fiss_flag = 1
            ui = int(nuc_urr_idx[ni])
            if ui >= 0:
                u_emin = min(u_emin, builder.urr_e_min[ui])
                u_emax = max(u_emax, builder.urr_e_max[ui])
                mat_urr_nuc_idx_list.append(ni)
                mat_urr_dens_list.append(dens)
        mat_nuc_count[m_idx] = len(mat_nuc_idx_list) - mat_nuc_start[m_idx]
        mat_urr_count[m_idx] = len(mat_urr_nuc_idx_list) - mat_urr_start[m_idx]
        mat_is_fissionable[m_idx] = fiss_flag
        mat_urr_emin[m_idx] = u_emin
        mat_urr_emax[m_idx] = u_emax

        # Build material-level unionized macroscopic XS grid if within VRAM budget.
        # Skip materials with coherent-elastic S(a,b) so Bragg-edge step discontinuities
        # and exact S_i/E dependence are evaluated directly without linear interpolation.
        has_coh_el = any(
            s_idx >= 0 and builder.sab_el_type[s_idx] == SAB_EL_COHERENT
            for _, _, s_idx, _ in m_items_compiled
        )
        if m_items_compiled and not has_coh_el:
            grid_parts: list[np.ndarray] = []
            for ni, _, s_idx, _ in m_items_compiled:
                grid_parts.append(e_grid_chunks[ni])
                if s_idx >= 0:
                    se0 = builder.sab_e_start[s_idx]
                    sec = builder.sab_e_count[s_idx]
                    s_emax = builder.sab_e_max[s_idx]
                    s_ein = np.asarray(builder.sab_e_in[se0 : se0 + sec], dtype=np.float64)
                    grid_parts.append(s_ein[s_ein < s_emax])
                    grid_parts.append(np.array([np.nextafter(s_emax, 0.0), s_emax], dtype=np.float64))
            u_grid = np.unique(np.concatenate(grid_parts))
            est_bytes = int(len(u_grid)) * n_macro_channels * 8
            if len(u_grid) >= 2 and (macro_used_bytes + est_bytes) <= macro_budget_bytes:
                m_tot = np.zeros(len(u_grid), dtype=np.float64)
                m_abs = np.zeros(len(u_grid), dtype=np.float64)
                m_fiss = np.zeros(len(u_grid), dtype=np.float64)
                m_nuf = np.zeros(len(u_grid), dtype=np.float64)
                m_kf = np.zeros(len(u_grid), dtype=np.float64) if need_kappa_fission else None
                m_hl901 = np.zeros(len(u_grid), dtype=np.float64) if need_heating_local else None
                m_hlkf = np.zeros(len(u_grid), dtype=np.float64) if need_heating_local else None
                for ni, dens, s_idx, sfrac in m_items_compiled:
                    ng = e_grid_chunks[ni]
                    xt = np.interp(u_grid, ng, xs_tot_chunks[ni])
                    xab = np.interp(u_grid, ng, xs_abs_chunks[ni])
                    xfi = np.interp(u_grid, ng, xs_fiss_chunks[ni])
                    xnf = np.interp(u_grid, ng, xs_nufiss_chunks[ni])
                    if s_idx >= 0:
                        se0 = builder.sab_e_start[s_idx]
                        sec = builder.sab_e_count[s_idx]
                        s_emax = builder.sab_e_max[s_idx]
                        below = u_grid < s_emax
                        if np.any(below):
                            s_ein = np.asarray(builder.sab_e_in[se0 : se0 + sec], dtype=np.float64)
                            s_xs = np.asarray(builder.sab_xs[se0 : se0 + sec], dtype=np.float64)
                            xel = np.interp(u_grid[below], ng, xs_el_chunks[ni])
                            xs_s = np.interp(u_grid[below], s_ein, s_xs)
                            if builder.sab_el_type[s_idx] == SAB_EL_INCOHERENT:
                                eb = u_grid[below]
                                x = 2.0 * eb * builder.sab_el_dw[s_idx]
                                xs_el_s = np.where(
                                    x < 1.0e-8,
                                    builder.sab_el_bound[s_idx] * (1.0 - x),
                                    0.5
                                    * builder.sab_el_bound[s_idx]
                                    * (1.0 - np.exp(-2.0 * x))
                                    / np.where(x >= 1.0e-8, x, 1.0),
                                )
                                xs_s = xs_s + xs_el_s
                            xt[below] = xt[below] - sfrac * xel + sfrac * xs_s
                    m_tot += dens * xt
                    m_abs += dens * xab
                    m_fiss += dens * xfi
                    m_nuf += dens * xnf
                    if need_kappa_fission and nuc_fiss_q[ni] != 0.0:
                        m_kf += (dens * float(nuc_fiss_q[ni])) * xfi
                    if need_heating_local:
                        m_hl901 += dens * np.interp(u_grid, ng, xs_hl_901_chunks[ni])
                        if nuc_fissionable[ni]:
                            m_hlkf += dens * np.interp(u_grid, ng, xs_hl_qfiss_chunks[ni] * xs_fiss_chunks[ni])

                mlmin, midlog, mhtab = _build_log_hash_table(u_grid)
                mat_has_macro[m_idx] = 1
                mat_e_start[m_idx] = mat_e_cursor
                mat_e_count[m_idx] = len(u_grid)
                mat_log_e_min[m_idx] = mlmin
                mat_inv_dlog_e[m_idx] = midlog
                mat_hash_table[m_idx] = mhtab
                mat_e_chunks.append(u_grid)
                mat_tot_chunks.append(m_tot)
                mat_abs_chunks.append(m_abs)
                mat_fiss_chunks.append(m_fiss)
                mat_nuf_chunks.append(m_nuf)
                if need_kappa_fission:
                    mat_kf_chunks.append(m_kf)
                if need_heating_local:
                    mat_hl901_chunks.append(m_hl901)
                    mat_hlkf_chunks.append(m_hlkf)
                mat_e_cursor += len(u_grid)
                macro_used_bytes += est_bytes

    def _ti(seq, fallback=0) -> torch.Tensor:
        if isinstance(seq, np.ndarray):
            arr = seq if seq.size > 0 else np.array([fallback], dtype=np.int32)
            return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.int32), dtype=torch.int32, device=device)
        arr = np.asarray(seq if len(seq) > 0 else [fallback], dtype=np.int32)
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.int32, device=device)

    def _tf(seq, fallback=0.0) -> torch.Tensor:
        if isinstance(seq, np.ndarray):
            arr = seq if seq.size > 0 else np.array([fallback], dtype=np.float64)
            return torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float64), dtype=torch.float64, device=device)
        arr = np.asarray(seq if len(seq) > 0 else [fallback], dtype=np.float64)
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float64, device=device)

    e_grid_all = np.concatenate(e_grid_chunks) if e_grid_chunks else np.array([1e-5, 2e7], dtype=np.float64)
    xs_tot_all = np.concatenate(xs_tot_chunks) if xs_tot_chunks else np.zeros(2, dtype=np.float64)
    xs_el_all = np.concatenate(xs_el_chunks) if xs_el_chunks else np.zeros(2, dtype=np.float64)
    xs_abs_all = np.concatenate(xs_abs_chunks) if xs_abs_chunks else np.zeros(2, dtype=np.float64)
    xs_fiss_all = np.concatenate(xs_fiss_chunks) if xs_fiss_chunks else np.zeros(2, dtype=np.float64)
    xs_nufiss_all = np.concatenate(xs_nufiss_chunks) if xs_nufiss_chunks else np.zeros(2, dtype=np.float64)
    xs_hl_901_all = (
        np.concatenate(xs_hl_901_chunks)
        if (need_heating_local and xs_hl_901_chunks)
        else np.zeros(1, dtype=np.float64)
    )
    xs_hl_qfiss_all = (
        np.concatenate(xs_hl_qfiss_chunks)
        if (need_heating_local and xs_hl_qfiss_chunks)
        else np.zeros(1, dtype=np.float64)
    )

    mat_e_all = np.concatenate(mat_e_chunks) if mat_e_chunks else np.array([1e-5, 2e7], dtype=np.float64)
    mat_tot_all = np.concatenate(mat_tot_chunks) if mat_tot_chunks else np.zeros(2, dtype=np.float64)
    mat_abs_all = np.concatenate(mat_abs_chunks) if mat_abs_chunks else np.zeros(2, dtype=np.float64)
    mat_fiss_all = np.concatenate(mat_fiss_chunks) if mat_fiss_chunks else np.zeros(2, dtype=np.float64)
    mat_nuf_all = np.concatenate(mat_nuf_chunks) if mat_nuf_chunks else np.zeros(2, dtype=np.float64)
    mat_kf_all = (
        np.concatenate(mat_kf_chunks)
        if (need_kappa_fission and mat_kf_chunks)
        else np.zeros(1, dtype=np.float64)
    )
    mat_hl901_all = (
        np.concatenate(mat_hl901_chunks)
        if (need_heating_local and mat_hl901_chunks)
        else np.zeros(1, dtype=np.float64)
    )
    mat_hlkf_all = (
        np.concatenate(mat_hlkf_chunks)
        if (need_heating_local and mat_hlkf_chunks)
        else np.zeros(1, dtype=np.float64)
    )

    return CompiledCEXS(
        n_materials=n_mats,
        n_nuclides=n_nucs,
        n_sab=len(builder.sab_e_max),
        material_id_to_idx=material_id_to_idx,
        nuclide_name_to_idx=nuclide_name_to_idx,
        mat_nuc_start=_ti(mat_nuc_start),
        mat_nuc_count=_ti(mat_nuc_count),
        mat_is_fissionable=_ti(mat_is_fissionable),
        mat_kT=_tf(mat_kT_arr),
        mat_nuc_idx=_ti(mat_nuc_idx_list),
        mat_nuc_density=_tf(mat_nuc_dens_list),
        mat_nuc_sab_idx=_ti(mat_nuc_sab_idx_list, -1),
        mat_nuc_sab_frac=_tf(mat_nuc_sab_frac_list),
        mat_has_macro=_ti(mat_has_macro),
        mat_e_start=_ti(mat_e_start),
        mat_e_count=_ti(mat_e_count, 2),
        mat_log_e_min=_tf(mat_log_e_min),
        mat_inv_dlog_e=_tf(mat_inv_dlog_e, 1.0),
        mat_hash_table=_ti(mat_hash_table.ravel()),
        mat_urr_emin=_tf(mat_urr_emin, 1.0e30),
        mat_urr_emax=_tf(mat_urr_emax, -1.0),
        mat_urr_start=_ti(mat_urr_start),
        mat_urr_count=_ti(mat_urr_count),
        mat_urr_nuc_idx=_ti(mat_urr_nuc_idx_list),
        mat_urr_density=_tf(mat_urr_dens_list),
        mat_e_grid=_tf(mat_e_all),
        mat_xs_total=_tf(mat_tot_all),
        mat_xs_absorption=_tf(mat_abs_all),
        mat_xs_fission=_tf(mat_fiss_all),
        mat_xs_nu_fission=_tf(mat_nuf_all),
        mat_xs_kappa_fission=_tf(mat_kf_all),
        mat_xs_hl_901=_tf(mat_hl901_all),
        mat_xs_hl_kfiss=_tf(mat_hlkf_all),
        nuc_awr=_tf(nuc_awr, 1.0),
        nuc_kT=_tf(nuc_kT, 0.025301),
        nuc_fissionable=_ti(nuc_fissionable),
        nuc_fiss_q=_tf(nuc_fiss_q),
        nuc_e_start=_ti(nuc_e_start),
        nuc_e_count=_ti(nuc_e_count, 1),
        nuc_log_e_min=_tf(nuc_log_e_min),
        nuc_inv_dlog_e=_tf(nuc_inv_dlog_e, 1.0),
        nuc_hash_table=_ti(nuc_hash_table.ravel()),
        nuc_elastic_angle=_ti(nuc_elastic_angle, -1),
        nuc_rx_start=_ti(nuc_rx_start),
        nuc_rx_count=_ti(nuc_rx_count),
        nuc_fiss_rx_start=_ti(nuc_fiss_rx_start),
        nuc_fiss_rx_count=_ti(nuc_fiss_rx_count),
        nuc_total_nu_func=_ti(nuc_total_nu_func, -1),
        nuc_total_nu_const=_tf(nuc_total_nu_const),
        nuc_urr_idx=_ti(nuc_urr_idx, -1),
        e_grid=_tf(e_grid_all),
        xs_total=_tf(xs_tot_all),
        xs_elastic=_tf(xs_el_all),
        xs_absorption=_tf(xs_abs_all),
        xs_fission=_tf(xs_fiss_all),
        xs_nu_fission=_tf(xs_nufiss_all),
        xs_hl_901=_tf(xs_hl_901_all),
        xs_hl_qfiss=_tf(xs_hl_qfiss_all),
        rx_mt=_ti(builder.rx_mt),
        rx_cm=_ti(builder.rx_cm),
        rx_q=_tf(builder.rx_q),
        rx_thresh_idx=_ti(builder.rx_thresh_idx),
        rx_xs_start=_ti(builder.rx_xs_start),
        rx_xs_count=_ti(builder.rx_xs_count),
        rx_prod_start=_ti(builder.rx_prod_start),
        rx_prod_count=_ti(builder.rx_prod_count),
        rx_xs_data=_tf(builder.rx_xs_data),
        prod_yield_func=_ti(builder.prod_yield_func, -1),
        prod_yield_const=_tf(builder.prod_yield_const, 1.0),
        prod_is_delayed=_ti(builder.prod_is_delayed),
        prod_dist_start=_ti(builder.prod_dist_start),
        prod_dist_count=_ti(builder.prod_dist_count),
        pdist_app_func=_ti(builder.pdist_app_func, -1),
        pdist_type=_ti(builder.pdist_type),
        pdist_idx=_ti(builder.pdist_idx, -1),
        pdist_edist_idx=_ti(builder.pdist_edist_idx, -1),
        func_type=_ti(builder.func_type),
        func_interp=_ti(builder.func_interp, INTERP_LIN_LIN),
        func_start=_ti(builder.func_start),
        func_count=_ti(builder.func_count),
        func_x=_tf(builder.func_x),
        func_y=_tf(builder.func_y),
        ang_e_start=_ti(builder.ang_e_start),
        ang_e_count=_ti(builder.ang_e_count),
        ang_e=_tf(builder.ang_e),
        ang_tab_start=_ti(builder.ang_tab_start),
        ang_tab_count=_ti(builder.ang_tab_count),
        ang_tab_interp=_ti(builder.ang_tab_interp, INTERP_LIN_LIN),
        ang_mu_x=_tf(builder.ang_mu_x),
        ang_mu_p=_tf(builder.ang_mu_p),
        ang_mu_c=_tf(builder.ang_mu_c),
        edist_type=_ti(builder.edist_type),
        edist_p0=_tf(builder.edist_p0),
        edist_p1=_tf(builder.edist_p1),
        edist_f0=_ti(builder.edist_f0, -1),
        edist_f1=_ti(builder.edist_f1, -1),
        edist_ct_idx=_ti(builder.edist_ct_idx, -1),
        ct_e_start=_ti(builder.ct_e_start),
        ct_e_count=_ti(builder.ct_e_count),
        ct_hist_e=_ti(builder.ct_hist_e),
        ct_e=_tf(builder.ct_e),
        ct_tab_start=_ti(builder.ct_tab_start),
        ct_tab_count=_ti(builder.ct_tab_count),
        ct_tab_interp=_ti(builder.ct_tab_interp, INTERP_LIN_LIN),
        ct_tab_ndisc=_ti(builder.ct_tab_ndisc),
        ct_eout=_tf(builder.ct_eout),
        ct_p=_tf(builder.ct_p),
        ct_c=_tf(builder.ct_c),
        km_e_start=_ti(builder.km_e_start),
        km_e_count=_ti(builder.km_e_count),
        km_hist_e=_ti(builder.km_hist_e),
        km_e=_tf(builder.km_e),
        km_tab_start=_ti(builder.km_tab_start),
        km_tab_count=_ti(builder.km_tab_count),
        km_tab_interp=_ti(builder.km_tab_interp, INTERP_LIN_LIN),
        km_tab_ndisc=_ti(builder.km_tab_ndisc),
        km_eout=_tf(builder.km_eout),
        km_p=_tf(builder.km_p),
        km_c=_tf(builder.km_c),
        km_r=_tf(builder.km_r),
        km_a=_tf(builder.km_a),
        corr_e_start=_ti(builder.corr_e_start),
        corr_e_count=_ti(builder.corr_e_count),
        corr_hist_e=_ti(builder.corr_hist_e),
        corr_e=_tf(builder.corr_e),
        corr_tab_start=_ti(builder.corr_tab_start),
        corr_tab_count=_ti(builder.corr_tab_count),
        corr_tab_interp=_ti(builder.corr_tab_interp, INTERP_LIN_LIN),
        corr_tab_ndisc=_ti(builder.corr_tab_ndisc),
        corr_eout=_tf(builder.corr_eout),
        corr_p=_tf(builder.corr_p),
        corr_c=_tf(builder.corr_c),
        corr_mu_start=_ti(builder.corr_mu_start),
        corr_mu_count=_ti(builder.corr_mu_count),
        corr_mu_interp=_ti(builder.corr_mu_interp, INTERP_LIN_LIN),
        corr_mu_x=_tf(builder.corr_mu_x),
        corr_mu_p=_tf(builder.corr_mu_p),
        corr_mu_c=_tf(builder.corr_mu_c),
        nbody_n=_ti(builder.nbody_n, 3),
        nbody_mass_ratio=_tf(builder.nbody_mass_ratio, 1.0),
        nbody_A=_tf(builder.nbody_A, 1.0),
        nbody_Q=_tf(builder.nbody_Q),
        sab_e_max=_tf(builder.sab_e_max),
        sab_awr=_tf(builder.sab_awr, 1.0),
        sab_e_start=_ti(builder.sab_e_start),
        sab_e_count=_ti(builder.sab_e_count),
        sab_n_eout=_ti(builder.sab_n_eout, 1),
        sab_n_mu=_ti(builder.sab_n_mu, 1),
        sab_skewed=_ti(builder.sab_skewed),
        sab_eout_offset=_ti(builder.sab_eout_offset),
        sab_mu_offset=_ti(builder.sab_mu_offset),
        sab_cont_idx=_ti(builder.sab_cont_idx, -1),
        sab_e_in=_tf(builder.sab_e_in),
        sab_xs=_tf(builder.sab_xs),
        sab_e_out=_tf(builder.sab_e_out),
        sab_mu_out=_tf(builder.sab_mu_out),
        sab_c_e_start=_ti(builder.sab_c_e_start),
        sab_c_e_count=_ti(builder.sab_c_e_count, 1),
        sab_c_e_in=_tf(builder.sab_c_e_in),
        sab_c_tab_start=_ti(builder.sab_c_tab_start),
        sab_c_tab_count=_ti(builder.sab_c_tab_count, 1),
        sab_c_tab_mu_start=_ti(builder.sab_c_tab_mu_start),
        sab_c_tab_nmu=_ti(builder.sab_c_tab_nmu, 1),
        sab_c_eout=_tf(builder.sab_c_eout),
        sab_c_p=_tf(builder.sab_c_p),
        sab_c_c=_tf(builder.sab_c_c, 1.0),
        sab_c_mu=_tf(builder.sab_c_mu),
        sab_el_type=_ti(builder.sab_el_type, 0),
        sab_el_start=_ti(builder.sab_el_start, 0),
        sab_el_count=_ti(builder.sab_el_count, 1),
        sab_el_bound=_tf(builder.sab_el_bound, 0.0),
        sab_el_dw=_tf(builder.sab_el_dw, 0.0),
        sab_el_e=_tf(builder.sab_el_e, 0.0),
        sab_el_s=_tf(builder.sab_el_s, 0.0),
        urr_e_start=_ti(builder.urr_e_start),
        urr_e_count=_ti(builder.urr_e_count, 1),
        urr_n_cdf=_ti(builder.urr_n_cdf, 1),
        urr_interp=_ti(builder.urr_interp, INTERP_LIN_LIN),
        urr_mult_smooth=_ti(builder.urr_mult_smooth),
        urr_e_min=_tf(builder.urr_e_min),
        urr_e_max=_tf(builder.urr_e_max),
        urr_tab_offset=_ti(builder.urr_tab_offset),
        urr_inel_thresh=_ti(builder.urr_inel_thresh, -1),
        urr_inel_start=_ti(builder.urr_inel_start),
        urr_inel_count=_ti(builder.urr_inel_count, 1),
        urr_energy=_tf(builder.urr_energy),
        urr_cdf=_tf(builder.urr_cdf, 1.0),
        urr_el=_tf(builder.urr_el),
        urr_fiss=_tf(builder.urr_fiss),
        urr_ng=_tf(builder.urr_ng),
        urr_inel_xs=_tf(builder.urr_inel_xs),
        has_mat_macro=bool(np.any(mat_has_macro != 0)),
        has_sab=(len(builder.sab_e_max) > 0),
        has_sab_cont=(len(builder.sab_c_e_start) > 0),
        has_sab_el=any(t != SAB_EL_NONE for t in builder.sab_el_type),
        has_urr=(len(builder.urr_e_start) > 0),
        has_fission=bool(np.any(nuc_fissionable != 0)),
        has_km=(len(builder.km_e_start) > 0),
        has_corr=(len(builder.corr_e_start) > 0),
        has_nbody=(len(builder.nbody_n) > 0),
        has_kappa_fission=need_kappa_fission,
        has_heating_local=need_heating_local,
    )
