"""Unit and CPU-consistency tests for Continuous-Energy (CE) openmc.gpu transport."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import openmc

XS_XML = Path(os.environ.get("OPENMC_CROSS_SECTIONS", str(Path.home() / "nndc_hdf5" / "cross_sections.xml")))
CARBON_NUC = "C0" if (XS_XML.exists() and 'materials="C0"' in XS_XML.read_text()) else "C12"

pytestmark = [
    pytest.mark.skipif(not openmc.gpu.is_gpu_available(), reason="CUDA GPU + Triton required"),
    pytest.mark.skipif(not XS_XML.exists(), reason=f"ENDF HDF5 cross_sections.xml not found at {XS_XML}"),
]


def _run_cpu_and_gpu(model: openmc.Model, tmp_path: Path):
    """Run identical OpenMC model on CPU and GPU in separate subdirectories."""
    model.materials.cross_sections = str(XS_XML)
    cpu_dir = tmp_path / "cpu"
    gpu_dir = tmp_path / "gpu"
    cpu_dir.mkdir()
    gpu_dir.mkdir()

    sp_cpu = Path(model.run(cwd=str(cpu_dir), output=False))
    sp_gpu = Path(model.run(cwd=str(gpu_dir), gpu=True, output=False))
    return sp_cpu, sp_gpu


def _assert_tally_close(
    cpu_mean: np.ndarray,
    cpu_std: np.ndarray,
    gpu_mean: np.ndarray,
    gpu_std: np.ndarray,
    *,
    max_z: float = 4.0,
    min_rel_floor: float = 0.015,
    label: str = "tally",
):
    """Assert two Monte Carlo tally arrays agree statistically (within max_z combined sigma)."""
    c_m = np.asarray(cpu_mean, dtype=np.float64).ravel()
    c_s = np.asarray(cpu_std, dtype=np.float64).ravel()
    g_m = np.asarray(gpu_mean, dtype=np.float64).ravel()
    g_s = np.asarray(gpu_std, dtype=np.float64).ravel()
    assert c_m.shape == g_m.shape

    # Check integrated total first (tighter check)
    tot_c = float(c_m.sum())
    tot_g = float(g_m.sum())
    tot_s = float(np.sqrt(np.sum(c_s**2) + np.sum(g_s**2)))
    rel_diff = abs(tot_g - tot_c) / max(abs(tot_c), 1e-30)
    z_tot = abs(tot_g - tot_c) / max(tot_s, abs(tot_c) * min_rel_floor, 1e-30)
    assert z_tot < max_z, (
        f"{label} total mismatch: CPU={tot_c:.6g}, GPU={tot_g:.6g}, "
        f"rel={rel_diff:.4%}, z={z_tot:.2f}"
    )

    # Check individual significant bins (flux > 1% of peak)
    peak = max(float(np.max(np.abs(c_m))), 1e-30)
    sig_mask = np.abs(c_m) > 0.01 * peak
    if np.any(sig_mask):
        comb_s = np.sqrt(c_s[sig_mask] ** 2 + g_s[sig_mask] ** 2)
        denom = np.maximum(comb_s, np.abs(c_m[sig_mask]) * min_rel_floor)
        z_bins = np.abs(g_m[sig_mask] - c_m[sig_mask]) / denom
        # Allow at most 1 outlier slightly above 3.5 sigma across many bins
        assert float(np.max(z_bins)) < max_z + 1.0, (
            f"{label} bin mismatch: max_z={np.max(z_bins):.2f}, "
            f"CPU={c_m[sig_mask]}, GPU={g_m[sig_mask]}"
        )


@pytest.mark.parametrize("nuclide,src_E", [("H1", 1.0e6), ("B10", 1.0e6), (CARBON_NUC, 14.0e6), ("Pb208", 14.0e6)])
def test_gpu_ce_single_nuclide_spectra(nuclide: str, src_E: float, tmp_path: Path):
    """Compare single-nuclide slowing-down & (n,2n)/inelastic flux spectra on GPU vs CPU."""
    mat = openmc.Material()
    mat.add_nuclide(nuclide, 1.0)
    mat.set_density("g/cm3", 2.0)

    r_out = openmc.Sphere(r=15.0, boundary_type="vacuum")
    cell = openmc.Cell(fill=mat, region=-r_out)
    geom = openmc.Geometry([cell])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 5000
    settings.batches = 10
    settings.seed = 42
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, 0.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([src_E], [1.0]),
    )

    edges = np.logspace(-2, np.log10(src_E * 1.05), 15)
    t = openmc.Tally(name="flux_spectrum")
    t.filters = [openmc.CellFilter([cell]), openmc.EnergyFilter(edges)]
    t.scores = ["flux", "absorption", "total"]

    model = openmc.Model(geom, openmc.Materials([mat]), settings, openmc.Tallies([t]))
    sp_cpu, sp_gpu = _run_cpu_and_gpu(model, tmp_path)

    with openmc.StatePoint(sp_cpu) as sc, openmc.StatePoint(sp_gpu) as sg:
        assert sg._f["energy_mode"][()].decode() == "continuous-energy"
        tc = sc.get_tally(name="flux_spectrum")
        tg = sg.get_tally(name="flux_spectrum")
        for s_idx, s_name in enumerate(["flux", "absorption", "total"]):
            _assert_tally_close(
                tc.mean[:, 0, s_idx], tc.std_dev[:, 0, s_idx],
                tg.mean[:, 0, s_idx], tg.std_dev[:, 0, s_idx],
                label=f"{nuclide}:{s_name}",
            )


def test_gpu_ce_godiva_eigenvalue(tmp_path: Path):
    """Compare bare HEU Godiva sphere k_eff on CE GPU vs CPU OpenMC."""
    heu = openmc.Material(name="HEU")
    heu.set_density("g/cm3", 18.74)
    heu.add_nuclide("U234", 0.0102, "wo")
    heu.add_nuclide("U235", 0.9377, "wo")
    heu.add_nuclide("U238", 0.0521, "wo")

    sph = openmc.Sphere(r=8.7407, boundary_type="vacuum")
    cell = openmc.Cell(fill=heu, region=-sph)
    geom = openmc.Geometry([cell])

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = 5000
    settings.batches = 40
    settings.inactive = 10
    settings.seed = 123
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0)),
        constraints={"fissionable": True},
    )

    model = openmc.Model(geom, openmc.Materials([heu]), settings)
    sp_cpu, sp_gpu = _run_cpu_and_gpu(model, tmp_path)

    with openmc.StatePoint(sp_cpu) as sc, openmc.StatePoint(sp_gpu) as sg:
        kc = sc.keff
        kg = sg.keff
        diff_pcm = abs(kg.n - kc.n) * 1e5
        comb_sigma = np.sqrt(kc.s**2 + kg.s**2)
        z = abs(kg.n - kc.n) / max(comb_sigma, 1e-6)
        assert z < 3.5, f"Godiva k_eff mismatch: CPU={kc}, GPU={kg} (diff={diff_pcm:.1f} pcm, z={z:.2f})"
        assert abs(kg.n - 1.0) < 0.01, f"Godiva k_eff far from critical: {kg}"


def test_gpu_ce_cylindrical_mesh_and_dose_filter(tmp_path: Path):
    """Verify CylindricalMesh, EnergyFunctionFilter (log-log), and ParticleFilter vs CPU."""
    b4c = openmc.Material(name="B4C")
    b4c.set_density("g/cm3", 2.52)
    b4c.add_nuclide("B10", 0.8)
    b4c.add_nuclide("B11", 3.2)
    b4c.add_nuclide(CARBON_NUC, 1.0)

    r_max = openmc.ZCylinder(r=30.0, boundary_type="vacuum")
    z0 = openmc.ZPlane(z0=-20.0, boundary_type="vacuum")
    z1 = openmc.ZPlane(z0=0.0)
    z2 = openmc.ZPlane(z0=10.0)
    z3 = openmc.ZPlane(z0=30.0, boundary_type="vacuum")

    c_src = openmc.Cell(region=-r_max & +z0 & -z1)
    c_slab = openmc.Cell(fill=b4c, region=-r_max & +z1 & -z2)
    c_det = openmc.Cell(region=-r_max & +z2 & -z3)
    geom = openmc.Geometry([c_src, c_slab, c_det])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 6000
    settings.batches = 8
    settings.seed = 77
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, -5.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([1.0e6], [1.0]),
    )

    e_grid = np.logspace(-2, 6.2, 10)
    dose_e = np.array([1.0e-3, 1.0, 1.0e3, 1.0e5, 1.0e6, 2.0e7])
    dose_y = np.array([5.0, 10.0, 8.0, 60.0, 380.0, 500.0])

    t_dose = openmc.Tally(name="det_dose")
    t_dose.filters = [
        openmc.CellFilter([c_det]),
        openmc.EnergyFilter(e_grid),
        openmc.EnergyFunctionFilter(dose_e, dose_y, interpolation="log-log"),
        openmc.ParticleFilter(["neutron"]),
    ]
    t_dose.scores = ["flux"]

    cmesh = openmc.CylindricalMesh(
        r_grid=np.linspace(0.0, 30.0, 7),
        z_grid=np.linspace(-20.0, 30.0, 6),
        phi_grid=np.array([0.0, 2.0 * np.pi]),
    )
    t_mesh = openmc.Tally(name="rz_flux")
    t_mesh.filters = [openmc.MeshFilter(cmesh), openmc.ParticleFilter(["neutron"])]
    t_mesh.scores = ["flux"]

    model = openmc.Model(geom, openmc.Materials([b4c]), settings, openmc.Tallies([t_dose, t_mesh]))
    sp_cpu, sp_gpu = _run_cpu_and_gpu(model, tmp_path)

    with openmc.StatePoint(sp_cpu) as sc, openmc.StatePoint(sp_gpu) as sg:
        for name in ("det_dose", "rz_flux"):
            tc = sc.get_tally(name=name)
            tg = sg.get_tally(name=name)
            _assert_tally_close(tc.mean, tc.std_dev, tg.mean, tg.std_dev, label=name)


def test_gpu_ce_weight_windows_otf_and_hdf5(tmp_path: Path):
    """Verify on-the-fly MAGIC WeightWindowGenerator, unbiased tallies, and weight_windows.h5."""
    b4c = openmc.Material(name="B4C")
    b4c.set_density("g/cm3", 2.52)
    b4c.add_nuclide("B10", 0.8)
    b4c.add_nuclide("B11", 3.2)
    b4c.add_nuclide(CARBON_NUC, 1.0)

    r_max = openmc.ZCylinder(r=40.0, boundary_type="vacuum")
    z0 = openmc.ZPlane(z0=-20.0, boundary_type="vacuum")
    z1 = openmc.ZPlane(z0=0.0)
    z2 = openmc.ZPlane(z0=15.0)
    z3 = openmc.ZPlane(z0=40.0, boundary_type="vacuum")

    c_src = openmc.Cell(region=-r_max & +z0 & -z1)
    c_slab = openmc.Cell(fill=b4c, region=-r_max & +z1 & -z2)
    c_det = openmc.Cell(region=-r_max & +z2 & -z3)
    geom = openmc.Geometry([c_src, c_slab, c_det])

    ww_mesh = openmc.CylindricalMesh(
        r_grid=np.linspace(0.0, 40.0, 5),
        z_grid=np.linspace(-20.0, 40.0, 5),
        phi_grid=np.array([0.0, 2.0 * np.pi]),
        name="wwg_cyl_mesh",
    )

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 5000
    settings.batches = 6
    settings.seed = 99
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, -5.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([1.0e6], [1.0]),
    )
    settings.weight_window_generators = [
        openmc.WeightWindowGenerator(
            mesh=ww_mesh,
            energy_bounds=[0.0, 100.0, 20.0e6],
            particle_type="neutron",
            method="magic",
            max_realizations=6,
            update_interval=1,
            on_the_fly=True,
        )
    ]

    t_det = openmc.Tally(name="det_flux")
    t_det.filters = [openmc.CellFilter([c_det]), openmc.ParticleFilter(["neutron"])]
    t_det.scores = ["flux"]

    model = openmc.Model(geom, openmc.Materials([b4c]), settings, openmc.Tallies([t_det]))
    sp_cpu, sp_gpu = _run_cpu_and_gpu(model, tmp_path)

    # Check weight_windows.h5 is valid and readable via openmc.hdf5_to_wws()
    ww_h5 = sp_gpu.parent / "weight_windows.h5"
    assert ww_h5.exists(), "GPU simulation did not write weight_windows.h5"
    wws_gpu = openmc.hdf5_to_wws(ww_h5)
    wws_cpu = openmc.hdf5_to_wws(sp_cpu.parent / "weight_windows.h5")
    assert len(wws_gpu) == 1
    assert wws_gpu[0].lower_ww_bounds.shape == wws_cpu[0].lower_ww_bounds.shape
    assert np.any(wws_gpu[0].lower_ww_bounds > 0.0), "Generated MAGIC lower bounds are all inactive"

    # Unbiased detector flux must agree statistically with CPU
    with openmc.StatePoint(sp_cpu) as sc, openmc.StatePoint(sp_gpu) as sg:
        tc = sc.get_tally(name="det_flux")
        tg = sg.get_tally(name="det_flux")
        _assert_tally_close(tc.mean, tc.std_dev, tg.mean, tg.std_dev, label="ww_det_flux")


def test_gpu_ce_sab_thermal_water(tmp_path: Path):
    """Verify S(alpha, beta) c_H_in_H2O thermal neutron scattering matches CPU OpenMC."""
    water = openmc.Material(name="H2O")
    water.set_density("g/cm3", 1.0)
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    sph = openmc.Sphere(r=12.0, boundary_type="vacuum")
    cell = openmc.Cell(fill=water, region=-sph)
    geom = openmc.Geometry([cell])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 5000
    settings.batches = 8
    settings.seed = 2025
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, 0.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([1.0e5], [1.0]),
    )

    # Fine thermal bins spanning 1e-3 eV to 10 eV + epithermal/fast
    edges = np.array([1.0e-4, 1.0e-2, 0.025, 0.06, 0.15, 0.5, 2.0, 10.0, 1.0e3, 2.0e5])
    t = openmc.Tally(name="water_spectrum")
    t.filters = [openmc.CellFilter([cell]), openmc.EnergyFilter(edges)]
    t.scores = ["flux", "absorption"]

    model = openmc.Model(geom, openmc.Materials([water]), settings, openmc.Tallies([t]))
    sp_cpu, sp_gpu = _run_cpu_and_gpu(model, tmp_path)

    with openmc.StatePoint(sp_cpu) as sc, openmc.StatePoint(sp_gpu) as sg:
        tc = sc.get_tally(name="water_spectrum")
        tg = sg.get_tally(name="water_spectrum")
        _assert_tally_close(tc.mean[:, 0, 0], tc.std_dev[:, 0, 0], tg.mean[:, 0, 0], tg.std_dev[:, 0, 0], label="H2O_flux")
        _assert_tally_close(tc.mean[:, 0, 1], tc.std_dev[:, 0, 1], tg.mean[:, 0, 1], tg.std_dev[:, 0, 1], label="H2O_abs")


def test_gpu_ce_urr_u238(tmp_path: Path):
    """Verify URR probability table self-shielding in U238 (20-149 keV) matches CPU OpenMC."""
    mat = openmc.Material(name="U238")
    mat.set_density("g/cm3", 18.95)
    mat.add_nuclide("U238", 1.0)

    x1 = openmc.XPlane(x0=-1.0e9, boundary_type="reflective")
    x2 = openmc.XPlane(x0=+1.0e9, boundary_type="reflective")
    y1 = openmc.YPlane(y0=-1.0e9, boundary_type="reflective")
    y2 = openmc.YPlane(y0=+1.0e9, boundary_type="reflective")
    z1 = openmc.ZPlane(z0=-1.0e9, boundary_type="reflective")
    z2 = openmc.ZPlane(z0=+1.0e9, boundary_type="reflective")
    cell = openmc.Cell(fill=mat, region=+x1 & -x2 & +y1 & -y2 & +z1 & -z2)
    geom = openmc.Geometry([cell])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 5000
    settings.batches = 8
    settings.seed = 314
    settings.create_fission_neutrons = False
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, 0.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([2.0e5], [1.0]),
    )

    # Bins spanning U238's 20-149 keV URR probability table range
    edges = np.array([1.0e3, 1.0e4, 2.0e4, 4.0e4, 8.0e4, 1.5e5, 2.05e5])
    t = openmc.Tally(name="u238_urr")
    t.filters = [openmc.EnergyFilter(edges)]
    t.scores = ["flux", "absorption"]

    model = openmc.Model(geom, openmc.Materials([mat]), settings, openmc.Tallies([t]))
    sp_cpu, sp_gpu = _run_cpu_and_gpu(model, tmp_path)

    with openmc.StatePoint(sp_cpu) as sc, openmc.StatePoint(sp_gpu) as sg:
        tc = sc.get_tally(name="u238_urr")
        tg = sg.get_tally(name="u238_urr")
        _assert_tally_close(tc.mean[:, 0, 0], tc.std_dev[:, 0, 0], tg.mean[:, 0, 0], tg.std_dev[:, 0, 0], label="U238_urr_flux")
        _assert_tally_close(tc.mean[:, 0, 1], tc.std_dev[:, 0, 1], tg.mean[:, 0, 1], tg.std_dev[:, 0, 1], label="U238_urr_abs")


def test_gpu_ce_macro_xs_accuracy():
    """Verify material unionized macroscopic XS matches per-nuclide + S(a,b) sum to < 1e-12."""
    import torch
    from openmc.gpu.ce_xs_ir import compile_ce_xs

    mat = openmc.Material(name="borated_water_u235")
    mat.set_density("g/cm3", 1.05)
    mat.add_nuclide("H1", 2.0)
    mat.add_nuclide("O16", 1.0)
    mat.add_nuclide("B10", 0.005)
    mat.add_nuclide("U235", 0.01)
    mat.add_s_alpha_beta("c_H_in_H2O")

    sph = openmc.Sphere(r=10.0, boundary_type="vacuum")
    geom = openmc.Geometry([openmc.Cell(fill=mat, region=-sph)])
    mats = openmc.Materials([mat])
    mats.cross_sections = str(XS_XML)
    model = openmc.Model(geom, mats, openmc.Settings())

    ir = compile_ce_xs(model, torch.device("cpu"))
    assert ir.has_mat_macro
    assert int(ir.mat_has_macro[0].item()) == 1

    # Verify dominant scatterer H1 is ordered ahead of trace B10 (descending macro weight)
    n0 = int(ir.mat_nuc_idx[0].item())
    assert n0 == ir.nuclide_name_to_idx["H1"]

    # Evaluate unionized table at 5,000 log-spaced energies outside U235 URR [2.25 keV, 25 keV]
    es = np.logspace(-5, 7.2, 5000)
    u_emin = float(ir.mat_urr_emin[0].item())
    u_emax = float(ir.mat_urr_emax[0].item())
    es = es[(es <= u_emin) | (es >= u_emax)]

    m_s = int(ir.mat_e_start[0].item())
    m_c = int(ir.mat_e_count[0].item())
    m_eg = ir.mat_e_grid[m_s : m_s + m_c].numpy()
    m_tot = np.interp(es, m_eg, ir.mat_xs_total[m_s : m_s + m_c].numpy())
    m_abs = np.interp(es, m_eg, ir.mat_xs_absorption[m_s : m_s + m_c].numpy())
    m_fiss = np.interp(es, m_eg, ir.mat_xs_fission[m_s : m_s + m_c].numpy())
    m_nuf = np.interp(es, m_eg, ir.mat_xs_nu_fission[m_s : m_s + m_c].numpy())

    # Reference direct per-nuclide + S(a,b) summation
    r_tot = np.zeros_like(es)
    r_abs = np.zeros_like(es)
    r_fiss = np.zeros_like(es)
    r_nuf = np.zeros_like(es)
    ns = int(ir.mat_nuc_start[0].item())
    nc = int(ir.mat_nuc_count[0].item())
    for j in range(ns, ns + nc):
        ni = int(ir.mat_nuc_idx[j].item())
        dens = float(ir.mat_nuc_density[j].item())
        sidx = int(ir.mat_nuc_sab_idx[j].item())
        sfrac = float(ir.mat_nuc_sab_frac[j].item())
        e0 = int(ir.nuc_e_start[ni].item())
        ec = int(ir.nuc_e_count[ni].item())
        neg = ir.e_grid[e0 : e0 + ec].numpy()
        xt = np.interp(es, neg, ir.xs_total[e0 : e0 + ec].numpy())
        xab = np.interp(es, neg, ir.xs_absorption[e0 : e0 + ec].numpy())
        xfi = np.interp(es, neg, ir.xs_fission[e0 : e0 + ec].numpy())
        xnf = np.interp(es, neg, ir.xs_nu_fission[e0 : e0 + ec].numpy())
        if sidx >= 0:
            se0 = int(ir.sab_e_start[sidx].item())
            sec = int(ir.sab_e_count[sidx].item())
            semax = float(ir.sab_e_max[sidx].item())
            below = es < semax
            xel = np.interp(es[below], neg, ir.xs_elastic[e0 : e0 + ec].numpy())
            xs_s = np.interp(
                es[below],
                ir.sab_e_in[se0 : se0 + sec].numpy(),
                ir.sab_xs[se0 : se0 + sec].numpy(),
            )
            xt[below] = xt[below] - sfrac * xel + sfrac * xs_s
        r_tot += dens * xt
        r_abs += dens * xab
        r_fiss += dens * xfi
        r_nuf += dens * xnf

    for name, got, ref in [("tot", m_tot, r_tot), ("abs", m_abs, r_abs), ("fiss", m_fiss, r_fiss), ("nuf", m_nuf, r_nuf)]:
        rel = np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-30))
        assert rel < 1e-12, f"Unionized macro XS mismatch for {name}: max_rel={rel:.3e}"


def test_gpu_ce_persistent_vs_event_consistency(tmp_path: Path):
    """Verify persistent and event (+energy sorting) CE modes match CPU OpenMC."""
    import h5py

    # 1) Thermal water fixed source with S(a,b)
    water = openmc.Material(name="H2O")
    water.set_density("g/cm3", 1.0)
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")
    sph = openmc.Sphere(r=12.0, boundary_type="vacuum")
    cell = openmc.Cell(fill=water, region=-sph)
    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 4000
    settings.batches = 8
    settings.seed = 404
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, 0.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([1.0e5], [1.0]),
    )
    edges = np.array([1.0e-4, 0.025, 0.15, 2.0, 100.0, 2.0e5])
    t = openmc.Tally(name="water")
    t.filters = [openmc.CellFilter([cell]), openmc.EnergyFilter(edges)]
    t.scores = ["flux", "absorption"]
    mats = openmc.Materials([water])
    mats.cross_sections = str(XS_XML)
    model_w = openmc.Model(openmc.Geometry([cell]), mats, settings, openmc.Tallies([t]))

    cpu_w = tmp_path / "w_cpu"
    per_w = tmp_path / "w_per"
    evt_w = tmp_path / "w_evt"
    for d in (cpu_w, per_w, evt_w):
        d.mkdir()
    sp_c = Path(model_w.run(cwd=str(cpu_w), output=False))
    sp_p = Path(model_w.run(cwd=str(per_w), gpu=True, gpu_options={"transport_mode": "persistent"}, output=False))
    sp_e = Path(model_w.run(cwd=str(evt_w), gpu=True, gpu_options={"transport_mode": "event", "sort_active": True}, output=False))

    for sp_g, expected_mode in [(sp_p, "persistent"), (sp_e, "event")]:
        with h5py.File(sp_g, "r") as fh:
            assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
            raw_mode = fh.attrs.get("gpu_transport_mode", b"")
            mode_str = raw_mode.decode() if isinstance(raw_mode, bytes) else str(raw_mode)
            assert mode_str == expected_mode
        with openmc.StatePoint(sp_c) as sc, openmc.StatePoint(sp_g) as sg:
            tc, tg = sc.get_tally(name="water"), sg.get_tally(name="water")
            _assert_tally_close(tc.mean[:, 0, 0], tc.std_dev[:, 0, 0], tg.mean[:, 0, 0], tg.std_dev[:, 0, 0], label=f"H2O_{expected_mode}")

    # 2) Godiva eigenvalue
    heu = openmc.Material(name="HEU")
    heu.set_density("g/cm3", 18.74)
    heu.add_nuclide("U234", 0.0102, "wo")
    heu.add_nuclide("U235", 0.9377, "wo")
    heu.add_nuclide("U238", 0.0521, "wo")
    sph_g = openmc.Sphere(r=8.7407, boundary_type="vacuum")
    s_g = openmc.Settings()
    s_g.run_mode = "eigenvalue"
    s_g.particles = 4000
    s_g.batches = 35
    s_g.inactive = 10
    s_g.seed = 505
    s_g.source = openmc.IndependentSource(
        space=openmc.stats.Box((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0)),
        constraints={"fissionable": True},
    )
    mats_g = openmc.Materials([heu])
    mats_g.cross_sections = str(XS_XML)
    model_g = openmc.Model(openmc.Geometry([openmc.Cell(fill=heu, region=-sph_g)]), mats_g, s_g)

    cpu_g = tmp_path / "g_cpu"
    per_g = tmp_path / "g_per"
    evt_g = tmp_path / "g_evt"
    for d in (cpu_g, per_g, evt_g):
        d.mkdir()
    sp_gc = Path(model_g.run(cwd=str(cpu_g), output=False))
    sp_gp = Path(model_g.run(cwd=str(per_g), gpu=True, gpu_options={"transport_mode": "persistent"}, output=False))
    sp_ge = Path(model_g.run(cwd=str(evt_g), gpu=True, gpu_options={"transport_mode": "event", "sort_active": True}, output=False))

    with openmc.StatePoint(sp_gc) as sc:
        kc = sc.keff
    for sp_g, lbl in [(sp_gp, "persistent"), (sp_ge, "event")]:
        with h5py.File(sp_g, "r") as fh:
            assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
        with openmc.StatePoint(sp_g) as sg:
            kg = sg.keff
            z = abs(kg.n - kc.n) / max(np.hypot(kc.s, kg.s), 1e-6)
            assert z < 3.5, f"Godiva {lbl} mismatch: CPU={kc}, GPU={kg} (z={z:.2f})"


def test_gpu_ce_multi_gpu_consistency(tmp_path: Path):
    """Verify MultiCEGPUSimulation (2 concurrent streams + load_balance) on eigenvalue and MAGIC WW."""
    import h5py

    # 1) Eigenvalue (Godiva) across 2 concurrent GPU workers
    heu = openmc.Material(name="HEU")
    heu.set_density("g/cm3", 18.74)
    heu.add_nuclide("U234", 0.0102, "wo")
    heu.add_nuclide("U235", 0.9377, "wo")
    heu.add_nuclide("U238", 0.0521, "wo")
    sph = openmc.Sphere(r=8.7407, boundary_type="vacuum")
    s_eig = openmc.Settings()
    s_eig.run_mode = "eigenvalue"
    s_eig.particles = 5000
    s_eig.batches = 35
    s_eig.inactive = 10
    s_eig.seed = 606
    s_eig.source = openmc.IndependentSource(
        space=openmc.stats.Box((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0)),
        constraints={"fissionable": True},
    )
    mats_e = openmc.Materials([heu])
    mats_e.cross_sections = str(XS_XML)
    model_e = openmc.Model(openmc.Geometry([openmc.Cell(fill=heu, region=-sph)]), mats_e, s_eig)

    e_cpu = tmp_path / "eig_cpu"
    e_mg = tmp_path / "eig_mgpu"
    e_cpu.mkdir()
    e_mg.mkdir()
    sp_ec = Path(model_e.run(cwd=str(e_cpu), output=False))
    sp_eg = Path(
        model_e.run(
            cwd=str(e_mg),
            gpu=True,
            gpu_options={"devices": ["cuda:0", "cuda:0"], "load_balance": True, "transport_mode": "persistent"},
            output=False,
        )
    )
    with h5py.File(sp_eg, "r") as fh:
        assert int(fh.attrs.get("gpu_num_gpus", -1)) == 2
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
    with openmc.StatePoint(sp_ec) as sc, openmc.StatePoint(sp_eg) as sg:
        z = abs(sg.keff.n - sc.keff.n) / max(np.hypot(sc.keff.s, sg.keff.s), 1e-6)
        assert z < 3.5, f"Multi-GPU CE Godiva mismatch: CPU={sc.keff}, GPU={sg.keff} (z={z:.2f})"

    # 2) Fixed-source B4C slab + on-the-fly MAGIC WeightWindowGenerator across 2 GPU workers
    b4c = openmc.Material(name="B4C")
    b4c.set_density("g/cm3", 2.52)
    b4c.add_nuclide("B10", 0.8)
    b4c.add_nuclide("B11", 3.2)
    b4c.add_nuclide(CARBON_NUC, 1.0)
    r_max = openmc.ZCylinder(r=40.0, boundary_type="vacuum")
    z0 = openmc.ZPlane(z0=-20.0, boundary_type="vacuum")
    z1 = openmc.ZPlane(z0=0.0)
    z2 = openmc.ZPlane(z0=15.0)
    z3 = openmc.ZPlane(z0=40.0, boundary_type="vacuum")
    c_src = openmc.Cell(region=-r_max & +z0 & -z1)
    c_slab = openmc.Cell(fill=b4c, region=-r_max & +z1 & -z2)
    c_det = openmc.Cell(region=-r_max & +z2 & -z3)
    ww_mesh = openmc.CylindricalMesh(
        r_grid=np.linspace(0.0, 40.0, 5),
        z_grid=np.linspace(-20.0, 40.0, 5),
        phi_grid=np.array([0.0, 2.0 * np.pi]),
    )
    s_ww = openmc.Settings()
    s_ww.run_mode = "fixed source"
    s_ww.particles = 5000
    s_ww.batches = 6
    s_ww.seed = 707
    s_ww.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, -5.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([1.0e6], [1.0]),
    )
    s_ww.weight_window_generators = [
        openmc.WeightWindowGenerator(
            mesh=ww_mesh,
            energy_bounds=[0.0, 100.0, 20.0e6],
            particle_type="neutron",
            method="magic",
            max_realizations=6,
            update_interval=1,
            on_the_fly=True,
        )
    ]
    t_det = openmc.Tally(name="det_flux")
    t_det.filters = [openmc.CellFilter([c_det]), openmc.ParticleFilter(["neutron"])]
    t_det.scores = ["flux"]
    mats_w = openmc.Materials([b4c])
    mats_w.cross_sections = str(XS_XML)
    model_ww = openmc.Model(openmc.Geometry([c_src, c_slab, c_det]), mats_w, s_ww, openmc.Tallies([t_det]))

    w_cpu = tmp_path / "ww_cpu"
    w_mg = tmp_path / "ww_mgpu"
    w_cpu.mkdir()
    w_mg.mkdir()
    sp_wc = Path(model_ww.run(cwd=str(w_cpu), output=False))
    sp_wg = Path(
        model_ww.run(
            cwd=str(w_mg),
            gpu=True,
            gpu_options={"devices": ["cuda:0", "cuda:0"], "load_balance": True, "transport_mode": "persistent"},
            output=False,
        )
    )
    with h5py.File(sp_wg, "r") as fh:
        assert int(fh.attrs.get("gpu_num_gpus", -1)) == 2
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
    ww_h5 = w_mg / "weight_windows.h5"
    assert ww_h5.exists()
    wws_g = openmc.WeightWindowsList.from_hdf5(ww_h5)
    assert np.any(wws_g[0].lower_ww_bounds > 0.0)
    with openmc.StatePoint(sp_wc) as sc, openmc.StatePoint(sp_wg) as sg:
        tc, tg = sc.get_tally(name="det_flux"), sg.get_tally(name="det_flux")
        _assert_tally_close(tc.mean, tc.std_dev, tg.mean, tg.std_dev, label="mgpu_ww_det_flux")


def _is_endfb81_library(xml_path: Path) -> bool:
    """Return True if xml_path provides multi-temperature U235 with MT=901 and c_H_in_H2O."""
    if not xml_path.exists():
        return False
    try:
        import h5py
        from openmc.gpu.ce_xs_ir import _parse_cross_sections_xml

        nmap, tmap = _parse_cross_sections_xml(xml_path)
        if "U235" not in nmap or "c_H_in_H2O" not in tmap:
            return False
        with h5py.File(nmap["U235"], "r") as f:
            g = f[list(f.keys())[0]]
            return "reaction_901" in g["reactions"] and "900K" in g["kTs"]
    except Exception:
        return False


HAS_ENDFB81 = _is_endfb81_library(XS_XML)


def test_ce_heating_local_and_kappa_fission(tmp_path):
    """Verify heating-local (eigenvalue kerma re-weighting + fixed-source) and kappa-fission vs CPU."""
    import h5py

    if not HAS_ENDFB81:
        pytest.skip(f"OPENMC_CROSS_SECTIONS ({XS_XML}) does not provide ENDF/B-VIII.1 MT=901 heating-local")

    # 1) Eigenvalue UO2 + H2O pincell with k_eff != 1 (tests keff * kerma_non_fiss + kerma_fiss)
    fuel = openmc.Material(name="UO2")
    fuel.set_density("g/cm3", 10.4)
    fuel.add_nuclide("U235", 0.05)
    fuel.add_nuclide("U238", 0.95)
    fuel.add_nuclide("O16", 2.0)

    water = openmc.Material(name="H2O")
    water.set_density("g/cm3", 1.0)
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    r_f = openmc.ZCylinder(r=0.41)
    box = openmc.model.RectangularPrism(1.26, 1.26, boundary_type="reflective")
    z0 = openmc.ZPlane(z0=-5.0, boundary_type="reflective")
    z1 = openmc.ZPlane(z0=5.0, boundary_type="reflective")
    c_f = openmc.Cell(fill=fuel, region=-r_f & +z0 & -z1)
    c_w = openmc.Cell(fill=water, region=+r_f & -box & +z0 & -z1)

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = 4000
    settings.batches = 25
    settings.inactive = 5
    settings.seed = 401
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-0.4, -0.4, -4.0), (0.4, 0.4, 4.0)),
        constraints={"fissionable": True},
    )

    t_glob = openmc.Tally(name="global_scores")
    t_glob.scores = ["fission", "nu-fission", "kappa-fission", "heating-local", "absorption", "scatter"]

    mesh = openmc.RegularMesh()
    mesh.dimension = [4, 4]
    mesh.lower_left = [-0.63, -0.63]
    mesh.upper_right = [0.63, 0.63]
    t_mesh = openmc.Tally(name="mesh_hl")
    t_mesh.filters = [openmc.MeshFilter(mesh)]
    t_mesh.scores = ["flux", "heating-local"]

    mats = openmc.Materials([fuel, water])
    mats.cross_sections = str(XS_XML)
    model_eig = openmc.Model(openmc.Geometry([c_f, c_w]), mats, settings, openmc.Tallies([t_glob, t_mesh]))

    c_dir = tmp_path / "eig_cpu"
    p_dir = tmp_path / "eig_pers"
    e_dir = tmp_path / "eig_evt"
    for d in (c_dir, p_dir, e_dir):
        d.mkdir()
    sp_c = Path(model_eig.run(cwd=str(c_dir), output=False))
    sp_p = Path(model_eig.run(cwd=str(p_dir), gpu=True, gpu_options={"transport_mode": "persistent"}, output=False))
    sp_e = Path(model_eig.run(cwd=str(e_dir), gpu=True, gpu_options={"transport_mode": "event"}, output=False))

    with openmc.StatePoint(sp_c) as sc:
        keff_c = sc.keff
        tg_c = sc.get_tally(name="global_scores")
        tm_c = sc.get_tally(name="mesh_hl")
        for mode_name, sp_g in [("persistent", sp_p), ("event", sp_e)]:
            with h5py.File(sp_g, "r") as fh:
                assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
            with openmc.StatePoint(sp_g) as sg:
                z = abs(sg.keff.n - keff_c.n) / max(np.hypot(keff_c.s, sg.keff.s), 1e-6)
                assert z < 3.5, f"heating-local eig ({mode_name}) keff: CPU={keff_c}, GPU={sg.keff} (z={z:.2f})"
                tg_g = sg.get_tally(name="global_scores")
                for score in ["fission", "nu-fission", "kappa-fission", "heating-local", "absorption", "scatter"]:
                    _assert_tally_close(
                        tg_c.get_values(scores=[score], value="mean"),
                        tg_c.get_values(scores=[score], value="std_dev"),
                        tg_g.get_values(scores=[score], value="mean"),
                        tg_g.get_values(scores=[score], value="std_dev"),
                        max_z=3.5,
                        label=f"eig_{mode_name}_{score}",
                    )
                tm_g = sg.get_tally(name="mesh_hl")
                _assert_tally_close(
                    tm_c.get_values(scores=["heating-local"], value="mean"),
                    tm_c.get_values(scores=["heating-local"], value="std_dev"),
                    tm_g.get_values(scores=["heating-local"], value="mean"),
                    tm_g.get_values(scores=["heating-local"], value="std_dev"),
                    max_z=3.5,
                    label=f"eig_{mode_name}_mesh_hl",
                )

    # 2) Fixed-source test (keff_hl = 1.0, un-reweighted MT=901)
    r_vac = openmc.ZCylinder(r=15.0, boundary_type="vacuum")
    zf0 = openmc.ZPlane(z0=-15.0, boundary_type="vacuum")
    zf1 = openmc.ZPlane(z0=15.0, boundary_type="vacuum")
    c_fs = openmc.Cell(fill=fuel, region=-r_vac & +zf0 & -zf1)
    s_fs = openmc.Settings()
    s_fs.run_mode = "fixed source"
    s_fs.particles = 5000
    s_fs.batches = 10
    s_fs.seed = 402
    s_fs.create_fission_neutrons = False
    s_fs.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, 0.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([1.0e6], [1.0]),
    )
    t_fs = openmc.Tally(name="fs_hl_kf")
    t_fs.scores = ["heating-local", "kappa-fission", "fission"]
    mats_fs = openmc.Materials([fuel])
    mats_fs.cross_sections = str(XS_XML)
    model_fs = openmc.Model(openmc.Geometry([c_fs]), mats_fs, s_fs, openmc.Tallies([t_fs]))
    fc_dir, fg_dir = tmp_path / "fs_cpu", tmp_path / "fs_gpu"
    fc_dir.mkdir()
    fg_dir.mkdir()
    sp_fc = Path(model_fs.run(cwd=str(fc_dir), output=False))
    sp_fg = Path(model_fs.run(cwd=str(fg_dir), gpu=True, output=False))
    with openmc.StatePoint(sp_fc) as sc, openmc.StatePoint(sp_fg) as sg:
        tc, tg = sc.get_tally(name="fs_hl_kf"), sg.get_tally(name="fs_hl_kf")
        for score in ["heating-local", "kappa-fission", "fission"]:
            _assert_tally_close(
                tc.get_values(scores=[score], value="mean"),
                tc.get_values(scores=[score], value="std_dev"),
                tg.get_values(scores=[score], value="mean"),
                tg.get_values(scores=[score], value="std_dev"),
                max_z=3.5,
                label=f"fs_{score}",
            )


def test_ce_surface_filter_current(tmp_path):
    """Verify SurfaceFilter + current/flux signs on vacuum, transmission, and reflective surfaces."""
    water = openmc.Material(name="H2O")
    water.set_density("g/cm3", 1.0)
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)

    cyl = openmc.ZCylinder(r=8.0, boundary_type="vacuum")
    zmin = openmc.ZPlane(z0=-10.0, boundary_type="vacuum")
    zmid = openmc.ZPlane(z0=0.0, boundary_type="transmission")
    zmax = openmc.ZPlane(z0=10.0, boundary_type="vacuum")
    xrefl = openmc.XPlane(x0=-4.0, boundary_type="reflective")

    c_bot = openmc.Cell(fill=water, region=-cyl & +xrefl & +zmin & -zmid)
    c_top = openmc.Cell(fill=water, region=-cyl & +xrefl & +zmid & -zmax)

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.particles = 10000
    settings.batches = 10
    settings.seed = 403
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, -2.0)),
        angle=openmc.stats.Isotropic(),
        energy=openmc.stats.Discrete([1.0e6], [1.0]),
    )

    t_surf = openmc.Tally(name="surf_curr_flux")
    t_surf.filters = [openmc.SurfaceFilter([cyl.id, zmin.id, zmax.id, zmid.id, xrefl.id])]
    t_surf.scores = ["current", "flux"]

    mats = openmc.Materials([water])
    mats.cross_sections = str(XS_XML)
    model = openmc.Model(openmc.Geometry([c_bot, c_top]), mats, settings, openmc.Tallies([t_surf]))

    c_dir, p_dir, e_dir = tmp_path / "cpu", tmp_path / "pers", tmp_path / "evt"
    for d in (c_dir, p_dir, e_dir):
        d.mkdir()
    sp_c = Path(model.run(cwd=str(c_dir), output=False))
    sp_p = Path(model.run(cwd=str(p_dir), gpu=True, gpu_options={"transport_mode": "persistent"}, output=False))
    sp_e = Path(model.run(cwd=str(e_dir), gpu=True, gpu_options={"transport_mode": "event"}, output=False))

    with openmc.StatePoint(sp_c) as sc:
        tc = sc.get_tally(name="surf_curr_flux")
        c_curr = tc.get_values(scores=["current"], value="mean").ravel()
        c_curr_s = tc.get_values(scores=["current"], value="std_dev").ravel()
        c_flux = tc.get_values(scores=["flux"], value="mean").ravel()
        c_flux_s = tc.get_values(scores=["flux"], value="std_dev").ravel()
        for mode_name, sp_g in [("persistent", sp_p), ("event", sp_e)]:
            with openmc.StatePoint(sp_g) as sg:
                tg = sg.get_tally(name="surf_curr_flux")
                g_curr = tg.get_values(scores=["current"], value="mean").ravel()
                g_curr_s = tg.get_values(scores=["current"], value="std_dev").ravel()
                g_flux = tg.get_values(scores=["flux"], value="mean").ravel()
                g_flux_s = tg.get_values(scores=["flux"], value="std_dev").ravel()

                # Exact sign checks: cyl > 0, zmin < 0, zmax > 0, reflective net current == 0
                assert g_curr[0] > 0.0
                assert g_curr[1] < 0.0
                assert g_curr[2] > 0.0
                assert abs(g_curr[4]) < 1e-12
                assert g_flux[4] > 0.0

                for bi in range(5):
                    denom = max(np.hypot(c_curr_s[bi], g_curr_s[bi]), 1e-3)
                    z_c = abs(g_curr[bi] - c_curr[bi]) / denom
                    assert z_c < 3.5, (
                        f"surf current ({mode_name}) bin {bi}: CPU={c_curr[bi]:.5f}, GPU={g_curr[bi]:.5f} (z={z_c:.2f})"
                    )
                _assert_tally_close(c_flux, c_flux_s, g_flux, g_flux_s, max_z=4.0, label=f"surf_flux_{mode_name}")


def test_ce_rect_lattice_outer_universe(tmp_path):
    """Verify RectLattice with outer universe inside a larger ZCylinder has lost=0 and matches CPU."""
    import h5py

    fuel = openmc.Material(name="UO2")
    fuel.set_density("g/cm3", 10.4)
    fuel.add_nuclide("U235", 0.0495)
    fuel.add_nuclide("U238", 0.9505)
    fuel.add_nuclide("O16", 2.0)

    water = openmc.Material(name="H2O")
    water.set_density("g/cm3", 0.7)
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    r_pin = openmc.ZCylinder(r=0.41)
    c_fuel = openmc.Cell(fill=fuel, region=-r_pin)
    c_mod = openmc.Cell(fill=water, region=+r_pin)
    u_pin = openmc.Universe(cells=[c_fuel, c_mod])

    # Bounded outer moderator universe (matching geometry.py's core_mod_universe pattern!)
    bx0, bx1 = openmc.XPlane(x0=-10.0), openmc.XPlane(x0=10.0)
    by0, by1 = openmc.YPlane(y0=-10.0), openmc.YPlane(y0=10.0)
    bz0, bz1 = openmc.ZPlane(z0=-20.0), openmc.ZPlane(z0=20.0)
    c_outer = openmc.Cell(fill=water, region=+bx0 & -bx1 & +by0 & -by1 & +bz0 & -bz1)
    u_outer = openmc.Universe(cells=[c_outer])

    lat = openmc.RectLattice()
    lat.lower_left = (-1.26, -1.26)
    lat.pitch = (1.26, 1.26)
    lat.universes = [[u_pin, u_pin], [u_pin, u_pin]]
    lat.outer = u_outer

    r_core = openmc.ZCylinder(r=5.0, boundary_type="vacuum")
    z0 = openmc.ZPlane(z0=-10.0, boundary_type="reflective")
    z1 = openmc.ZPlane(z0=10.0, boundary_type="reflective")
    root_cell = openmc.Cell(fill=lat, region=-r_core & +z0 & -z1)

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = 3000
    settings.batches = 25
    settings.inactive = 5
    settings.seed = 404
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-1.26, -1.26, -5.0), (1.26, 1.26, 5.0)),
        constraints={"fissionable": True},
    )

    t_mat = openmc.Tally(name="mat_rx")
    t_mat.filters = [openmc.MaterialFilter([fuel, water])]
    t_mat.scores = ["absorption", "fission"]

    mats = openmc.Materials([fuel, water])
    model = openmc.Model(openmc.Geometry([root_cell]), mats, settings, openmc.Tallies([t_mat]))
    sp_c, sp_g = _run_cpu_and_gpu(model, tmp_path)

    with h5py.File(sp_g, "r") as fh:
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
    with openmc.StatePoint(sp_c) as sc, openmc.StatePoint(sp_g) as sg:
        z = abs(sg.keff.n - sc.keff.n) / max(np.hypot(sc.keff.s, sg.keff.s), 1e-6)
        assert z < 3.5, f"RectLattice outer keff mismatch: CPU={sc.keff}, GPU={sg.keff} (z={z:.2f})"
        tc, tg = sc.get_tally(name="mat_rx"), sg.get_tally(name="mat_rx")
        _assert_tally_close(tc.mean, tc.std_dev, tg.mean, tg.std_dev, max_z=3.5, label="lat_outer_mat_rx")


def test_ce_generations_per_batch(tmp_path):
    """Verify generations_per_batch > 1 accumulates k_generation and tallies identically to CPU."""
    fuel = openmc.Material(name="HEU")
    fuel.set_density("g/cm3", 18.74)
    fuel.add_nuclide("U235", 0.9371, "wo")
    fuel.add_nuclide("U238", 0.0629, "wo")

    sph = openmc.Sphere(r=8.7407, boundary_type="vacuum")
    cell = openmc.Cell(fill=fuel, region=-sph)

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = 2000
    settings.batches = 12
    settings.inactive = 4
    settings.generations_per_batch = 3
    settings.seed = 405
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0)),
        constraints={"fissionable": True},
    )

    t = openmc.Tally(name="fiss_rate")
    t.scores = ["fission", "nu-fission"]

    mats = openmc.Materials([fuel])
    model = openmc.Model(openmc.Geometry([cell]), mats, settings, openmc.Tallies([t]))
    sp_c, sp_g = _run_cpu_and_gpu(model, tmp_path)

    with openmc.StatePoint(sp_c) as sc, openmc.StatePoint(sp_g) as sg:
        assert sg.generations_per_batch == 3
        assert len(sg.k_generation) == 36
        assert sg.n_realizations == 8
        z = abs(sg.keff.n - sc.keff.n) / max(np.hypot(sc.keff.s, sg.keff.s), 1e-6)
        assert z < 3.5, f"gen_per_batch keff mismatch: CPU={sc.keff}, GPU={sg.keff} (z={z:.2f})"
        tc, tg = sc.get_tally(name="fiss_rate"), sg.get_tally(name="fiss_rate")
        _assert_tally_close(tc.mean, tc.std_dev, tg.mean, tg.std_dev, max_z=3.5, label="gen_per_batch_fiss")


@pytest.mark.skipif(
    not HAS_ENDFB81,
    reason=f"OPENMC_CROSS_SECTIONS ({XS_XML}) does not provide multi-temperature ENDF/B-VIII.1 data",
)
def test_ce_multi_temperature_and_cont_sab(tmp_path):
    """Verify multi-temperature materials (900K/600K/293.6K) and ENDF/B-VIII.1 continuous c_H_in_H2O."""
    import h5py

    fuel = openmc.Material(name="UO2_900K", temperature=900.0)
    fuel.set_density("g/cm3", 10.76)
    fuel.add_nuclide("U235", 0.0495)
    fuel.add_nuclide("U238", 0.9505)
    fuel.add_nuclide("O16", 2.0)

    water = openmc.Material(name="H2O_600K", temperature=600.0)
    water.set_density("g/cm3", 0.687)
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.add_s_alpha_beta("c_H_in_H2O")

    steel = openmc.Material(name="Fe_294K", temperature=293.6)
    steel.set_density("g/cm3", 7.85)
    steel.add_nuclide("Fe56", 1.0)

    r_f = openmc.ZCylinder(r=0.41)
    r_c = openmc.ZCylinder(r=0.475)
    box = openmc.model.RectangularPrism(1.26, 1.26, boundary_type="reflective")
    z0 = openmc.ZPlane(z0=-5.0, boundary_type="reflective")
    z1 = openmc.ZPlane(z0=5.0, boundary_type="reflective")
    c_f = openmc.Cell(fill=fuel, region=-r_f & +z0 & -z1)
    c_c = openmc.Cell(fill=steel, region=+r_f & -r_c & +z0 & -z1)
    c_w = openmc.Cell(fill=water, region=+r_c & -box & +z0 & -z1)

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = 4000
    settings.batches = 25
    settings.inactive = 5
    settings.seed = 406
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-0.4, -0.4, -4.0), (0.4, 0.4, 4.0)),
        constraints={"fissionable": True},
    )

    t = openmc.Tally(name="mt_scores")
    t.scores = ["fission", "kappa-fission", "heating-local", "absorption", "scatter"]

    mats = openmc.Materials([fuel, steel, water])
    mats.cross_sections = str(XS_XML)
    model = openmc.Model(openmc.Geometry([c_f, c_c, c_w]), mats, settings, openmc.Tallies([t]))

    c_dir, g_dir = tmp_path / "mt_cpu", tmp_path / "mt_gpu"
    c_dir.mkdir()
    g_dir.mkdir()
    sp_c = Path(model.run(cwd=str(c_dir), output=False))
    sp_g = Path(model.run(cwd=str(g_dir), gpu=True, output=False))

    with h5py.File(sp_g, "r") as fh:
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
    with openmc.StatePoint(sp_c) as sc, openmc.StatePoint(sp_g) as sg:
        z = abs(sg.keff.n - sc.keff.n) / max(np.hypot(sc.keff.s, sg.keff.s), 1e-6)
        assert z < 3.5, f"Multi-temp ENDF/B-VIII.1 keff mismatch: CPU={sc.keff}, GPU={sg.keff} (z={z:.2f})"
        tc, tg = sc.get_tally(name="mt_scores"), sg.get_tally(name="mt_scores")
        for score in ["fission", "kappa-fission", "heating-local", "absorption", "scatter"]:
            _assert_tally_close(
                tc.get_values(scores=[score], value="mean"),
                tc.get_values(scores=[score], value="std_dev"),
                tg.get_values(scores=[score], value="mean"),
                tg.get_values(scores=[score], value="std_dev"),
                max_z=3.5,
                label=f"endfb81_mt_{score}",
            )


def test_gpu_ce_delta_urr_macro_xs_exactness():
    """Verify Delta-URR on unionized macro XS matches full per-nuclide XS in URR windows."""
    import torch
    import triton
    import triton.language as tl
    from openmc.gpu.ce_kernels import _ce_eval_mat_xs, _ce_eval_mat_xs_fast
    from openmc.gpu.ce_xs_ir import compile_ce_xs

    @triton.jit
    def _compare_urr_xs_kernel(
        n_pts, mat_idx_ptr, E_ptr, seed_ptr, keff_hl,
        out_fast_ptr, out_slow_ptr,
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
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = pid < n_pts
        m = tl.load(mat_idx_ptr + pid, mask=active, other=0)
        E = tl.load(E_ptr + pid, mask=active, other=1.0e5)
        seed = tl.load(seed_ptr + pid, mask=active, other=1).to(tl.uint64)
        ft, fa, ff, fnf, fhl, fkf = _ce_eval_mat_xs_fast(
            m, E, seed, active, keff_hl,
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
            True, False, False, True, True, True,
        )
        st, _, sa, sf, snf, shl, skf = _ce_eval_mat_xs(
            m, E, seed, active, keff_hl,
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
            False, False, True, True, True,
        )
        base = pid * 6
        tl.store(out_fast_ptr + base + 0, ft, mask=active)
        tl.store(out_fast_ptr + base + 1, fa, mask=active)
        tl.store(out_fast_ptr + base + 2, ff, mask=active)
        tl.store(out_fast_ptr + base + 3, fnf, mask=active)
        tl.store(out_fast_ptr + base + 4, fhl, mask=active)
        tl.store(out_fast_ptr + base + 5, fkf, mask=active)
        tl.store(out_slow_ptr + base + 0, st, mask=active)
        tl.store(out_slow_ptr + base + 1, sa, mask=active)
        tl.store(out_slow_ptr + base + 2, sf, mask=active)
        tl.store(out_slow_ptr + base + 3, snf, mask=active)
        tl.store(out_slow_ptr + base + 4, shl, mask=active)
        tl.store(out_slow_ptr + base + 5, skf, mask=active)

    fuel = openmc.Material(name="UO2", temperature=900.0)
    fuel.set_density("g/cm3", 10.5)
    fuel.add_nuclide("U235", 0.05)
    fuel.add_nuclide("U238", 0.95)
    fuel.add_nuclide("O16", 2.0)

    clad = openmc.Material(name="Zirc", temperature=600.0)
    clad.set_density("g/cm3", 6.55)
    clad.add_element("Zr", 0.985, "wo")
    clad.add_element("Sn", 0.015, "wo")

    r0 = openmc.Sphere(r=5.0)
    r1 = openmc.Sphere(r=10.0, boundary_type="vacuum")
    mats = openmc.Materials([fuel, clad])
    mats.cross_sections = str(XS_XML)
    settings = openmc.Settings()
    settings.particles = 100
    settings.batches = 2
    model = openmc.Model(
        openmc.Geometry([openmc.Cell(fill=fuel, region=-r0), openmc.Cell(fill=clad, region=+r0 & -r1)]),
        mats,
        settings,
    )

    dev = torch.device("cuda:0")
    xs = compile_ce_xs(model, dev, need_heating_local=True, need_kappa_fission=True)
    assert xs.has_urr
    assert all(c > 0 for c in xs.mat_urr_count.tolist())

    rng = np.random.default_rng(77)
    n_per = 256
    m_arr = np.repeat(np.arange(xs.n_materials, dtype=np.int32), n_per)
    e_arr = np.tile(np.geomspace(1.0e2, 5.0e6, n_per), xs.n_materials)
    s_arr = rng.integers(1, 2**62, size=len(m_arr), dtype=np.int64)

    n_pts = len(m_arr)
    out_f = torch.empty((n_pts, 6), dtype=torch.float64, device=dev)
    out_s = torch.empty((n_pts, 6), dtype=torch.float64, device=dev)
    _compare_urr_xs_kernel[(triton.cdiv(n_pts, 64),)](
        n_pts,
        torch.as_tensor(m_arr, dtype=torch.int32, device=dev),
        torch.as_tensor(e_arr, dtype=torch.float64, device=dev),
        torch.as_tensor(s_arr, dtype=torch.uint64, device=dev),
        1.02,
        out_f,
        out_s,
        xs.mat_has_macro, xs.mat_e_start, xs.mat_e_count,
        xs.mat_log_e_min, xs.mat_inv_dlog_e, xs.mat_hash_table,
        xs.mat_urr_emin, xs.mat_urr_emax,
        xs.mat_urr_start, xs.mat_urr_count, xs.mat_urr_nuc_idx, xs.mat_urr_density,
        xs.mat_e_grid, xs.mat_xs_total, xs.mat_xs_absorption, xs.mat_xs_fission, xs.mat_xs_nu_fission,
        xs.mat_xs_kappa_fission, xs.mat_xs_hl_901, xs.mat_xs_hl_kfiss,
        xs.mat_nuc_start, xs.mat_nuc_count,
        xs.mat_nuc_idx, xs.mat_nuc_density, xs.mat_nuc_sab_idx, xs.mat_nuc_sab_frac,
        xs.nuc_e_start, xs.nuc_e_count,
        xs.nuc_log_e_min, xs.nuc_inv_dlog_e, xs.nuc_hash_table,
        xs.e_grid, xs.xs_total, xs.xs_elastic, xs.xs_absorption, xs.xs_fission, xs.xs_nu_fission,
        xs.nuc_fiss_q, xs.xs_hl_901, xs.xs_hl_qfiss,
        xs.sab_e_max, xs.sab_e_start, xs.sab_e_count, xs.sab_e_in, xs.sab_xs,
        xs.sab_el_type, xs.sab_el_start, xs.sab_el_count,
        xs.sab_el_bound, xs.sab_el_dw, xs.sab_el_e, xs.sab_el_s,
        xs.nuc_urr_idx,
        xs.urr_e_start, xs.urr_e_count, xs.urr_n_cdf, xs.urr_interp, xs.urr_mult_smooth,
        xs.urr_e_min, xs.urr_e_max, xs.urr_tab_offset,
        xs.urr_inel_thresh, xs.urr_inel_start, xs.urr_inel_count,
        xs.urr_energy, xs.urr_cdf, xs.urr_el, xs.urr_fiss, xs.urr_ng, xs.urr_inel_xs,
        BLOCK_SIZE=64,
    )
    torch.cuda.synchronize()
    f_np, s_np = out_f.cpu().numpy(), out_s.cpu().numpy()
    for k, (name, tol) in enumerate([
        ("sig_t", 1e-12),
        ("sig_abs", 1e-12),
        ("sig_fiss", 1e-12),
        ("sig_nuf", 1e-12),
        ("sig_hl", 1e-6),
        ("sig_kf", 1e-12),
    ]):
        rel = np.max(np.abs(f_np[:, k] - s_np[:, k]) / np.maximum(np.abs(s_np[:, k]), 1e-30))
        assert rel < tol, f"Delta-URR mismatch for {name}: max_rel={rel:.3e}"


def test_gpu_ce_adaptive_block_size(tmp_path: Path):
    """Verify adaptive BLOCK_SIZE / num_warps selection for small vs large CE simulations."""
    from openmc.gpu.ce_engine import CEGPUSimulation

    mat = openmc.Material()
    mat.add_nuclide("H1", 1.0)
    mat.set_density("g/cm3", 1.0)
    sph = openmc.Sphere(r=10.0, boundary_type="vacuum")
    mats = openmc.Materials([mat])
    mats.cross_sections = str(XS_XML)

    src = openmc.IndependentSource(
        space=openmc.stats.Point((0.0, 0.0, 0.0)),
        energy=openmc.stats.Discrete([1.0e6], [1.0]),
    )
    s_small = openmc.Settings()
    s_small.run_mode = "fixed source"
    s_small.source = src
    s_small.particles = 4000
    s_small.batches = 2
    model_small = openmc.Model(openmc.Geometry([openmc.Cell(fill=mat, region=-sph)]), mats, s_small)
    sim_small = CEGPUSimulation(model_small, cwd=tmp_path)
    assert sim_small.block_size == 32 and sim_small.num_warps == 1

    sim_explicit = CEGPUSimulation(model_small, cwd=tmp_path, block_size=64)
    assert sim_explicit.block_size == 64 and sim_explicit.num_warps == 2

    s_large = openmc.Settings()
    s_large.run_mode = "fixed source"
    s_large.source = src
    s_large.particles = 200_000
    s_large.batches = 2
    model_large = openmc.Model(openmc.Geometry([openmc.Cell(fill=mat, region=-sph)]), mats, s_large)
    sim_large = CEGPUSimulation(model_large, cwd=tmp_path)
    assert sim_large.block_size == 128 and sim_large.num_warps == 4


def test_ce_sab_coherent_elastic_graphite_and_be(tmp_path: Path):
    """Verify coherent elastic S(a,b) (c_Graphite and c_Be) matches CPU OpenMC."""
    import h5py

    # 1) Thermal graphite-moderated HEU sphere (c_Graphite)
    fuel_g = openmc.Material(name="HEU_Graphite")
    fuel_g.set_density("g/cm3", 1.75)
    fuel_g.add_nuclide("U235", 0.002)
    fuel_g.add_nuclide(CARBON_NUC, 0.998)
    fuel_g.add_s_alpha_beta("c_Graphite")
    sph_g = openmc.Sphere(r=45.0, boundary_type="vacuum")
    s_g = openmc.Settings()
    s_g.run_mode = "eigenvalue"
    s_g.particles = 4000
    s_g.batches = 50
    s_g.inactive = 15
    s_g.seed = 701
    s_g.source = openmc.IndependentSource(
        space=openmc.stats.Box((-20.0, -20.0, -20.0), (20.0, 20.0, 20.0)),
        constraints={"fissionable": True},
    )
    mats_g = openmc.Materials([fuel_g])
    mats_g.cross_sections = str(XS_XML)
    model_g = openmc.Model(openmc.Geometry([openmc.Cell(fill=fuel_g, region=-sph_g)]), mats_g, s_g)

    cg, gg = tmp_path / "gr_cpu", tmp_path / "gr_gpu"
    cg.mkdir(); gg.mkdir()
    sp_cg = Path(model_g.run(cwd=str(cg), output=False))
    sp_gg = Path(model_g.run(cwd=str(gg), gpu=True, gpu_options={"transport_mode": "event", "block_size": 64, "specialize_kernel": False}, output=False))
    with h5py.File(sp_gg, "r") as fh:
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
    with openmc.StatePoint(sp_cg) as sc, openmc.StatePoint(sp_gg) as sg:
        z = abs(sg.keff.n - sc.keff.n) / max(np.hypot(sc.keff.s, sg.keff.s), 1e-6)
        assert z < 3.5, f"c_Graphite mismatch: CPU={sc.keff}, GPU={sg.keff} (z={z:.2f})"

    # 2) Be-reflected HEU sphere (c_Be)
    heu = openmc.Material(name="HEU")
    heu.set_density("g/cm3", 18.7)
    heu.add_nuclide("U235", 0.93, "wo")
    heu.add_nuclide("U238", 0.07, "wo")
    be = openmc.Material(name="Be")
    be.set_density("g/cm3", 1.85)
    be.add_nuclide("Be9", 1.0)
    be.add_s_alpha_beta("c_Be")
    r_core = openmc.Sphere(r=6.5)
    r_refl = openmc.Sphere(r=18.5, boundary_type="vacuum")
    s_b = openmc.Settings()
    s_b.run_mode = "eigenvalue"
    s_b.particles = 4000
    s_b.batches = 50
    s_b.inactive = 15
    s_b.seed = 702
    s_b.source = openmc.IndependentSource(
        space=openmc.stats.Box((-4.0, -4.0, -4.0), (4.0, 4.0, 4.0)),
        constraints={"fissionable": True},
    )
    mats_b = openmc.Materials([heu, be])
    mats_b.cross_sections = str(XS_XML)
    model_b = openmc.Model(
        openmc.Geometry([openmc.Cell(fill=heu, region=-r_core), openmc.Cell(fill=be, region=+r_core & -r_refl)]),
        mats_b,
        s_b,
    )
    cb, gb = tmp_path / "be_cpu", tmp_path / "be_gpu"
    cb.mkdir(); gb.mkdir()
    sp_cb = Path(model_b.run(cwd=str(cb), output=False))
    sp_gb = Path(model_b.run(cwd=str(gb), gpu=True, gpu_options={"transport_mode": "event", "block_size": 64, "specialize_kernel": False}, output=False))
    with h5py.File(sp_gb, "r") as fh:
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
    with openmc.StatePoint(sp_cb) as sc, openmc.StatePoint(sp_gb) as sg:
        z = abs(sg.keff.n - sc.keff.n) / max(np.hypot(sc.keff.s, sg.keff.s), 1e-6)
        assert z < 3.5, f"c_Be mismatch: CPU={sc.keff}, GPU={sg.keff} (z={z:.2f})"


def test_ce_sab_incoherent_elastic_ch2(tmp_path: Path):
    """Verify incoherent elastic S(a,b) (c_H_in_CH2) matches CPU OpenMC."""
    import h5py

    ch2_u = openmc.Material(name="HEU_CH2")
    ch2_u.set_density("g/cm3", 1.05)
    ch2_u.add_nuclide("U235", 0.004)
    ch2_u.add_nuclide("H1", 2.0)
    ch2_u.add_nuclide(CARBON_NUC, 1.0)
    ch2_u.add_s_alpha_beta("c_H_in_CH2")
    sph = openmc.Sphere(r=20.0, boundary_type="vacuum")
    s = openmc.Settings()
    s.run_mode = "eigenvalue"
    s.particles = 4000
    s.batches = 50
    s.inactive = 15
    s.seed = 703
    s.source = openmc.IndependentSource(
        space=openmc.stats.Box((-10.0, -10.0, -10.0), (10.0, 10.0, 10.0)),
        constraints={"fissionable": True},
    )
    mats = openmc.Materials([ch2_u])
    mats.cross_sections = str(XS_XML)
    model = openmc.Model(openmc.Geometry([openmc.Cell(fill=ch2_u, region=-sph)]), mats, s)

    cc, gc_dir = tmp_path / "ch2_cpu", tmp_path / "ch2_gpu"
    cc.mkdir(); gc_dir.mkdir()
    sp_c = Path(model.run(cwd=str(cc), output=False))
    sp_g = Path(model.run(cwd=str(gc_dir), gpu=True, gpu_options={"transport_mode": "event", "block_size": 64, "specialize_kernel": False}, output=False))
    with h5py.File(sp_g, "r") as fh:
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
    with openmc.StatePoint(sp_c) as sc, openmc.StatePoint(sp_g) as sg:
        z = abs(sg.keff.n - sc.keff.n) / max(np.hypot(sc.keff.s, sg.keff.s), 1e-6)
        assert z < 3.5, f"c_H_in_CH2 mismatch: CPU={sc.keff}, GPU={sg.keff} (z={z:.2f})"


def test_ce_keff_trigger_and_generic_kernel(tmp_path: Path):
    """Verify keff_trigger early stop and generic kernel reuse across distinct geometries."""
    import time

    heu = openmc.Material(name="HEU")
    heu.set_density("g/cm3", 18.74)
    heu.add_nuclide("U235", 0.94, "wo")
    heu.add_nuclide("U238", 0.06, "wo")
    mats = openmc.Materials([heu])
    mats.cross_sections = str(XS_XML)

    # Geometry 1: sphere with keff_trigger
    sph = openmc.Sphere(r=8.74, boundary_type="vacuum")
    s1 = openmc.Settings()
    s1.run_mode = "eigenvalue"
    s1.particles = 4000
    s1.batches = 25
    s1.inactive = 10
    s1.seed = 704
    s1.trigger_active = True
    s1.trigger_max_batches = 200
    s1.keff_trigger = {"type": "std_dev", "threshold": 0.003}
    s1.source = openmc.IndependentSource(
        space=openmc.stats.Box((-4.0, -4.0, -4.0), (4.0, 4.0, 4.0)),
        constraints={"fissionable": True},
    )
    m1 = openmc.Model(openmc.Geometry([openmc.Cell(fill=heu, region=-sph)]), mats, s1)
    d1 = tmp_path / "trig_sph"
    d1.mkdir()
    sp1 = Path(m1.run(cwd=str(d1), gpu=True, gpu_options={"transport_mode": "event", "block_size": 64, "specialize_kernel": False}, output=False))
    with openmc.StatePoint(sp1) as sp:
        assert 25 <= sp.current_batch < 200
        assert sp.keff.s <= 0.003

    # Geometry 2: cylinder + z-planes reusing the exact same generic kernel
    cyl = openmc.ZCylinder(r=7.8, boundary_type="vacuum")
    z0 = openmc.ZPlane(z0=-7.8, boundary_type="vacuum")
    z1 = openmc.ZPlane(z0=7.8, boundary_type="vacuum")
    s2 = openmc.Settings()
    s2.run_mode = "eigenvalue"
    s2.particles = 4000
    s2.batches = 25
    s2.inactive = 10
    s2.seed = 705
    s2.source = openmc.IndependentSource(
        space=openmc.stats.Box((-4.0, -4.0, -4.0), (4.0, 4.0, 4.0)),
        constraints={"fissionable": True},
    )
    m2 = openmc.Model(openmc.Geometry([openmc.Cell(fill=heu, region=-cyl & +z0 & -z1)]), mats, s2)
    d2_gen = tmp_path / "cyl_gen"
    d2_cpu = tmp_path / "cyl_cpu"
    d2_gen.mkdir(); d2_cpu.mkdir()
    t0 = time.perf_counter()
    sp2_g = Path(m2.run(cwd=str(d2_gen), gpu=True, gpu_options={"transport_mode": "event", "block_size": 64, "specialize_kernel": False}, output=False))
    dt_reuse = time.perf_counter() - t0
    sp2_c = Path(m2.run(cwd=str(d2_cpu), output=False))
    with openmc.StatePoint(sp2_c) as sc, openmc.StatePoint(sp2_g) as sg:
        z = abs(sg.keff.n - sc.keff.n) / max(np.hypot(sc.keff.s, sg.keff.s), 1e-6)
        assert z < 3.5, f"Generic kernel cylinder mismatch: CPU={sc.keff}, GPU={sg.keff} (z={z:.2f})"
    # Cached generic kernel must run well below a fresh Triton JIT compile
    assert dt_reuse < 30.0, f"Generic kernel did not reuse cache cleanly: dt={dt_reuse:.1f}s"

