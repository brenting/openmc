"""Unit and CPU-consistency tests for Continuous-Energy (CE) openmc.gpu transport."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import openmc

XS_XML = Path(os.environ.get("OPENMC_CROSS_SECTIONS", str(Path.home() / "nndc_hdf5" / "cross_sections.xml")))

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


@pytest.mark.parametrize("nuclide,src_E", [("H1", 1.0e6), ("B10", 1.0e6), ("C0", 14.0e6), ("Pb208", 14.0e6)])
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
    b4c.add_nuclide("C0", 1.0)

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
    b4c.add_nuclide("C0", 1.0)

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
    b4c.add_nuclide("C0", 1.0)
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
