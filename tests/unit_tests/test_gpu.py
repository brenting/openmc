"""Unit and physics consistency tests for the Python-native openmc.gpu backend."""

from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

import openmc
import openmc.mgxs

pytestmark = pytest.mark.skipif(
    not openmc.gpu.is_gpu_available(),
    reason="CUDA GPU / PyTorch / Triton not available",
)

OPENMC_EXEC = str(Path(sys.executable).parent / "openmc")
TEST_GROUP_EDGES = np.logspace(-5, 7, 8)


def _export_test_mgxs(mgxs_path: str | Path) -> Path:
    """Export a self-contained 7-group macroscopic XS library (UO2, MOX, water)."""
    mgxs_path = Path(mgxs_path)
    mgxs_path.parent.mkdir(parents=True, exist_ok=True)
    groups = openmc.mgxs.EnergyGroups(TEST_GROUP_EDGES)

    def _make_xs(name, total, absorption, scatter, fission=None, nu_fission=None, chi=None):
        xs = openmc.XSdata(name, groups)
        xs.order = 0
        xs.set_total(np.array(total, dtype=np.float64))
        xs.set_absorption(np.array(absorption, dtype=np.float64))
        smat = np.rollaxis(np.array([scatter], dtype=np.float64), 0, 3)
        xs.set_scatter_matrix(smat)
        if fission is not None:
            xs.set_fission(np.array(fission, dtype=np.float64))
        if nu_fission is not None:
            xs.set_nu_fission(np.array(nu_fission, dtype=np.float64))
        if chi is not None:
            xs.set_chi(np.array(chi, dtype=np.float64))
        return xs

    chi_fuel = [5.87910e-01, 4.11760e-01, 3.39060e-04, 1.17610e-07, 0.0, 0.0, 0.0]

    uo2_xs = _make_xs(
        "uo2",
        total=[1.779490e-01, 3.298050e-01, 4.803880e-01, 5.543670e-01,
               3.118010e-01, 3.951680e-01, 5.644060e-01],
        absorption=[8.02480e-03, 3.71740e-03, 2.67690e-02, 9.62360e-02,
                    3.00200e-02, 1.11260e-01, 2.82780e-01],
        scatter=[
            [1.275370e-01, 4.237800e-02, 9.437400e-06, 5.516300e-09, 0.0, 0.0, 0.0],
            [0.0, 3.244560e-01, 1.631400e-03, 3.142700e-09, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.509400e-01, 2.679200e-03, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.525650e-01, 5.566400e-03, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.252500e-04, 2.714010e-01, 1.025500e-02, 1.002100e-08],
            [0.0, 0.0, 0.0, 0.0, 1.296800e-03, 2.658020e-01, 1.680900e-02],
            [0.0, 0.0, 0.0, 0.0, 0.0, 8.545800e-03, 2.730800e-01],
        ],
        fission=[7.212060e-03, 8.193010e-04, 6.453200e-03, 1.856480e-02,
                 1.780840e-02, 8.303480e-02, 2.160040e-01],
        nu_fission=[2.005998e-02, 2.027303e-03, 1.570599e-02, 4.518301e-02,
                    4.334208e-02, 2.020901e-01, 5.257105e-01],
        chi=chi_fuel,
    )

    mox43_xs = _make_xs(
        "mox43",
        total=[1.787310e-01, 3.308490e-01, 4.837720e-01, 5.669220e-01,
               4.262270e-01, 6.789970e-01, 6.828520e-01],
        absorption=[8.43390e-03, 3.75770e-03, 2.79700e-02, 1.04210e-01,
                    1.39940e-01, 4.09180e-01, 4.09350e-01],
        scatter=[
            [1.288760e-01, 4.141300e-02, 8.229000e-06, 5.040500e-09, 0.0, 0.0, 0.0],
            [0.0, 3.254520e-01, 1.639500e-03, 1.598200e-09, 0.0, 0.0, 0.0],
            [0.0, 0.0, 4.531880e-01, 2.614200e-03, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 4.571730e-01, 5.539400e-03, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.604600e-04, 2.768140e-01, 9.312700e-03, 9.165600e-09],
            [0.0, 0.0, 0.0, 0.0, 2.005100e-03, 2.529620e-01, 1.485000e-02],
            [0.0, 0.0, 0.0, 0.0, 0.0, 8.494800e-03, 2.650070e-01],
        ],
        fission=[7.62704e-03, 8.76898e-04, 5.69835e-03, 2.28872e-02,
                 1.07635e-02, 2.32757e-01, 2.48968e-01],
        nu_fission=[2.175300e-02, 2.535103e-03, 1.626799e-02, 6.547410e-02,
                    3.072409e-02, 6.666510e-01, 7.139904e-01],
        chi=chi_fuel,
    )

    water_xs = _make_xs(
        "water",
        total=[1.592060e-01, 4.129700e-01, 5.903100e-01, 5.843500e-01,
               7.180000e-01, 1.254450e+00, 2.650380e+00],
        absorption=[6.01050e-04, 1.57930e-05, 3.37160e-04, 1.94060e-03,
                    5.74160e-03, 1.50010e-02, 3.72390e-02],
        scatter=[
            [4.447770e-02, 1.134000e-01, 7.234700e-04, 3.749900e-06, 5.318400e-08, 0.0, 0.0],
            [0.0, 2.823340e-01, 1.299400e-01, 6.234000e-04, 4.800200e-05, 7.448600e-06, 1.045500e-06],
            [0.0, 0.0, 3.452560e-01, 2.245700e-01, 1.699900e-02, 2.644300e-03, 5.034400e-04],
            [0.0, 0.0, 0.0, 9.102840e-02, 4.155100e-01, 6.373200e-02, 1.213900e-02],
            [0.0, 0.0, 0.0, 7.143700e-05, 1.391380e-01, 5.118200e-01, 6.122900e-02],
            [0.0, 0.0, 0.0, 0.0, 2.215700e-03, 6.999130e-01, 5.373200e-01],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.324400e-01, 2.480700e+00],
        ],
    )

    mgxs_lib = openmc.MGXSLibrary(groups)
    mgxs_lib.add_xsdatas([uo2_xs, mox43_xs, water_xs])
    mgxs_lib.export_to_hdf5(str(mgxs_path))
    return mgxs_path


def _build_pincell_mg_model(
    particles: int = 20_000,
    batches: int = 40,
    inactive: int = 10,
    seed: int = 1,
    mgxs_path: str | Path = "mgxs.h5",
) -> openmc.Model:
    """Build a 2D reflective 7-group UO2 pin cell model."""
    openmc.reset_auto_ids()
    mgxs_file = _export_test_mgxs(mgxs_path)

    mat_uo2 = openmc.Material(material_id=1, name="UO2")
    mat_uo2.set_density("macro", 1.0)
    mat_uo2.add_macroscopic("uo2")

    mat_water = openmc.Material(material_id=2, name="Water")
    mat_water.set_density("macro", 1.0)
    mat_water.add_macroscopic("water")

    materials = openmc.Materials([mat_uo2, mat_water])
    materials.cross_sections = str(mgxs_file.resolve())

    pin_cyl = openmc.ZCylinder(surface_id=1, r=0.54)
    xmin = openmc.XPlane(surface_id=2, x0=-0.63, boundary_type="reflective")
    xmax = openmc.XPlane(surface_id=3, x0=0.63, boundary_type="reflective")
    ymin = openmc.YPlane(surface_id=4, y0=-0.63, boundary_type="reflective")
    ymax = openmc.YPlane(surface_id=5, y0=0.63, boundary_type="reflective")

    box = +xmin & -xmax & +ymin & -ymax
    c_fuel = openmc.Cell(cell_id=1, fill=mat_uo2, region=-pin_cyl & box)
    c_mod = openmc.Cell(cell_id=2, fill=mat_water, region=+pin_cyl & box)
    geometry = openmc.Geometry([c_fuel, c_mod])

    settings = openmc.Settings()
    settings.energy_mode = "multi-group"
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.seed = seed
    settings.output = {"tallies": False, "summary": False}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box([-0.54, -0.54, -1.0], [0.54, 0.54, 1.0]),
        constraints={"fissionable": True},
    )

    t = openmc.Tally(tally_id=1, name="Pin Energy")
    t.filters = [
        openmc.CellFilter([c_fuel, c_mod], filter_id=1),
        openmc.EnergyFilter(TEST_GROUP_EDGES, filter_id=2),
    ]
    t.scores = ["flux", "fission", "absorption"]

    return openmc.Model(geometry, materials, settings, openmc.Tallies([t]))


def _build_nested_lattice_model(
    particles: int = 10_000,
    batches: int = 20,
    inactive: int = 5,
    seed: int = 42,
    mgxs_path: str | Path = "mgxs.h5",
) -> openmc.Model:
    """Build a 2-level nested RectLattice quarter-core (3x3 assemblies of 5x5 pins)
    with West/North reflective and East/South vacuum boundaries."""
    openmc.reset_auto_ids()
    mgxs_file = _export_test_mgxs(mgxs_path)

    def _mat(mid: int, name: str, macro: str):
        m = openmc.Material(material_id=mid, name=name)
        m.set_density("macro", 1.0)
        m.add_macroscopic(macro)
        return m

    mat_uo2 = _mat(1, "UO2", "uo2")
    mat_mox = _mat(2, "MOX", "mox43")
    mat_water = _mat(3, "Water", "water")
    materials = openmc.Materials([mat_uo2, mat_mox, mat_water])
    materials.cross_sections = str(mgxs_file.resolve())

    # 3x3 assemblies * 5 pins * 1.26 cm = 18.90 cm -> [-9.45, +9.45]
    pin_cyl = openmc.ZCylinder(surface_id=1, x0=0.0, y0=0.0, r=0.54)
    core_xmin = openmc.XPlane(surface_id=2, x0=-9.45, boundary_type="reflective")
    core_xmax = openmc.XPlane(surface_id=3, x0=9.45, boundary_type="vacuum")
    core_ymin = openmc.YPlane(surface_id=4, y0=-9.45, boundary_type="vacuum")
    core_ymax = openmc.YPlane(surface_id=5, y0=9.45, boundary_type="reflective")

    u_uo2 = openmc.Universe(
        universe_id=1,
        cells=[
            openmc.Cell(cell_id=1, fill=mat_uo2, region=-pin_cyl),
            openmc.Cell(cell_id=2, fill=mat_water, region=+pin_cyl),
        ],
    )
    u_mox = openmc.Universe(
        universe_id=2,
        cells=[
            openmc.Cell(cell_id=3, fill=mat_mox, region=-pin_cyl),
            openmc.Cell(cell_id=4, fill=mat_water, region=+pin_cyl),
        ],
    )
    u_refl = openmc.Universe(
        universe_id=3,
        cells=[openmc.Cell(cell_id=5, fill=mat_water)],
    )

    lat_uo2 = openmc.RectLattice(lattice_id=101)
    lat_uo2.lower_left = (-3.15, -3.15)
    lat_uo2.pitch = (1.26, 1.26)
    lat_uo2.universes = [[u_uo2] * 5 for _ in range(5)]

    lat_mox = openmc.RectLattice(lattice_id=102)
    lat_mox.lower_left = (-3.15, -3.15)
    lat_mox.pitch = (1.26, 1.26)
    lat_mox.universes = [
        [u_mox, u_mox, u_mox, u_mox, u_mox],
        [u_mox, u_uo2, u_uo2, u_uo2, u_mox],
        [u_mox, u_uo2, u_refl, u_uo2, u_mox],
        [u_mox, u_uo2, u_uo2, u_uo2, u_mox],
        [u_mox, u_mox, u_mox, u_mox, u_mox],
    ]

    lat_refl = openmc.RectLattice(lattice_id=103)
    lat_refl.lower_left = (-3.15, -3.15)
    lat_refl.pitch = (6.30, 6.30)
    lat_refl.universes = [[u_refl]]

    u_uo2_a = openmc.Universe(universe_id=4, cells=[openmc.Cell(cell_id=6, fill=lat_uo2)])
    u_mox_a = openmc.Universe(universe_id=5, cells=[openmc.Cell(cell_id=7, fill=lat_mox)])
    u_refl_a = openmc.Universe(universe_id=6, cells=[openmc.Cell(cell_id=8, fill=lat_refl)])

    lat_core = openmc.RectLattice(lattice_id=201)
    lat_core.lower_left = (-9.45, -9.45)
    lat_core.pitch = (6.30, 6.30)
    lat_core.universes = [
        [u_uo2_a, u_mox_a, u_refl_a],
        [u_mox_a, u_uo2_a, u_refl_a],
        [u_refl_a, u_refl_a, u_refl_a],
    ]

    c_core = openmc.Cell(
        cell_id=9,
        fill=lat_core,
        region=+core_xmin & -core_xmax & +core_ymin & -core_ymax,
    )
    geometry = openmc.Geometry(openmc.Universe(universe_id=0, cells=[c_core]))

    settings = openmc.Settings()
    settings.energy_mode = "multi-group"
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.seed = seed
    settings.output = {"tallies": False, "summary": False}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box([-9.45, -3.15, -1.0], [3.15, 9.45, 1.0]),
        constraints={"fissionable": True},
    )

    mesh = openmc.RegularMesh(mesh_id=1)
    mesh.dimension = (15, 15)
    mesh.lower_left = (-9.45, -9.45)
    mesh.upper_right = (9.45, 9.45)
    t_mesh = openmc.Tally(tally_id=1, name="Pin Mesh")
    t_mesh.filters = [openmc.MeshFilter(mesh, filter_id=1)]
    t_mesh.scores = ["flux", "fission"]

    return openmc.Model(geometry, materials, settings, openmc.Tallies([t_mesh]))


def test_gpu_device_info():
    info = openmc.gpu.get_device_info()
    assert info["available"] is True
    assert info["multi_processor_count"] > 0
    assert "torch_version" in info
    assert "triton_version" in info


@pytest.mark.parametrize("precision", ["float64", "mixed"])
def test_gpu_find_cell_nested_lattice(tmp_path, precision):
    """Verify GPU CSG + 2-level nested RectLattice point location matches OpenMC 100%."""
    model = _build_nested_lattice_model(
        particles=1000, batches=10, inactive=5, mgxs_path=tmp_path / "mgxs.h5"
    )
    from openmc.gpu.engine import GPUSimulation

    sim = GPUSimulation(model, cwd=tmp_path, precision=precision)

    rng = np.random.default_rng(42)
    n_pts = 5000
    pts = np.column_stack([
        rng.uniform(-9.449, 9.449, size=n_pts),
        rng.uniform(-9.449, 9.449, size=n_pts),
        rng.uniform(-10.0, 10.0, size=n_pts),
    ])

    gpu_cells, gpu_mats, gpu_found = sim.locate_points(pts)
    assert np.all(gpu_found), f"GPU failed to locate {np.sum(~gpu_found)} points"

    mismatches = 0
    for i in range(n_pts):
        chain = model.geometry.find(tuple(pts[i]))
        cpu_cell = chain[-1]
        cpu_mat = cpu_cell.fill
        if int(gpu_cells[i]) != cpu_cell.id or int(gpu_mats[i]) != cpu_mat.id:
            mismatches += 1
    assert mismatches == 0, f"{mismatches}/{n_pts} points mismatched between GPU and CPU OpenMC"


@pytest.mark.parametrize("precision", ["float64", "mixed"])
def test_gpu_pincell_mg_consistency(tmp_path, precision):
    """Compare CPU OpenMC vs GPU Model.run(gpu=True) on 7-group UO2 pin cell."""
    cpu_dir = tmp_path / "cpu"
    gpu_dir = tmp_path / f"gpu_{precision}"

    model_cpu = _build_pincell_mg_model(
        particles=20_000, batches=40, inactive=10, seed=11, mgxs_path=cpu_dir / "mgxs.h5"
    )
    sp_cpu_path = model_cpu.run(
        threads=8, cwd=cpu_dir, openmc_exec=OPENMC_EXEC, output=False
    )

    model_gpu = _build_pincell_mg_model(
        particles=20_000, batches=40, inactive=10, seed=22, mgxs_path=gpu_dir / "mgxs.h5"
    )
    sp_gpu_path = model_gpu.run(
        cwd=gpu_dir,
        output=False,
        apply_tally_results=True,
        gpu=True,
        gpu_options={"precision": precision, "steps_per_chunk": 32},
    )

    with openmc.StatePoint(str(sp_cpu_path)) as sp_c, openmc.StatePoint(str(sp_gpu_path)) as sp_g:
        diff_k = abs(sp_g.keff.nominal_value - sp_c.keff.nominal_value)
        sigma_k = np.hypot(sp_g.keff.std_dev, sp_c.keff.std_dev)
        z_k = diff_k / sigma_k
        assert z_k < 3.5, f"Pin cell k_eff mismatch ({precision}): CPU={sp_c.keff}, GPU={sp_g.keff}, z={z_k:.2f}"

        tc = sp_c.get_tally(id=1)
        tg = sp_g.get_tally(id=1)
        mean_c, std_c = tc.mean.ravel(), tc.std_dev.ravel()
        mean_g, std_g = tg.mean.ravel(), tg.std_dev.ravel()
        nz = (mean_c > 0) & (std_c > 0)
        z_scores = np.abs(mean_g[nz] - mean_c[nz]) / np.hypot(std_g[nz], std_c[nz])
        assert np.max(z_scores) < 4.0, f"Max tally z-score too large: {np.max(z_scores):.2f}"
        assert np.mean(z_scores < 2.5) >= 0.9, "Too many tally bins outside 2.5 sigma"


def test_gpu_executor_xml_and_3d_mesh_collision_tally(tmp_path):
    """Test openmc.run(gpu=True) from XML on a 3D fuel+water box with vacuum/reflective BCs,
    MaterialFilter, 3D RegularMesh tracklength tally, and collision estimator tally."""
    openmc.reset_auto_ids()
    mgxs_path = _export_test_mgxs(tmp_path / "mgxs.h5")

    uo2 = openmc.Material(material_id=1, name="UO2")
    uo2.set_density("macro", 1.0)
    uo2.add_macroscopic("uo2")

    water = openmc.Material(material_id=2, name="Water")
    water.set_density("macro", 1.0)
    water.add_macroscopic("water")

    mats = openmc.Materials([uo2, water])
    mats.cross_sections = str(mgxs_path)

    x0 = openmc.XPlane(x0=0.0, boundary_type="reflective")
    x1 = openmc.XPlane(x0=10.0)
    x2 = openmc.XPlane(x0=20.0, boundary_type="vacuum")
    y0 = openmc.YPlane(y0=0.0, boundary_type="reflective")
    y1 = openmc.YPlane(y0=15.0, boundary_type="vacuum")
    z0 = openmc.ZPlane(z0=0.0, boundary_type="reflective")
    z1 = openmc.ZPlane(z0=15.0, boundary_type="vacuum")

    c1 = openmc.Cell(cell_id=1, fill=uo2, region=+x0 & -x1 & +y0 & -y1 & +z0 & -z1)
    c2 = openmc.Cell(cell_id=2, fill=water, region=+x1 & -x2 & +y0 & -y1 & +z0 & -z1)
    geom = openmc.Geometry([c1, c2])

    settings = openmc.Settings()
    settings.energy_mode = "multi-group"
    settings.run_mode = "eigenvalue"
    settings.batches = 40
    settings.inactive = 10
    settings.particles = 15_000
    settings.seed = 7
    settings.output = {"tallies": False, "summary": False}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box([0.0, 0.0, 0.0], [10.0, 15.0, 15.0]),
        constraints={"fissionable": True},
    )

    mesh = openmc.RegularMesh(mesh_id=1)
    mesh.dimension = (4, 3, 2)
    mesh.lower_left = (0.0, 0.0, 0.0)
    mesh.upper_right = (20.0, 15.0, 15.0)

    t_mesh = openmc.Tally(tally_id=1, name="3D Mesh TL")
    t_mesh.filters = [openmc.MeshFilter(mesh, filter_id=1)]
    t_mesh.scores = ["flux", "fission"]
    t_mesh.estimator = "tracklength"

    t_coll = openmc.Tally(tally_id=2, name="Material Collision")
    t_coll.filters = [openmc.MaterialFilter([uo2, water], filter_id=2)]
    t_coll.scores = ["flux", "absorption", "nu-fission"]
    t_coll.estimator = "collision"

    model = openmc.Model(geom, mats, settings, openmc.Tallies([t_mesh, t_coll]))

    cpu_dir = tmp_path / "cpu"
    gpu_dir = tmp_path / "gpu"
    sp_cpu_path = model.run(threads=8, cwd=cpu_dir, openmc_exec=OPENMC_EXEC, output=False)

    gpu_dir.mkdir(parents=True, exist_ok=True)
    model.settings.seed = 19
    model.export_to_model_xml(gpu_dir / "model.xml")
    openmc.run(cwd=gpu_dir, output=False, gpu=True, gpu_options={"precision": "float64"})
    sp_gpu_path = gpu_dir / "statepoint.40.h5"
    assert sp_gpu_path.exists()

    with openmc.StatePoint(str(sp_cpu_path)) as sp_c, openmc.StatePoint(str(sp_gpu_path)) as sp_g:
        z_k = abs(sp_g.keff.nominal_value - sp_c.keff.nominal_value) / np.hypot(
            sp_g.keff.std_dev, sp_c.keff.std_dev
        )
        assert z_k < 3.5, f"3D box k_eff mismatch: CPU={sp_c.keff}, GPU={sp_g.keff}, z={z_k:.2f}"

        leak_c = sp_c.global_tallies[3]
        leak_g = sp_g.global_tallies[3]
        z_leak = abs(leak_g["mean"] - leak_c["mean"]) / np.hypot(leak_g["std_dev"], leak_c["std_dev"])
        assert z_leak < 3.5, f"Leakage mismatch: CPU={leak_c['mean']:.5f}, GPU={leak_g['mean']:.5f}, z={z_leak:.2f}"

        for tid in (1, 2):
            tc = sp_c.get_tally(id=tid)
            tg = sp_g.get_tally(id=tid)
            mc, sc = tc.mean.ravel(), tc.std_dev.ravel()
            mg, sg = tg.mean.ravel(), tg.std_dev.ravel()
            nz = (mc > 1e-12) & (sc > 0)
            zs = np.abs(mg[nz] - mc[nz]) / np.hypot(sg[nz], sc[nz])
            assert np.max(zs) < 4.5, f"Tally {tid} max z={np.max(zs):.2f}"
            assert np.mean(zs < 2.5) >= 0.85, f"Tally {tid} fraction <2.5s = {np.mean(zs < 2.5):.2f}"


def test_gpu_nested_lattice_transport_zero_lost(tmp_path):
    """Regression test: 2-level nested RectLattice with reflective/vacuum corners in mixed
    precision must have zero lost particles, zero max-event kills, and agree with CPU OpenMC."""
    cpu_dir = tmp_path / "cpu"
    gpu_dir = tmp_path / "gpu"

    model_cpu = _build_nested_lattice_model(
        particles=15_000, batches=35, inactive=10, seed=13, mgxs_path=cpu_dir / "mgxs.h5"
    )
    sp_cpu_path = model_cpu.run(
        threads=8, cwd=cpu_dir, openmc_exec=OPENMC_EXEC, output=False
    )

    model_gpu = _build_nested_lattice_model(
        particles=15_000, batches=35, inactive=10, seed=42, mgxs_path=gpu_dir / "mgxs.h5"
    )
    sp_gpu_path = model_gpu.run(
        cwd=gpu_dir,
        output=False,
        gpu=True,
        gpu_options={"precision": "mixed", "steps_per_chunk": 32, "block_size": 128},
    )

    with h5py.File(sp_gpu_path, "r") as fh:
        lost = int(fh.attrs.get("gpu_lost_particles", -1))
        kills = int(fh.attrs.get("gpu_max_event_kills", -1))
    assert lost == 0, f"Expected 0 lost particles on nested lattice, got {lost}"
    assert kills == 0, f"Expected 0 max-event kills on nested lattice, got {kills}"

    with openmc.StatePoint(str(sp_cpu_path)) as sp_c, openmc.StatePoint(str(sp_gpu_path)) as sp_g:
        z_k = abs(sp_g.keff.nominal_value - sp_c.keff.nominal_value) / np.hypot(
            sp_g.keff.std_dev, sp_c.keff.std_dev
        )
        assert z_k < 3.5, f"Nested lattice k_eff mismatch: CPU={sp_c.keff}, GPU={sp_g.keff}, z={z_k:.2f}"


def test_gpu_device_resolution():
    """Verify resolve_devices handles auto, explicit lists, comma strings, num_gpus, and free-VRAM filtering."""
    import torch

    n_avail = torch.cuda.device_count()
    auto_devs = openmc.gpu.resolve_devices("auto")
    assert len(auto_devs) == n_avail
    assert all(d.type == "cuda" for d in auto_devs)

    one_dev = openmc.gpu.resolve_devices("auto", num_gpus=1)
    assert len(one_dev) == 1

    explicit = openmc.gpu.resolve_devices(["cuda:0", "cuda:0"])
    assert len(explicit) == 2 and all(d.index == 0 for d in explicit)

    comma = openmc.gpu.resolve_devices("0,0")
    assert len(comma) == 2 and all(d.index == 0 for d in comma)

    low_mem = openmc.gpu.resolve_devices("auto", min_free_memory_gb=0.01)
    assert len(low_mem) >= 1

    with pytest.raises(RuntimeError):
        openmc.gpu.resolve_devices("auto", min_free_memory_gb=1e6)

    with pytest.raises(ValueError):
        openmc.gpu.resolve_devices("auto", num_gpus=n_avail + 5)


@pytest.mark.parametrize("transport_mode", ["persistent", "chunked"])
def test_gpu_persistent_vs_chunked_consistency(tmp_path, transport_mode):
    """Verify both persistent and chunked FP64 transport modes match CPU OpenMC with 0 lost particles."""
    cpu_dir = tmp_path / "cpu"
    gpu_dir = tmp_path / f"gpu_{transport_mode}"

    model_cpu = _build_nested_lattice_model(
        particles=12_000, batches=35, inactive=10, seed=17, mgxs_path=cpu_dir / "mgxs.h5"
    )
    sp_cpu_path = model_cpu.run(
        threads=8, cwd=cpu_dir, openmc_exec=OPENMC_EXEC, output=False
    )

    model_gpu = _build_nested_lattice_model(
        particles=12_000, batches=35, inactive=10, seed=55, mgxs_path=gpu_dir / "mgxs.h5"
    )
    sp_gpu_path = model_gpu.run(
        cwd=gpu_dir,
        output=False,
        gpu=True,
        gpu_options={
            "precision": "float64",
            "transport_mode": transport_mode,
            "block_size": 128,
        },
    )

    with h5py.File(sp_gpu_path, "r") as fh:
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
        assert int(fh.attrs.get("gpu_max_event_kills", -1)) == 0
        tm = fh.attrs.get("gpu_transport_mode", b"")
        if isinstance(tm, bytes):
            tm = tm.decode()
        assert tm == transport_mode

    with openmc.StatePoint(str(sp_cpu_path)) as sp_c, openmc.StatePoint(str(sp_gpu_path)) as sp_g:
        z_k = abs(sp_g.keff.nominal_value - sp_c.keff.nominal_value) / np.hypot(
            sp_g.keff.std_dev, sp_c.keff.std_dev
        )
        assert z_k < 3.5, f"{transport_mode} k_eff mismatch: CPU={sp_c.keff}, GPU={sp_g.keff}, z={z_k:.2f}"

        tc = sp_c.get_tally(id=1)
        tg = sp_g.get_tally(id=1)
        mc, sc = tc.mean.ravel(), tc.std_dev.ravel()
        mg, sg = tg.mean.ravel(), tg.std_dev.ravel()
        nz = (mc > 1e-6) & (sc > 0) & (sg > 0)
        zs = np.abs(mg[nz] - mc[nz]) / np.hypot(sg[nz], sc[nz])
        assert np.mean(zs < 2.5) >= 0.85, f"{transport_mode} mesh tally consistency failed"


@pytest.mark.parametrize(
    "devices,load_balance",
    [
        (["cuda:0", "cuda:0"], False),
        (["cuda:0", "cuda:0", "cuda:0"], True),
    ],
)
def test_gpu_multi_gpu_workers_consistency(tmp_path, devices, load_balance):
    """Exercise full MultiGPUSimulation (2 & 3 concurrent GPU streams, distributed Uniform
    Combing, global tally reduction before sum_sq, adaptive load balancing) vs CPU OpenMC."""
    cpu_dir = tmp_path / "cpu"
    gpu_dir = tmp_path / f"mgpu_{len(devices)}_lb{int(load_balance)}"

    model_cpu = _build_nested_lattice_model(
        particles=15_000, batches=35, inactive=10, seed=21, mgxs_path=cpu_dir / "mgxs.h5"
    )
    sp_cpu_path = model_cpu.run(
        threads=8, cwd=cpu_dir, openmc_exec=OPENMC_EXEC, output=False
    )

    model_gpu = _build_nested_lattice_model(
        particles=15_000, batches=35, inactive=10, seed=63, mgxs_path=gpu_dir / "mgxs.h5"
    )
    sp_gpu_path = model_gpu.run(
        cwd=gpu_dir,
        output=False,
        gpu=True,
        gpu_options={
            "precision": "float64",
            "transport_mode": "persistent",
            "devices": devices,
            "load_balance": load_balance,
            "block_size": 128,
        },
    )

    with h5py.File(sp_gpu_path, "r") as fh:
        assert int(fh.attrs.get("gpu_num_gpus", -1)) == len(devices)
        assert int(fh.attrs.get("gpu_lost_particles", -1)) == 0
        assert int(fh.attrs.get("gpu_max_event_kills", -1)) == 0

    with openmc.StatePoint(str(sp_cpu_path)) as sp_c, openmc.StatePoint(str(sp_gpu_path)) as sp_g:
        z_k = abs(sp_g.keff.nominal_value - sp_c.keff.nominal_value) / np.hypot(
            sp_g.keff.std_dev, sp_c.keff.std_dev
        )
        assert z_k < 3.5, f"Multi-GPU ({len(devices)}) k_eff mismatch: CPU={sp_c.keff}, GPU={sp_g.keff}, z={z_k:.2f}"

        # Verify global batch variance on mesh tally matches CPU closely
        tc = sp_c.get_tally(id=1)
        tg = sp_g.get_tally(id=1)
        mc, sc = tc.mean.ravel(), tc.std_dev.ravel()
        mg, sg = tg.mean.ravel(), tg.std_dev.ravel()
        nz = (mc > 1e-6) & (sc > 0) & (sg > 0)
        zs = np.abs(mg[nz] - mc[nz]) / np.hypot(sg[nz], sc[nz])
        assert np.mean(zs < 2.5) >= 0.85, f"Multi-GPU mesh tally consistency failed"
        # Check relative std_dev ratio is ~1.0 (confirms variance is computed on global batch, not per-GPU)
        std_ratio = float(np.median(sg[nz] / sc[nz]))
        assert 0.65 <= std_ratio <= 1.50, f"Unexpected multi-GPU std_dev ratio vs CPU: {std_ratio:.2f}"
