"""Write genuine OpenMC v18.2 HDF5 statepoint files readable by openmc.StatePoint."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np

import openmc
from .tallies_ir import CompiledTallies

SOURCE_SITE_DTYPE = np.dtype(
    [
        ("r", [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]),
        ("u", [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]),
        ("E", "<f8"),
        ("time", "<f8"),
        ("wgt", "<f8"),
        ("delayed_group", "<i4"),
        ("surf_id", "<i4"),
        ("particle", "<i4"),
    ]
)


def _write_str_dataset(group: h5py.Group, name: str, value: str) -> None:
    b = value.encode("ascii")
    dt = np.dtype(f"|S{max(1, len(b))}")
    group.create_dataset(name, data=np.bytes_(b), dtype=dt)


def _write_str_array(group: h5py.Group, name: str, values: list[str]) -> None:
    encoded = [v.encode("ascii") for v in values]
    max_len = max((len(b) for b in encoded), default=1)
    arr = np.array(encoded, dtype=f"|S{max_len}")
    group.create_dataset(name, data=arr)


def _write_regular_mesh(meshes_group: h5py.Group, mesh: openmc.RegularMesh) -> None:
    mg = meshes_group.create_group(f"mesh {mesh.id}")
    mg.attrs["id"] = np.int32(mesh.id)
    if mesh.name:
        _write_str_dataset(mg, "name", str(mesh.name))
    _write_str_dataset(mg, "type", "regular")
    dim = np.asarray(mesh.dimension, dtype=np.int32)
    ll = np.asarray(mesh.lower_left, dtype=np.float64)
    ur = np.asarray(mesh.upper_right, dtype=np.float64)
    width = (ur - ll) / dim.astype(np.float64)
    mg.create_dataset("dimension", data=dim)
    mg.create_dataset("lower_left", data=ll)
    mg.create_dataset("upper_right", data=ur)
    mg.create_dataset("width", data=width)


def _write_cylindrical_mesh(meshes_group: h5py.Group, mesh: openmc.CylindricalMesh) -> None:
    mg = meshes_group.create_group(f"mesh {mesh.id}")
    mg.attrs["id"] = np.int32(mesh.id)
    if mesh.name:
        _write_str_dataset(mg, "name", str(mesh.name))
    _write_str_dataset(mg, "type", "cylindrical")
    mg.create_dataset("origin", data=np.asarray(mesh.origin, dtype=np.float64))
    mg.create_dataset("r_grid", data=np.asarray(mesh.r_grid, dtype=np.float64))
    mg.create_dataset("phi_grid", data=np.asarray(mesh.phi_grid, dtype=np.float64))
    mg.create_dataset("z_grid", data=np.asarray(mesh.z_grid, dtype=np.float64))


def _write_mesh(meshes_group: h5py.Group, mesh: openmc.MeshBase) -> None:
    if isinstance(mesh, openmc.RegularMesh):
        _write_regular_mesh(meshes_group, mesh)
    elif isinstance(mesh, openmc.CylindricalMesh):
        _write_cylindrical_mesh(meshes_group, mesh)
    else:
        raise NotImplementedError(f"Statepoint writer does not support mesh {type(mesh)}")


EFUNC_INTERP_CODES = {
    "histogram": 1,
    "linear-linear": 2,
    "linear-log": 3,
    "log-linear": 4,
    "log-log": 5,
}


def _write_filter(filters_group: h5py.Group, filt: openmc.Filter) -> None:
    fg = filters_group.create_group(f"filter {filt.id}")
    if isinstance(filt, openmc.MeshFilter):
        _write_str_dataset(fg, "type", "mesh")
        fg.create_dataset("n_bins", data=np.int32(filt.num_bins))
        fg.create_dataset("bins", data=np.int32(filt.mesh.id))
    elif isinstance(filt, openmc.EnergyFilter):
        _write_str_dataset(fg, "type", "energy")
        fg.create_dataset("n_bins", data=np.int32(filt.num_bins))
        bins = np.asarray(filt.bins, dtype=np.float64)
        edges = np.concatenate([bins[:, 0], [bins[-1, 1]]]) if bins.ndim == 2 else bins
        fg.create_dataset("bins", data=edges)
    elif isinstance(filt, openmc.EnergyFunctionFilter):
        _write_str_dataset(fg, "type", "energyfunction")
        fg.create_dataset("n_bins", data=np.int32(1))
        fg.create_dataset("energy", data=np.asarray(filt.energy, dtype=np.float64))
        y_ds = fg.create_dataset("y", data=np.asarray(filt.y, dtype=np.float64))
        interp_str = str(getattr(filt, "interpolation", "linear-linear"))
        y_ds.attrs["interpolation"] = np.int32(EFUNC_INTERP_CODES.get(interp_str, 2))
    elif isinstance(filt, openmc.ParticleFilter):
        _write_str_dataset(fg, "type", "particle")
        fg.create_dataset("n_bins", data=np.int32(filt.num_bins))
        _write_str_array(fg, "bins", [str(b) for b in filt.bins])
    elif isinstance(filt, openmc.CellFilter):
        _write_str_dataset(fg, "type", "cell")
        fg.create_dataset("n_bins", data=np.int32(filt.num_bins))
        fg.create_dataset("bins", data=np.asarray(filt.bins, dtype=np.int32))
    elif isinstance(filt, openmc.MaterialFilter):
        _write_str_dataset(fg, "type", "material")
        fg.create_dataset("n_bins", data=np.int32(filt.num_bins))
        fg.create_dataset("bins", data=np.asarray(filt.bins, dtype=np.int32))
    elif isinstance(filt, openmc.UniverseFilter):
        _write_str_dataset(fg, "type", "universe")
        fg.create_dataset("n_bins", data=np.int32(filt.num_bins))
        fg.create_dataset("bins", data=np.asarray(filt.bins, dtype=np.int32))
    elif isinstance(filt, openmc.SurfaceFilter):
        _write_str_dataset(fg, "type", "surface")
        fg.create_dataset("n_bins", data=np.int32(filt.num_bins))
        fg.create_dataset("bins", data=np.asarray(filt.bins, dtype=np.int32))
    else:
        raise NotImplementedError(f"Statepoint writer does not support filter {type(filt)}")


def write_statepoint(
    filepath: str | Path,
    model: openmc.Model,
    *,
    n_particles: int,
    n_batches: int,
    n_inactive: int,
    current_batch: int,
    n_realizations: int,
    seed: int,
    global_tallies: np.ndarray,  # shape (4, 3): [:, 0]=last, [:, 1]=sum, [:, 2]=sum_sq
    k_generation: np.ndarray,
    k_combined: tuple[float, float],
    k_col_abs: float,
    k_col_tra: float,
    k_abs_tra: float,
    entropy: np.ndarray | None,
    tallies_ir: CompiledTallies,
    runtime: dict[str, float],
    source_bank: dict[str, np.ndarray] | None = None,
    gpu_metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a complete OpenMC v18.2 HDF5 statepoint file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    run_mode = model.settings.run_mode or "eigenvalue"
    energy_mode = model.settings.energy_mode or "continuous-energy"
    user_specs = [s for s in tallies_ir.specs if not getattr(s, "is_internal", False)]

    with h5py.File(filepath, "w") as f:
        f.attrs["filetype"] = np.bytes_(b"statepoint")
        f.attrs["version"] = np.array([18, 2], dtype=np.int32)
        f.attrs["openmc_version"] = np.array([0, 16, 1], dtype=np.int32)
        f.attrs["date_and_time"] = np.bytes_(datetime.now().strftime("%Y-%m-%d %H:%M:%S").encode("ascii"))
        f.attrs["path"] = np.bytes_(str(filepath.parent).encode("ascii"))
        f.attrs["photon_transport"] = np.int8(0)
        f.attrs["cmfd_on"] = np.int8(0)
        f.attrs["source_present"] = np.int8(1 if source_bank is not None else 0)
        f.attrs["tallies_present"] = np.int32(1 if len(user_specs) > 0 else 0)

        if gpu_metadata:
            for k, v in gpu_metadata.items():
                if isinstance(v, str):
                    f.attrs[f"gpu_{k}"] = np.bytes_(v.encode("ascii"))
                else:
                    f.attrs[f"gpu_{k}"] = v

        f.create_dataset("seed", data=np.int64(seed))
        f.create_dataset("stride", data=np.uint64(152917))
        _write_str_dataset(f, "energy_mode", energy_mode)
        _write_str_dataset(f, "run_mode", run_mode)
        f.create_dataset("n_particles", data=np.int64(n_particles))
        f.create_dataset("n_batches", data=np.int32(n_batches))
        f.create_dataset("current_batch", data=np.int32(current_batch))
        f.create_dataset("n_realizations", data=np.int32(n_realizations))

        if run_mode == "eigenvalue":
            f.create_dataset("n_inactive", data=np.int32(n_inactive))
            f.create_dataset("generations_per_batch", data=np.int32(model.settings.generations_per_batch or 1))
            f.create_dataset("k_generation", data=np.asarray(k_generation, dtype=np.float64))
            if entropy is not None and len(entropy) > 0:
                f.create_dataset("entropy", data=np.asarray(entropy, dtype=np.float64))
            f.create_dataset("k_col_abs", data=np.float64(k_col_abs))
            f.create_dataset("k_col_tra", data=np.float64(k_col_tra))
            f.create_dataset("k_abs_tra", data=np.float64(k_abs_tra))
            f.create_dataset("k_combined", data=np.array(k_combined, dtype=np.float64))

        f.create_dataset("global_tallies", data=np.asarray(global_tallies, dtype=np.float64))

        # Tallies group
        tg = f.create_group("tallies")
        tg.attrs["n_tallies"] = np.uint64(len(user_specs))
        if user_specs:
            tg.attrs["ids"] = np.array([s.tally_id for s in user_specs], dtype=np.int32)

        # Collect all unique meshes (from user tallies + entropy_mesh)
        unique_meshes: dict[int, openmc.MeshBase] = {}
        if model.settings.entropy_mesh is not None and isinstance(
            model.settings.entropy_mesh, (openmc.RegularMesh, openmc.CylindricalMesh)
        ):
            unique_meshes[model.settings.entropy_mesh.id] = model.settings.entropy_mesh
        for spec in user_specs:
            for filt in spec.filters:
                if isinstance(filt, openmc.MeshFilter):
                    unique_meshes[filt.mesh.id] = filt.mesh

        mg = tg.create_group("meshes")
        mg.attrs["n_meshes"] = np.int32(len(unique_meshes))
        if unique_meshes:
            mg.attrs["ids"] = np.array(list(unique_meshes.keys()), dtype=np.int32)
            for m in unique_meshes.values():
                _write_mesh(mg, m)

        # Collect all unique filters
        unique_filters: dict[int, openmc.Filter] = {}
        for spec in user_specs:
            for filt in spec.filters:
                unique_filters[filt.id] = filt

        fg = tg.create_group("filters")
        fg.attrs["n_filters"] = np.uint64(len(unique_filters))
        if unique_filters:
            fg.attrs["ids"] = np.array(list(unique_filters.keys()), dtype=np.int32)
            for filt in unique_filters.values():
                _write_filter(fg, filt)

        # Write individual user tallies
        for spec in user_specs:
            sub = tg.create_group(f"tally {spec.tally_id}")
            sub.attrs["internal"] = np.int32(0)
            sub.attrs["multiply_density"] = np.int32(1)
            sub.attrs["higher_moments"] = np.int32(0)
            _write_str_dataset(sub, "name", spec.name)
            _write_str_dataset(sub, "estimator", spec.estimator)
            sub.create_dataset("n_realizations", data=np.int32(spec.n_realizations))
            sub.create_dataset("n_filters", data=np.uint64(len(spec.filters)))
            if spec.filters:
                sub.create_dataset(
                    "filters", data=np.array([flt.id for flt in spec.filters], dtype=np.int32)
                )
            _write_str_array(sub, "nuclides", spec.nuclides)
            sub.create_dataset("n_score_bins", data=np.uint64(spec.n_score_bins))
            _write_str_array(sub, "score_bins", spec.scores)

            # Results shape: (n_filter_bins, n_score_bins, 2) -> [..., 0]=sum, [..., 1]=sum_sq
            res_sum = spec.sum_buf.detach().cpu().numpy()
            res_sq = spec.sum_sq_buf.detach().cpu().numpy()
            results = np.stack([res_sum, res_sq], axis=-1).astype(np.float64)
            sub.create_dataset("results", data=results)

        # Runtime group
        rtg = f.create_group("runtime")
        for key, val in runtime.items():
            rtg.create_dataset(key, data=np.float64(val))

        # Source bank
        if source_bank is not None:
            n_src = len(source_bank["rx"])
            sb = np.zeros(n_src, dtype=SOURCE_SITE_DTYPE)
            sb["r"]["x"] = source_bank["rx"]
            sb["r"]["y"] = source_bank["ry"]
            sb["r"]["z"] = source_bank["rz"]
            sb["u"]["x"] = source_bank["ux"]
            sb["u"]["y"] = source_bank["uy"]
            sb["u"]["z"] = source_bank["uz"]
            sb["E"] = source_bank["E"] if "E" in source_bank else source_bank["g"]
            sb["time"] = 0.0
            sb["wgt"] = source_bank["wgt"]
            sb["delayed_group"] = 0
            sb["surf_id"] = 0
            sb["particle"] = 0
            f.create_dataset("source_bank", data=sb)

    return filepath
