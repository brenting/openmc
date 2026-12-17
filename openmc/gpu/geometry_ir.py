"""Compile OpenMC CSG Geometry (Surfaces, Regions, Cells, Universes, RectLattices)
into flat Structure-of-Arrays (SoA) PyTorch GPU tensors."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

import openmc
from openmc.region import Complement, Intersection, Union
from openmc.surface import Halfspace

# Surface type codes
SURF_XPLANE = 0
SURF_YPLANE = 1
SURF_ZPLANE = 2
SURF_PLANE = 3
SURF_XCYL = 4
SURF_YCYL = 5
SURF_ZCYL = 6
SURF_SPHERE = 7

# Boundary condition codes
BC_TRANSMISSION = 0
BC_VACUUM = 1
BC_REFLECTIVE = 2
BC_WHITE = 3

# RPN operator tokens
OP_AND = -1_000_001
OP_OR = -1_000_002
OP_NOT = -1_000_003

# Cell fill type codes
FILL_MATERIAL = 0
FILL_UNIVERSE = 1
FILL_RECT_LATTICE = 2
FILL_VOID = 3


@dataclass
class CompiledGeometry:
    """Flat GPU-resident representation of an OpenMC CSG + Lattice geometry."""

    # Mappings from OpenMC IDs to dense 0-based indices
    surface_id_to_idx: dict[int, int]
    cell_id_to_idx: dict[int, int]
    universe_id_to_idx: dict[int, int]
    lattice_id_to_idx: dict[int, int]

    root_universe_idx: int
    max_coord_levels: int
    n_surfaces: int
    n_cells: int
    n_universes: int
    n_lattices: int

    # Surface SoA tensors (length n_surfaces)
    surf_type: torch.Tensor
    surf_bc: torch.Tensor
    surf_albedo: torch.Tensor
    surf_c0: torch.Tensor
    surf_c1: torch.Tensor
    surf_c2: torch.Tensor
    surf_c3: torch.Tensor

    # Cell SoA tensors (length n_cells)
    cell_id: torch.Tensor
    cell_fill_type: torch.Tensor
    cell_fill_idx: torch.Tensor
    cell_rpn_start: torch.Tensor
    cell_rpn_count: torch.Tensor
    cell_surf_start: torch.Tensor
    cell_surf_count: torch.Tensor
    cell_trans_x: torch.Tensor
    cell_trans_y: torch.Tensor
    cell_trans_z: torch.Tensor

    # Flattened RPN & cell surface lists
    rpn_tokens: torch.Tensor
    cell_surfs: torch.Tensor

    # Universe SoA tensors (length n_universes)
    univ_id: torch.Tensor
    univ_cell_start: torch.Tensor
    univ_cell_count: torch.Tensor
    univ_cells: torch.Tensor

    # RectLattice SoA tensors (length max(1, n_lattices))
    lat_nx: torch.Tensor
    lat_ny: torch.Tensor
    lat_nz: torch.Tensor
    lat_is_3d: torch.Tensor
    lat_llx: torch.Tensor
    lat_lly: torch.Tensor
    lat_llz: torch.Tensor
    lat_px: torch.Tensor
    lat_py: torch.Tensor
    lat_pz: torch.Tensor
    lat_outer_univ: torch.Tensor
    lat_univ_offset: torch.Tensor
    lat_univs: torch.Tensor

    # Surface-to-cell neighbor adjacency CSR tables (for O(1) large-universe crossings)
    surf_nb_start: torch.Tensor
    surf_nb_count: torch.Tensor
    surf_nb_cells: torch.Tensor
    surf_nb_univs: torch.Tensor

    # Compile-time feature flags for Triton dead-code elimination
    has_xplane: bool = True
    has_yplane: bool = True
    has_zplane: bool = False
    has_plane: bool = False
    has_xcyl: bool = False
    has_ycyl: bool = False
    has_zcyl: bool = False
    has_sphere: bool = False
    has_quad: bool = False
    has_white_bc: bool = False
    has_lattice: bool = False
    has_translation: bool = False
    has_neighbor_list: bool = False


def _region_to_rpn(region, surf_id_to_idx: dict[int, int], tokens: list[int], surfs_seen: set[int]):
    """Convert an OpenMC Region AST into postfix RPN integer tokens."""
    if region is None:
        return
    if isinstance(region, Halfspace):
        sidx = surf_id_to_idx[region.surface.id]
        surfs_seen.add(sidx)
        tok = (sidx + 1) if region.side == "+" else -(sidx + 1)
        tokens.append(tok)
    elif isinstance(region, Intersection):
        children = list(region)
        if not children:
            return
        _region_to_rpn(children[0], surf_id_to_idx, tokens, surfs_seen)
        for child in children[1:]:
            _region_to_rpn(child, surf_id_to_idx, tokens, surfs_seen)
            tokens.append(OP_AND)
    elif isinstance(region, Union):
        children = list(region)
        if not children:
            return
        _region_to_rpn(children[0], surf_id_to_idx, tokens, surfs_seen)
        for child in children[1:]:
            _region_to_rpn(child, surf_id_to_idx, tokens, surfs_seen)
            tokens.append(OP_OR)
    elif isinstance(region, Complement):
        _region_to_rpn(region.node, surf_id_to_idx, tokens, surfs_seen)
        tokens.append(OP_NOT)
    else:
        raise NotImplementedError(f"Unsupported region type for GPU backend: {type(region)}")


def _encode_surface(surf: openmc.Surface) -> tuple[int, int, float, float, float, float, float]:
    """Encode an OpenMC Surface into (type, bc, albedo, c0, c1, c2, c3)."""
    bc_map = {
        "transmission": BC_TRANSMISSION,
        "vacuum": BC_VACUUM,
        "reflective": BC_REFLECTIVE,
        "white": BC_WHITE,
    }
    if surf.boundary_type not in bc_map:
        raise NotImplementedError(
            f"Boundary type '{surf.boundary_type}' on surface {surf.id} is not supported on GPU."
        )
    bc = bc_map[surf.boundary_type]
    albedo = float(getattr(surf, "albedo", 1.0))

    stype = surf.type
    coeffs = surf.coefficients
    if stype == "x-plane":
        return SURF_XPLANE, bc, albedo, float(coeffs["x0"]), 0.0, 0.0, 0.0
    if stype == "y-plane":
        return SURF_YPLANE, bc, albedo, float(coeffs["y0"]), 0.0, 0.0, 0.0
    if stype == "z-plane":
        return SURF_ZPLANE, bc, albedo, float(coeffs["z0"]), 0.0, 0.0, 0.0
    if stype == "plane":
        return (
            SURF_PLANE, bc, albedo,
            float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"]), float(coeffs["d"]),
        )
    if stype == "x-cylinder":
        r = float(coeffs["r"])
        return SURF_XCYL, bc, albedo, float(coeffs["y0"]), float(coeffs["z0"]), r * r, 0.0
    if stype == "y-cylinder":
        r = float(coeffs["r"])
        return SURF_YCYL, bc, albedo, float(coeffs["x0"]), float(coeffs["z0"]), r * r, 0.0
    if stype == "z-cylinder":
        r = float(coeffs["r"])
        return SURF_ZCYL, bc, albedo, float(coeffs["x0"]), float(coeffs["y0"]), r * r, 0.0
    if stype == "sphere":
        r = float(coeffs["r"])
        return (
            SURF_SPHERE, bc, albedo,
            float(coeffs["x0"]), float(coeffs["y0"]), float(coeffs["z0"]), r * r,
        )
    raise NotImplementedError(
        f"Surface type '{stype}' (surface {surf.id}) is not yet supported on GPU."
    )


def compile_geometry(
    geometry: openmc.Geometry,
    material_id_to_idx: dict[int, int],
    device: torch.device,
    float_dtype: torch.dtype,
) -> CompiledGeometry:
    """Compile an OpenMC Geometry into flat GPU SoA tensors."""
    root = geometry.root_universe
    if root is None:
        raise ValueError("Geometry has no root_universe.")

    # Match OpenMC's Geometry.to_xml_element(): merge redundant surfaces when requested
    if getattr(geometry, "merge_surfaces", False):
        geometry.remove_redundant_surfaces()

    # Collect all reachable universes, cells, lattices, surfaces
    all_universes = geometry.get_all_universes()
    all_cells = geometry.get_all_cells()
    all_lattices = geometry.get_all_lattices()
    all_surfaces = geometry.get_all_surfaces()

    surf_list = [all_surfaces[k] for k in sorted(all_surfaces)]
    cell_list = [all_cells[k] for k in sorted(all_cells)]
    univ_list = [all_universes[k] for k in sorted(all_universes)]
    lat_list = [all_lattices[k] for k in sorted(all_lattices)]

    surf_id_to_idx = {s.id: i for i, s in enumerate(surf_list)}
    cell_id_to_idx = {c.id: i for i, c in enumerate(cell_list)}
    univ_id_to_idx = {u.id: i for i, u in enumerate(univ_list)}
    lat_id_to_idx = {l.id: i for i, l in enumerate(lat_list)}

    # Encode surfaces
    n_surf = len(surf_list)
    s_type = np.zeros(max(1, n_surf), dtype=np.int32)
    s_bc = np.zeros(max(1, n_surf), dtype=np.int32)
    s_alb = np.ones(max(1, n_surf), dtype=np.float64)
    s_c0 = np.zeros(max(1, n_surf), dtype=np.float64)
    s_c1 = np.zeros(max(1, n_surf), dtype=np.float64)
    s_c2 = np.zeros(max(1, n_surf), dtype=np.float64)
    s_c3 = np.zeros(max(1, n_surf), dtype=np.float64)
    for i, surf in enumerate(surf_list):
        st, bc, alb, c0, c1, c2, c3 = _encode_surface(surf)
        s_type[i] = st
        s_bc[i] = bc
        s_alb[i] = alb
        s_c0[i] = c0
        s_c1[i] = c1
        s_c2[i] = c2
        s_c3[i] = c3

    # Encode cells
    n_cells = len(cell_list)
    c_id = np.zeros(n_cells, dtype=np.int32)
    c_fill_type = np.zeros(n_cells, dtype=np.int32)
    c_fill_idx = np.full(n_cells, -1, dtype=np.int32)
    c_rpn_start = np.zeros(n_cells, dtype=np.int32)
    c_rpn_count = np.zeros(n_cells, dtype=np.int32)
    c_surf_start = np.zeros(n_cells, dtype=np.int32)
    c_surf_count = np.zeros(n_cells, dtype=np.int32)
    c_tx = np.zeros(n_cells, dtype=np.float64)
    c_ty = np.zeros(n_cells, dtype=np.float64)
    c_tz = np.zeros(n_cells, dtype=np.float64)

    rpn_tokens_list: list[int] = []
    cell_surfs_list: list[int] = []

    for i, cell in enumerate(cell_list):
        c_id[i] = cell.id
        if cell.rotation is not None:
            raise NotImplementedError(f"Cell {cell.id} rotation is not yet supported on GPU.")
        if cell.translation is not None:
            c_tx[i], c_ty[i], c_tz[i] = [float(x) for x in cell.translation]

        fill = cell.fill
        if fill is None:
            c_fill_type[i] = FILL_VOID
            c_fill_idx[i] = -1
        elif isinstance(fill, openmc.Material):
            c_fill_type[i] = FILL_MATERIAL
            c_fill_idx[i] = material_id_to_idx[fill.id]
        elif isinstance(fill, openmc.Universe):
            if isinstance(fill, openmc.DAGMCUniverse):
                raise NotImplementedError("DAGMCUniverse is not supported in GPU CSG backend.")
            c_fill_type[i] = FILL_UNIVERSE
            c_fill_idx[i] = univ_id_to_idx[fill.id]
        elif isinstance(fill, openmc.RectLattice):
            c_fill_type[i] = FILL_RECT_LATTICE
            c_fill_idx[i] = lat_id_to_idx[fill.id]
        else:
            raise NotImplementedError(
                f"Cell {cell.id} fill type '{type(fill).__name__}' is not supported on GPU."
            )

        c_rpn_start[i] = len(rpn_tokens_list)
        surfs_seen: set[int] = set()
        _region_to_rpn(cell.region, surf_id_to_idx, rpn_tokens_list, surfs_seen)
        c_rpn_count[i] = len(rpn_tokens_list) - c_rpn_start[i]

        c_surf_start[i] = len(cell_surfs_list)
        for sidx in sorted(surfs_seen):
            cell_surfs_list.append(sidx)
        c_surf_count[i] = len(cell_surfs_list) - c_surf_start[i]

    if not rpn_tokens_list:
        rpn_tokens_list = [0]
    if not cell_surfs_list:
        cell_surfs_list = [0]

    # Encode universes
    n_univ = len(univ_list)
    u_id = np.zeros(n_univ, dtype=np.int32)
    u_cell_start = np.zeros(n_univ, dtype=np.int32)
    u_cell_count = np.zeros(n_univ, dtype=np.int32)
    u_cells_list: list[int] = []
    for i, univ in enumerate(univ_list):
        u_id[i] = univ.id
        u_cell_start[i] = len(u_cells_list)
        for cid in univ.cells:
            u_cells_list.append(cell_id_to_idx[cid])
        u_cell_count[i] = len(u_cells_list) - u_cell_start[i]

    # Encode rectangular lattices
    n_lat = len(lat_list)
    lat_alloc = max(1, n_lat)
    l_nx = np.ones(lat_alloc, dtype=np.int32)
    l_ny = np.ones(lat_alloc, dtype=np.int32)
    l_nz = np.ones(lat_alloc, dtype=np.int32)
    l_is_3d = np.zeros(lat_alloc, dtype=np.int32)
    l_llx = np.zeros(lat_alloc, dtype=np.float64)
    l_lly = np.zeros(lat_alloc, dtype=np.float64)
    l_llz = np.zeros(lat_alloc, dtype=np.float64)
    l_px = np.ones(lat_alloc, dtype=np.float64)
    l_py = np.ones(lat_alloc, dtype=np.float64)
    l_pz = np.ones(lat_alloc, dtype=np.float64)
    l_outer = np.full(lat_alloc, -1, dtype=np.int32)
    l_offset = np.zeros(lat_alloc, dtype=np.int32)
    l_univs_list: list[int] = []

    for i, lat in enumerate(lat_list):
        if not isinstance(lat, openmc.RectLattice):
            raise NotImplementedError(
                f"Lattice {lat.id} of type {type(lat).__name__} is not supported on GPU."
            )
        shape = lat.shape
        l_offset[i] = len(l_univs_list)
        if lat.outer is not None:
            l_outer[i] = univ_id_to_idx[lat.outer.id]

        if len(shape) == 2:
            nx, ny = int(shape[0]), int(shape[1])
            nz = 1
            l_nx[i], l_ny[i], l_nz[i] = nx, ny, 1
            l_is_3d[i] = 0
            l_llx[i], l_lly[i] = float(lat.lower_left[0]), float(lat.lower_left[1])
            l_px[i], l_py[i] = float(lat.pitch[0]), float(lat.pitch[1])
            # OpenMC 2D RectLattice convention: universes[row][col] has row=0 at iy=ny-1 (top)
            flat = np.empty(nx * ny, dtype=np.int32)
            for row in range(ny):
                iy = ny - 1 - row
                for col in range(nx):
                    flat[iy * nx + col] = univ_id_to_idx[lat.universes[row][col].id]
            l_univs_list.extend(flat.tolist())
        elif len(shape) == 3:
            nx, ny, nz = int(shape[0]), int(shape[1]), int(shape[2])
            l_nx[i], l_ny[i], l_nz[i] = nx, ny, nz
            l_is_3d[i] = 1
            l_llx[i], l_lly[i], l_llz[i] = [float(x) for x in lat.lower_left]
            l_px[i], l_py[i], l_pz[i] = [float(x) for x in lat.pitch]
            flat = np.empty(nx * ny * nz, dtype=np.int32)
            for iz in range(nz):
                for row in range(ny):
                    iy = ny - 1 - row
                    for col in range(nx):
                        flat[iz * nx * ny + iy * nx + col] = univ_id_to_idx[
                            lat.universes[iz][row][col].id
                        ]
            l_univs_list.extend(flat.tolist())
        else:
            raise ValueError(f"Unsupported RectLattice dimension: {shape}")

    if not l_univs_list:
        l_univs_list = [0]

    # Compute static max_coord_levels via DFS
    root_idx = univ_id_to_idx[root.id]

    def _depth(uidx: int) -> int:
        best = 1
        start = int(u_cell_start[uidx])
        count = int(u_cell_count[uidx])
        for k in range(start, start + count):
            cidx = u_cells_list[k]
            ftype = int(c_fill_type[cidx])
            fidx = int(c_fill_idx[cidx])
            if ftype == FILL_UNIVERSE:
                best = max(best, 1 + _depth(fidx))
            elif ftype == FILL_RECT_LATTICE:
                off = int(l_offset[fidx])
                total = int(l_nx[fidx] * l_ny[fidx] * l_nz[fidx])
                sub_univs = set(l_univs_list[off : off + total])
                if l_outer[fidx] >= 0:
                    sub_univs.add(int(l_outer[fidx]))
                for su in sub_univs:
                    best = max(best, 1 + _depth(su))
        return best

    max_levels = _depth(root_idx)

    # Build surface-to-cell neighbor CSR lists (only for surfaces with <= 16 incident cells)
    surf_incident: list[list[tuple[int, int]]] = [[] for _ in range(max(1, n_surf))]
    for uidx in range(n_univ):
        ust = int(u_cell_start[uidx])
        ucnt = int(u_cell_count[uidx])
        for k in range(ust, ust + ucnt):
            cidx = u_cells_list[k]
            sst = int(c_surf_start[cidx])
            scnt = int(c_surf_count[cidx])
            for m in range(sst, sst + scnt):
                sidx = cell_surfs_list[m]
                surf_incident[sidx].append((cidx, uidx))

    s_nb_start = np.zeros(max(1, n_surf), dtype=np.int32)
    s_nb_count = np.zeros(max(1, n_surf), dtype=np.int32)
    nb_cells_list: list[int] = []
    nb_univs_list: list[int] = []
    for sidx in range(n_surf):
        inc = surf_incident[sidx]
        if 0 < len(inc) <= 16:
            s_nb_start[sidx] = len(nb_cells_list)
            s_nb_count[sidx] = len(inc)
            for cidx, uidx in inc:
                nb_cells_list.append(cidx)
                nb_univs_list.append(uidx)

    max_univ_cells = int(u_cell_count.max()) if n_univ > 0 else 0
    has_neighbor_list = bool(max_univ_cells > 8 and len(nb_cells_list) > 0)
    if not nb_cells_list:
        nb_cells_list = [0]
        nb_univs_list = [-1]

    def _ti(arr):
        return torch.as_tensor(arr, dtype=torch.int32, device=device)

    def _tf(arr):
        return torch.as_tensor(arr, dtype=float_dtype, device=device)

    has_xplane = bool(n_surf > 0 and np.any(s_type[:n_surf] == SURF_XPLANE))
    has_yplane = bool(n_surf > 0 and np.any(s_type[:n_surf] == SURF_YPLANE))
    has_zplane = bool(n_surf > 0 and np.any(s_type[:n_surf] == SURF_ZPLANE))
    has_plane = bool(n_surf > 0 and np.any(s_type[:n_surf] == SURF_PLANE))
    has_xcyl = bool(n_surf > 0 and np.any(s_type[:n_surf] == SURF_XCYL))
    has_ycyl = bool(n_surf > 0 and np.any(s_type[:n_surf] == SURF_YCYL))
    has_zcyl = bool(n_surf > 0 and np.any(s_type[:n_surf] == SURF_ZCYL))
    has_sphere = bool(n_surf > 0 and np.any(s_type[:n_surf] == SURF_SPHERE))
    has_quad = has_xcyl or has_ycyl or has_zcyl or has_sphere
    has_white_bc = bool(n_surf > 0 and np.any(s_bc[:n_surf] == BC_WHITE))
    has_lattice = n_lat > 0
    has_translation = bool(np.any(c_tx != 0.0) or np.any(c_ty != 0.0) or np.any(c_tz != 0.0))

    return CompiledGeometry(
        surface_id_to_idx=surf_id_to_idx,
        cell_id_to_idx=cell_id_to_idx,
        universe_id_to_idx=univ_id_to_idx,
        lattice_id_to_idx=lat_id_to_idx,
        root_universe_idx=root_idx,
        max_coord_levels=max_levels,
        n_surfaces=n_surf,
        n_cells=n_cells,
        n_universes=n_univ,
        n_lattices=n_lat,
        surf_type=_ti(s_type),
        surf_bc=_ti(s_bc),
        surf_albedo=_tf(s_alb),
        surf_c0=_tf(s_c0),
        surf_c1=_tf(s_c1),
        surf_c2=_tf(s_c2),
        surf_c3=_tf(s_c3),
        cell_id=_ti(c_id),
        cell_fill_type=_ti(c_fill_type),
        cell_fill_idx=_ti(c_fill_idx),
        cell_rpn_start=_ti(c_rpn_start),
        cell_rpn_count=_ti(c_rpn_count),
        cell_surf_start=_ti(c_surf_start),
        cell_surf_count=_ti(c_surf_count),
        cell_trans_x=_tf(c_tx),
        cell_trans_y=_tf(c_ty),
        cell_trans_z=_tf(c_tz),
        rpn_tokens=_ti(np.array(rpn_tokens_list, dtype=np.int32)),
        cell_surfs=_ti(np.array(cell_surfs_list, dtype=np.int32)),
        univ_id=_ti(u_id),
        univ_cell_start=_ti(u_cell_start),
        univ_cell_count=_ti(u_cell_count),
        univ_cells=_ti(np.array(u_cells_list, dtype=np.int32)),
        lat_nx=_ti(l_nx),
        lat_ny=_ti(l_ny),
        lat_nz=_ti(l_nz),
        lat_is_3d=_ti(l_is_3d),
        lat_llx=_tf(l_llx),
        lat_lly=_tf(l_lly),
        lat_llz=_tf(l_llz),
        lat_px=_tf(l_px),
        lat_py=_tf(l_py),
        lat_pz=_tf(l_pz),
        lat_outer_univ=_ti(l_outer),
        lat_univ_offset=_ti(l_offset),
        lat_univs=_ti(np.array(l_univs_list, dtype=np.int32)),
        surf_nb_start=_ti(s_nb_start),
        surf_nb_count=_ti(s_nb_count),
        surf_nb_cells=_ti(np.array(nb_cells_list, dtype=np.int32)),
        surf_nb_univs=_ti(np.array(nb_univs_list, dtype=np.int32)),
        has_xplane=has_xplane,
        has_yplane=has_yplane,
        has_zplane=has_zplane,
        has_plane=has_plane,
        has_xcyl=has_xcyl,
        has_ycyl=has_ycyl,
        has_zcyl=has_zcyl,
        has_sphere=has_sphere,
        has_quad=has_quad,
        has_white_bc=has_white_bc,
        has_lattice=has_lattice,
        has_translation=has_translation,
        has_neighbor_list=has_neighbor_list,
    )
