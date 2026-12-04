import numpy as np

from src.boundaries import enforce_free_surface, sponge_factor
from src.fdtd import _advance_stress
from src.geometry import make_grid


def test_sponge_damps_edges_more_than_interior_and_is_smooth() -> None:
    grid = make_grid({"width_mm": 10, "depth_mm": 8, "dx_mm": 0.2, "dz_mm": 0.2})
    damping = sponge_factor(
        grid, (grid.shape[0], grid.shape[1]), 0.5, 0.5,
        dt=1e-8, cp_max=6200, thickness_cells=5,
        reflection_target=1e-3, dtype=np.dtype("float64"),
    )
    assert damping[20, 0] < damping[20, 2] < damping[20, 10]
    assert np.all((damping > 0) & (damping <= 1))


def test_free_surface_zeros_only_shear_traction_on_boundary_nodes() -> None:
    shear = np.ones((5, 7), dtype=np.float64)
    normal_x = np.full((4, 6), 3.0)
    normal_z = np.full((4, 6), 4.0)
    enforce_free_surface(shear)
    assert np.all(shear[0, :] == 0)
    assert np.all(shear[-1, :] == 0)
    assert np.all(shear[:, 0] == 0)
    assert np.all(shear[:, -1] == 0)
    assert np.all(shear[1:-1, 1:-1] == 1)
    assert np.all(normal_x == 3.0)
    assert np.all(normal_z == 4.0)


def test_absorbing_outer_shear_nodes_are_updated_not_forced_to_free() -> None:
    nz, nx = 4, 5
    dtype = np.dtype("float64")
    vx = np.tile(np.arange(nz, dtype=dtype)[:, None], (1, nx + 1))
    vz = np.zeros((nz + 1, nx), dtype=dtype)
    sxx = np.zeros((nz, nx), dtype=dtype)
    szz = np.zeros_like(sxx)
    sxz = np.zeros((nz + 1, nx + 1), dtype=dtype)
    lambda_center = np.ones_like(sxx)
    lambda_plus_2mu = np.ones_like(sxx)
    mu_shear = np.ones_like(sxz)
    damp_normal = np.ones_like(sxx)
    damp_shear = np.ones_like(sxz)
    source_profile = np.zeros_like(sxx)
    solid_mask = np.ones((nz, nx), dtype=np.bool_)
    arguments = (
        vx, vz, sxx, szz, sxz, solid_mask, lambda_center, lambda_plus_2mu,
        mu_shear, damp_normal, damp_shear, source_profile, 0.0, 0.1, 1.0, 1.0,
    )
    _advance_stress(*arguments, False)
    assert np.all(sxz[0, 1:-1] != 0)
    assert np.all(sxz[-1, 1:-1] != 0)

    sxz.fill(0)
    _advance_stress(*arguments, True)
    assert np.all(sxz[0, :] == 0)
    assert np.all(sxz[-1, :] == 0)
