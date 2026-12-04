import numpy as np

from src.reconstruction import (
    FMCData,
    estimate_source_time_offset,
    interpolate_time,
    reconstruct_tfm,
    reconstruction_coordinates,
    travel_times,
)


def test_time_interpolation_is_linear_and_zero_outside_record() -> None:
    time = np.array([0.0, 1.0, 2.0])
    signal = np.array([0.0, 2.0, 4.0])
    query = np.array([-0.1, 0.5, 1.5, 2.0, 2.1])

    result = interpolate_time(signal, time, query)

    assert np.allclose(result, [0.0, 1.0, 3.0, 4.0, 0.0])


def test_p_p_travel_times_use_actual_physical_positions() -> None:
    x = np.array([0.0, 1.0])
    z = np.array([0.0, 1.0])
    positions = np.array([[0.0, 0.0], [1.0, 0.0]])

    delays = travel_times(x, z, positions, cp_m_s=2.0)

    assert delays.shape == (2, 2, 2, 2)
    assert delays[0, 1, 0, 0] == 0.5


def test_timing_offset_uses_only_off_diagonal_control_paths() -> None:
    time = np.arange(0.0, 3.0 + 0.01, 0.01)
    positions = np.array([[0.0, 0.0], [1.0, 0.0]])
    cp = 1.0
    expected_offset = 0.7
    fmc = np.zeros((2, 2, time.size), dtype=np.float32)
    pulse_center = 1.0 / cp + expected_offset
    pulse = np.exp(-((time - pulse_center) / 0.08) ** 2)
    fmc[0, 1] = pulse
    fmc[1, 0] = pulse
    control = FMCData(
        case_id="D00",
        raw=fmc,
        residual=None,
        time_s=time,
        positions_m=positions,
        ground_truth=np.zeros((2, 2), dtype=np.uint8),
        cp_m_s=cp,
        cs_m_s=0.5,
        dx_m=0.1,
        dz_m=0.1,
        dt_s=0.01,
        configuration={},
    )

    offset, detail = estimate_source_time_offset(
        control, frequency_hz=1.0, source_t0_s=0.5, gate_half_width_s=0.5
    )

    assert np.isclose(offset, expected_offset, atol=0.01)
    assert detail["pairs_used"] == 2
    assert detail["defect_geometry_used"] is False


def test_tfm_localizes_synthetic_point_reflector_and_is_reproducible() -> None:
    x = np.linspace(0.001, 0.009, 41)
    z = np.linspace(0.001, 0.009, 41)
    positions = np.array([[0.002, 0.0], [0.004, 0.0], [0.006, 0.0], [0.008, 0.0]])
    cp = 6000.0
    offset = 0.7e-6
    time = np.arange(0.0, 8e-6, 2e-9)
    delays = travel_times(x, z, positions, cp)
    point_row = int(np.flatnonzero(np.isclose(z, 0.005))[0])
    point_col = int(np.flatnonzero(np.isclose(x, 0.005))[0])
    fmc = np.empty((4, 4, time.size), dtype=np.float32)
    for tx in range(4):
        for rx in range(4):
            arrival = delays[tx, rx, point_row, point_col] + offset
            fmc[tx, rx] = np.exp(-((time - arrival) / 0.04e-6) ** 2)

    first = reconstruct_tfm(fmc, time, positions, cp, x, z, offset)
    second = reconstruct_tfm(fmc, time, positions, cp, x, z, offset)
    peak_row, peak_col = np.unravel_index(np.argmax(first.envelope), first.envelope.shape)

    assert first.envelope.shape == (z.size, x.size)
    assert abs(x[peak_col] - 0.005) <= 0.0002
    assert abs(z[peak_row] - 0.005) <= 0.0002
    assert np.array_equal(first.coherent, second.coherent)
    assert np.array_equal(first.envelope, second.envelope)


def test_reconstruction_grid_uses_cell_centers_and_configured_spacing() -> None:
    x, z, dx, dz = reconstruction_coordinates(
        {"width_mm": 4.0, "depth_mm": 3.0}, resolution_mm=0.5
    )

    assert (z.size, x.size) == (6, 8)
    assert np.isclose(x[0], dx / 2)
    assert np.isclose(z[0], dz / 2)
    assert np.isclose(dx, 0.5e-3)
