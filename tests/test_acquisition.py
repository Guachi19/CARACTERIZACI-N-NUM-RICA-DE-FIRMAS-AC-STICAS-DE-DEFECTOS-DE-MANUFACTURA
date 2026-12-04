import h5py
import numpy as np

from src.acquisition import (
    _case_acquisition_hash,
    _fmc_matches,
    _features_for_trace,
    _read_checkpoint,
    _write_checkpoint,
)


def test_trace_features_use_physical_time_and_signal_energy() -> None:
    times = np.arange(5, dtype=np.float64) * 0.25
    trace = np.array([0.0, 1.0, 0.0, -1.0, 0.0])

    features = _features_for_trace(trace, times, 0.05)

    assert features["amplitude_max_abs_m_s"] == 1.0
    assert np.isclose(features["rms_m_s"], np.sqrt(0.4))
    assert np.isclose(features["signal_energy_m2_s"], 0.5)
    assert features["arrival_time_s"] == 0.25


def test_transmitter_checkpoint_round_trip_and_hash_validation(tmp_path) -> None:
    traces = np.arange(12, dtype=np.float32).reshape(3, 4)
    time = np.arange(4, dtype=np.float64) * 1e-8
    path = tmp_path / "tx.h5"

    _write_checkpoint(path, "same-config", 1, traces, time, 2.5)

    restored = _read_checkpoint(path, "same-config", 3, 4)
    assert restored is not None
    assert np.array_equal(restored[0], traces)
    assert restored[1] == 2.5
    assert _read_checkpoint(path, "different-config", 3, 4) is None


def test_case_hash_changes_with_external_geometry_or_mask() -> None:
    positions = np.array([[10.0, 1.0], [13.0, 1.0]])
    mask = np.zeros((4, 5), dtype=np.bool_)
    changed_mask = mask.copy()
    changed_mask[2, 2] = True

    base = _case_acquisition_hash("external", positions, mask)
    assert _case_acquisition_hash("other", positions, mask) != base
    assert _case_acquisition_hash("external", positions + 0.1, mask) != base
    assert _case_acquisition_hash("external", positions, changed_mask) != base


def test_complete_fmc_cache_requires_matching_geometry_and_sampling(tmp_path) -> None:
    path = tmp_path / "D01_fmc.h5"
    mask = np.zeros((3, 5), dtype=np.bool_)
    mask[1, 2] = True
    traces = np.zeros((2, 2, 4), dtype=np.float32)
    positions_m = np.array([[0.01, 0.001], [0.013, 0.001]])
    time = np.arange(4, dtype=np.float64) * 1e-8
    with h5py.File(path, "w") as archive:
        archive.attrs["complete"] = True
        archive.attrs["external_hash"] = "physics-hash"
        archive.attrs["case_id"] = "D01"
        archive.attrs["signal_units"] = "m/s"
        archive.attrs["receiver_component"] = "vz"
        archive.attrs["acquisition_hash"] = "legacy-cache-key"
        archive.create_dataset("fmc_raw", data=traces)
        archive.create_dataset("transducer_positions", data=positions_m)
        archive.create_dataset("time", data=time)
        archive.create_dataset("ground_truth", data=mask.astype(np.uint8))

    accepted = _fmc_matches(
        path,
        "physics-hash",
        "D01",
        mask,
        traces.shape,
        time,
        positions_m,
    )
    assert accepted is not None
    assert _fmc_matches(
        path,
        "physics-hash",
        "D01",
        np.zeros_like(mask),
        traces.shape,
        time,
        positions_m,
    ) is None
