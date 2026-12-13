"""Binary trajectories are observational and restart-safe."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from tests._helpers import assert_cultures_bitwise_equal, make_batch_culture
from tumorsphere.core.output import create_output_demux, reconfigure_output_demux


def configure(culture, directory, *, dtype="float64"):
    requested = create_output_demux(
        "identical", ["binary_pos_ar"], str(directory),
        save_step_binary_pos_ar=3, binary_pos_ar_dtype=dtype,
    )
    culture.output, _ = reconfigure_output_demux(culture.output, requested)


def read_frames(directory):
    blocks = []
    for path in sorted(Path(directory).glob("binary_pos_ar/*/frames_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            blocks.append({key: data[key] for key in data.files})
    assert blocks
    return {
        key: np.concatenate([block[key] for block in blocks], axis=0)
        for key in ("tic", "positions", "phi", "aspect_ratio")
    }


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_binary_trajectory_is_observational(backend, tmp_path):
    if backend == "numba":
        pytest.importorskip("numba")
    control = make_batch_culture(backend, eta=None)
    observed = make_batch_culture(backend, eta=None)
    configure(observed, tmp_path)
    control.simulate(8, 0, None)
    observed.simulate(8, 0, None)
    assert_cultures_bitwise_equal(control, observed)
    data = read_frames(tmp_path)
    np.testing.assert_array_equal(data["tic"], [0, 3, 6, 8])
    np.testing.assert_array_equal(data["positions"][-1], observed.cell_positions)
    np.testing.assert_array_equal(data["phi"][-1], observed.cell_phies)
    np.testing.assert_array_equal(
        data["aspect_ratio"][-1], [c.aspect_ratio for c in observed.cells]
    )


def test_resume_discards_uncheckpointed_suffix(tmp_path):
    control = make_batch_culture("numpy", eta=None)
    observed = make_batch_culture("numpy", eta=None)
    configure(observed, tmp_path)
    checkpoint = tmp_path / "checkpoint.pkl"
    observed.simulate(6, 0, str(checkpoint))
    # Generate output beyond the durable checkpoint, as after an interruption.
    observed.simulate(9, 6, None)
    with checkpoint.open("rb") as stream:
        restored, tic, state = pickle.load(stream)
    assert tic == 6
    restored.rng.bit_generator.state = state
    configure(restored, tmp_path)
    restored.simulate(12, tic, None)
    control.simulate(12, 0, None)
    assert_cultures_bitwise_equal(control, restored)
    data = read_frames(tmp_path)
    np.testing.assert_array_equal(data["tic"], [0, 3, 6, 9, 12])
    np.testing.assert_array_equal(data["positions"][-1], control.cell_positions)


def test_enable_after_checkpoint_and_float32(tmp_path):
    culture = make_batch_culture("numpy", eta=None)
    culture.simulate(5, 0, None)
    expected = culture.cell_positions.astype(np.float32)
    configure(culture, tmp_path, dtype="float32")
    culture.simulate(7, 5, None)
    data = read_frames(tmp_path)
    np.testing.assert_array_equal(data["tic"], [5, 6, 7])
    assert data["positions"].dtype == np.float32
    np.testing.assert_array_equal(data["positions"][0], expected)


def test_public_api_enables_binary_output_on_resume(tmp_path):
    from tests.test_backend_checkpoint import make_simulation

    initial = make_simulation("numpy", 4)
    initial.simulate_parallel(
        sql=False, number_of_processes=1, output_dir=str(tmp_path)
    )
    resumed = make_simulation("numpy", 8)
    resumed.simulate_parallel(
        sql=False, number_of_processes=1, output_dir=str(tmp_path),
        binary_pos_ar=True, save_step_binary_pos_ar=3,
    )
    np.testing.assert_array_equal(read_frames(tmp_path)["tic"], [4, 6, 8])
