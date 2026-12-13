"""All five binary diagnostics must coexist across a checkpoint rollback."""

import pickle

import numpy as np
import pytest

from tests._helpers import assert_cultures_bitwise_equal
from tests.test_binary_output import read_frames
from tests.test_cell_deformation_counts import read_counts
from tests.test_deformation_sweeps import columns, coverage, read_blocks
from tests.test_individual_deformation_output import make_culture, read_events
from tests.test_mechanical_output import read_mechanics
from tumorsphere.core.output import create_output_demux, reconfigure_output_demux


def configure(culture, directory):
    requested = create_output_demux(
        "combined",
        ["binary_pos_ar", "binary_deformation_events",
         "binary_deformation_counts", "binary_mechanical_par",
         "binary_deformation_sweeps"],
        str(directory),
        save_step_binary_pos_ar=1,
        binary_pos_ar_dtype="float64",
        save_step_binary_deformation_events=3,
        save_step_binary_deformation_counts=3,
        save_step_binary_mechanical_par=3,
        binary_mechanical_par_dtype="float64",
        save_step_binary_deformation_sweeps=3,
        binary_deformation_sweeps_store_order=True,
    )
    culture.output, _ = reconfigure_output_demux(culture.output, requested)


def assert_same_array(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def assert_coverage(intervals):
    assert [k for first, last in intervals for k in range(first, last + 1)] == list(range(1, 16))


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_all_binary_outputs_resume_together(backend, tmp_path):
    control, observed, baseline = [make_culture(backend, rho=0.84) for _ in range(3)]
    control_dir, restart_dir = tmp_path / "control", tmp_path / "restart"
    configure(control, control_dir)
    configure(observed, restart_dir)
    checkpoint = tmp_path / "state.pkl"
    observed.simulate(7, 0, str(checkpoint))
    # Deliberately persist a suffix beyond the durable checkpoint.
    observed.simulate(11, 7, None)
    with checkpoint.open("rb") as stream:
        restored, tic, rng = pickle.load(stream)
    restored.rng.bit_generator.state = rng
    configure(restored, restart_dir)
    restored.simulate(15, tic, None)
    control.simulate(15, 0, None)
    baseline.simulate(15, 0, None)
    assert_cultures_bitwise_equal(control, restored)
    assert_cultures_bitwise_equal(baseline, restored)

    frames, reference = read_frames(restart_dir), read_frames(control_dir)
    np.testing.assert_array_equal(frames["tic"], np.arange(16))
    for name in reference:
        assert_same_array(frames[name], reference[name])
    for reader in (read_events, read_counts):
        actual, intervals = reader(restart_dir)
        expected, _ = reader(control_dir)
        assert_coverage(intervals)
        assert_same_array(actual, expected)
    actual, intervals = read_mechanics(restart_dir)
    expected, _ = read_mechanics(control_dir)
    assert_coverage(intervals)
    for name in expected:
        assert_same_array(actual[name], expected[name])
    blocks = read_blocks(restart_dir)
    assert_coverage(coverage(blocks))
    for actual, expected in zip(columns(blocks), columns(read_blocks(control_dir))):
        assert_same_array(actual, expected)
