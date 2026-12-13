"""Per-cell diagnostics are lossless, optional, and checkpoint-safe."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from tests._helpers import assert_cultures_bitwise_equal, run_steps
from tests.test_individual_deformation_output import make_culture
from tumorsphere.core.cell_deformation_output import COUNT_NAMES
from tumorsphere.core.output import create_output_demux, reconfigure_output_demux


def configure(culture, directory, save_step=100):
    requested = create_output_demux(
        "counts", ["binary_deformation_counts"], str(directory),
        save_step_binary_deformation_counts=save_step,
    )
    culture.output, _ = reconfigure_output_demux(culture.output, requested)


def read_counts(directory):
    blocks, coverage = [], []
    for path in sorted(Path(directory).glob("binary_deformation_counts/*/counts_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            assert tuple(data["count_names"]) == COUNT_NAMES
            assert data["counts"].dtype == np.uint32
            blocks.append(data["counts"])
            coverage.append((int(data["tic_start"]), int(data["tic_end"])))
    assert blocks
    return np.sum(blocks, axis=0, dtype=np.uint64), coverage


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_individual_counts_balance_and_dynamics(backend, tmp_path):
    control, observed = make_culture(backend), make_culture(backend)
    configure(observed, tmp_path, save_step=7)
    run_steps(control, 0, 20)
    run_steps(observed, 0, 20)
    assert_cultures_bitwise_equal(control, observed)
    matrix, coverage = read_counts(tmp_path)
    assert coverage == [(1, 7), (8, 14), (15, 20)]
    totals = dict(zip(COUNT_NAMES, matrix.sum(axis=0)))
    global_counts = observed.deformation_event_counts
    for name in COUNT_NAMES:
        if name in global_counts:
            assert totals[name] == global_counts[name], name
    assert totals["round_elongation_successes"] > 0
    assert totals["round_elongation_proposals"] == 5 * totals["round_elongation_attempts"]
    assert totals["contraction_requests"] == (
        totals["contraction_events"] + totals["contraction_overlap_rejections"]
    )
    col = dict(zip(COUNT_NAMES, matrix.T))
    assert np.all(col["round_elongation_attempts"] <= col["round_sweep_visits"])
    assert np.all(col["contraction_requests"] <= col["elliptical_sweep_visits"])
    assert np.all(col["round_elongation_successes"] <= col["round_elongation_valid_proposals"])


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("accepted", [True, False])
def test_individual_contraction_requests(backend, accepted, tmp_path, monkeypatch):
    culture = make_culture(backend, n=1, rho=0.01)
    culture.initial_fraction_elongated = 1.0
    culture.contraction_overlap_safety_ratio = 0.8
    configure(culture, tmp_path)
    run_steps(culture, 0, 1)
    culture.cells[0].shrink = True
    monkeypatch.setattr(culture, "_calculate_max_normalized_overlap",
                        lambda **kw: 0.2 if accepted else 0.9)
    run_steps(culture, 1, 2)
    matrix, _ = read_counts(tmp_path)
    counts = dict(zip(COUNT_NAMES, matrix[0]))
    assert counts["contraction_requests"] == 1
    assert counts["contraction_events"] == int(accepted)
    assert counts["contraction_overlap_rejections"] == int(not accepted)


def test_restart_and_enable_counts(tmp_path):
    observed, control = make_culture("numpy"), make_culture("numpy")
    # Enable after t=4, using a pre-instrumentation checkpoint.
    checkpoint = tmp_path / "old.pkl"
    observed.simulate(4, 0, str(checkpoint))
    run_steps(control, 0, 4)
    with checkpoint.open("rb") as stream:
        observed, tic, state = pickle.load(stream)
    observed.rng.bit_generator.state = state
    configure(observed, tmp_path / "restart", save_step=3)
    configure(control, tmp_path / "control", save_step=3)
    checkpoint = tmp_path / "new.pkl"
    observed.simulate(7, tic, str(checkpoint))
    observed.simulate(11, 7, None)
    with checkpoint.open("rb") as stream:
        restored, tic, state = pickle.load(stream)
    restored.rng.bit_generator.state = state
    configure(restored, tmp_path / "restart", save_step=3)
    run_steps(restored, tic, 15)
    run_steps(control, 4, 15)
    assert_cultures_bitwise_equal(control, restored)
    actual, coverage = read_counts(tmp_path / "restart")
    expected, _ = read_counts(tmp_path / "control")
    np.testing.assert_array_equal(actual, expected)
    assert [k for a, b in coverage for k in range(a, b + 1)] == list(range(5, 16))


def test_public_api_counts_on_resume(tmp_path):
    from tests.test_backend_checkpoint import make_simulation

    initial = make_simulation("numpy", 4)
    initial.simulate_parallel(sql=False, number_of_processes=1, output_dir=str(tmp_path))
    resumed = make_simulation("numpy", 8)
    resumed.simulate_parallel(
        sql=False, number_of_processes=1, output_dir=str(tmp_path),
        binary_deformation_counts=True, save_step_binary_deformation_counts=3,
    )
    _, coverage = read_counts(tmp_path)
    assert coverage == [(5, 6), (7, 8)]
