"""Individual deformation records preserve dynamics and exact event times."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from tests._helpers import (
    assert_cultures_bitwise_equal, fixed_n_grosmann_culture, run_steps,
)
from tumorsphere.core.deformation_output import EVENT_TYPES
from tumorsphere.core.output import create_output_demux, reconfigure_output_demux


def make_culture(backend, n=32, rho=0.22):
    return fixed_n_grosmann_culture(
        backend=backend, seed=37, n=n, rho=rho, dimension=2,
        eta=None, d_phi=None, attempts=5, deformation_period=0.005,
        output_dir=None,
    )


def configure(culture, directory, *, save_step=100):
    requested = create_output_demux(
        "events", ["binary_deformation_events"], str(directory),
        save_step_binary_deformation_events=save_step,
    )
    culture.output, _ = reconfigure_output_demux(culture.output, requested)


def read_events(directory):
    blocks, coverage = [], []
    for path in sorted(Path(directory).glob(
        "binary_deformation_events/*/events_*.npz"
    )):
        with np.load(path, allow_pickle=False) as data:
            blocks.append(data["events"])
            coverage.append((int(data["tic_start"]), int(data["tic_end"])))
    assert blocks
    return np.concatenate(blocks), coverage


def select(rows, name):
    return rows[rows["event_type"] == EVENT_TYPES[name]]


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_event_history_is_observational_and_balanced(backend, tmp_path):
    control, observed = make_culture(backend), make_culture(backend)
    configure(observed, tmp_path, save_step=100)
    run_steps(control, 0, 20)
    run_steps(observed, 0, 20)
    assert_cultures_bitwise_equal(control, observed)
    rows, coverage = read_events(tmp_path)
    assert coverage == [(1, 20)]
    counts = observed.deformation_event_counts
    initial_E = int(observed.initial_number_of_cells * 0.5)
    final_E = sum(not c.is_round for c in observed.cells)
    births = select(rows, "round_elongation")
    deaths = select(rows, "contraction_accepted")
    rejections = select(rows, "contraction_rejected")
    assert len(births) > 0
    assert np.any(births["step"] < 20)
    assert len(births) == counts["round_elongation_successes"]
    assert len(deaths) == counts["contraction_events"]
    assert len(rejections) == counts["contraction_overlap_rejections"]
    assert final_E - initial_E == len(births) - len(deaths)
    assert np.all(births["ar_before"] == 1)
    assert np.all(births["ar_after"] == observed.aspect_ratio_max)
    assert np.all(births["n_proposals"] == 5)
    assert np.all((births["n_valid_proposals"] >= 1)
                  & (births["n_valid_proposals"] <= 5))
    assert np.all(births["proposed_max_overlap"] <= observed.overlap_threshold_ratio)
    jump = births["position_after"] - births["position_before"]
    jump -= observed.side * np.round(jump / observed.side)
    expected = observed.cell_radius * (np.sqrt(observed.aspect_ratio_max) - 1)
    np.testing.assert_allclose(np.linalg.norm(jump, axis=1), expected)
    keys = list(zip(rows["step"], rows["sweep_rank"], rows["event_order"]))
    assert keys == sorted(set(keys))


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("accepted", [True, False])
def test_contraction_request_records_outcome(backend, accepted, tmp_path, monkeypatch):
    culture = make_culture(backend, n=1, rho=0.01)
    culture.initial_fraction_elongated = 1.0
    culture.contraction_overlap_safety_ratio = 0.8
    configure(culture, tmp_path)
    run_steps(culture, 0, 1)
    before = culture.cell_positions[0].copy()
    old_phi = culture.cell_phies[0]
    culture.cells[0].shrink = True
    score = 0.2 if accepted else 0.9
    monkeypatch.setattr(culture, "_calculate_max_normalized_overlap", lambda **kw: score)
    run_steps(culture, 1, 2)
    rows, coverage = read_events(tmp_path)
    assert coverage == [(1, 1), (2, 2)]
    assert len(rows) == 1
    row = rows[0]
    assert row["step"] == 2 and row["sweep_rank"] == 0
    assert row["event_type"] == EVENT_TYPES[
        "contraction_accepted" if accepted else "contraction_rejected"
    ]
    assert row["proposed_max_overlap"] == score
    assert row["n_proposals"] == row["n_valid_proposals"] == -1
    np.testing.assert_array_equal(row["position_before"], before)
    np.testing.assert_array_equal(row["position_after"], before)
    assert row["phi_before"] == old_phi
    assert row["ar_after"] == (1.0 if accepted else culture.aspect_ratio_max)
    if not accepted:
        assert row["phi_after"] == old_phi


def test_restart_discards_suffix_and_preserves_event_history(tmp_path):
    observed = make_culture("numpy")
    control = make_culture("numpy")
    configure(observed, tmp_path / "restart", save_step=3)
    configure(control, tmp_path / "control", save_step=3)
    checkpoint = tmp_path / "checkpoint.pkl"
    observed.simulate(7, 0, str(checkpoint))
    observed.simulate(11, 7, None)
    with checkpoint.open("rb") as stream:
        restored, tic, state = pickle.load(stream)
    restored.rng.bit_generator.state = state
    configure(restored, tmp_path / "restart", save_step=3)
    restored.simulate(15, tic, None)
    control.simulate(15, 0, None)
    assert_cultures_bitwise_equal(control, restored)
    actual, coverage = read_events(tmp_path / "restart")
    expected, _ = read_events(tmp_path / "control")
    np.testing.assert_array_equal(actual, expected)
    assert [step for first, last in coverage for step in range(first, last + 1)] == list(range(1, 16))


def test_public_api_enables_event_output_on_resume(tmp_path):
    from tests.test_backend_checkpoint import make_simulation

    initial = make_simulation("numpy", 4)
    initial.simulate_parallel(sql=False, number_of_processes=1, output_dir=str(tmp_path))
    resumed = make_simulation("numpy", 8)
    resumed.simulate_parallel(
        sql=False, number_of_processes=1, output_dir=str(tmp_path),
        binary_deformation_events=True, save_step_binary_deformation_events=3,
    )
    rows, coverage = read_events(tmp_path)
    assert coverage == [(5, 6), (7, 8)]
    assert np.all(rows["step"] >= 5)
