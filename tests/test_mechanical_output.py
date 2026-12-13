"""Longitudinal diagnostics preserve dynamics and the force/request timing."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from tests._helpers import assert_cultures_bitwise_equal, run_steps
from tests.test_individual_deformation_output import make_culture, read_events, select
from tumorsphere.core.output import create_output_demux, reconfigure_output_demux


def configure(culture, directory, *, save_step=1, dtype="float64"):
    requested = create_output_demux(
        "mechanics", ["binary_mechanical_par", "binary_deformation_events"],
        str(directory), save_step_binary_mechanical_par=save_step,
        binary_mechanical_par_dtype=dtype,
    )
    culture.output, _ = reconfigure_output_demux(culture.output, requested)


def read_mechanics(directory):
    blocks, coverage = [], []
    for path in sorted(Path(directory).glob("binary_mechanical_par/*/mechanics_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            blocks.append({k: data[k] for k in (
                "force_step", "intrinsic_speed", "mechanical_velocity_parallel",
                "shrinking_flag", "is_round", "requests",
            )})
            coverage.append((int(data["tic_start"]), int(data["tic_end"])))
    assert blocks
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}, coverage


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_mechanical_output_is_observational_and_matches_events(backend, tmp_path):
    control, observed = make_culture(backend, rho=0.84), make_culture(backend, rho=0.84)
    configure(observed, tmp_path)
    run_steps(control, 0, 20)
    run_steps(observed, 0, 20)
    assert_cultures_bitwise_equal(control, observed)
    data, coverage = read_mechanics(tmp_path)
    assert coverage == [(1, 20)]
    np.testing.assert_array_equal(data["force_step"], np.arange(1, 21))
    u, speed = data["mechanical_velocity_parallel"], data["intrinsic_speed"]
    assert np.all(np.isfinite(u)) and np.all(np.isfinite(speed))
    np.testing.assert_array_equal(data["shrinking_flag"],
                                  ~data["is_round"] & (speed + u <= 0))
    rows, _ = read_events(tmp_path)
    expected = np.concatenate([select(rows, "contraction_accepted"),
                               select(rows, "contraction_rejected")])
    requests = data["requests"]
    assert len(requests) == len(expected)
    assert sorted(zip(requests["step"], requests["cell_id"])) == sorted(
        zip(expected["step"], expected["cell_id"]))
    assert np.count_nonzero(requests["accepted"]) == len(select(rows, "contraction_accepted"))
    for row in requests:
        assert row["force_step"] == row["step"] - 1
        k, j = row["force_step"] - 1, row["cell_id"]
        assert data["shrinking_flag"][k, j]
        assert row["mechanical_velocity_parallel"] == u[k, j]
        assert row["intrinsic_speed"] == speed[k, j]


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_legacy_request_has_unknown_force(backend, tmp_path, monkeypatch):
    culture = make_culture(backend, n=1, rho=0.01)
    culture.initial_fraction_elongated = 1.0
    run_steps(culture, 0, 1)
    culture.cells[0].shrink = True
    monkeypatch.setattr(culture, "_calculate_max_normalized_overlap", lambda **kw: 0.2)
    configure(culture, tmp_path)
    run_steps(culture, 1, 2)
    data, _ = read_mechanics(tmp_path)
    requests = data["requests"]
    assert len(requests) == 1
    assert requests[0]["step"] == 2 and requests[0]["force_step"] == -1
    assert np.isnan(requests[0]["mechanical_velocity_parallel"])
    assert np.isnan(requests[0]["intrinsic_speed"])


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_restart_preserves_force_source_and_sampling(backend, tmp_path):
    control, observed = make_culture(backend, rho=0.84), make_culture(backend, rho=0.84)
    configure(control, tmp_path / "control", save_step=3, dtype="float32")
    configure(observed, tmp_path / "restart", save_step=3, dtype="float32")
    checkpoint = tmp_path / "checkpoint.pkl"
    observed.simulate(7, 0, str(checkpoint))
    observed.simulate(11, 7, None)
    with checkpoint.open("rb") as stream:
        restored, tic, state = pickle.load(stream)
    restored.rng.bit_generator.state = state
    configure(restored, tmp_path / "restart", save_step=3, dtype="float32")
    run_steps(restored, tic, 15)
    run_steps(control, 0, 15)
    assert_cultures_bitwise_equal(control, restored)
    actual, coverage = read_mechanics(tmp_path / "restart")
    expected, _ = read_mechanics(tmp_path / "control")
    assert [k for a, b in coverage for k in range(a, b+1)] == list(range(1,16))
    np.testing.assert_array_equal(actual["force_step"], np.arange(1,16,3))
    assert actual["intrinsic_speed"].dtype == np.float32
    for key in expected:
        if key == "requests":
            for field in expected[key].dtype.names:
                np.testing.assert_array_equal(actual[key][field], expected[key][field])
        else:
            np.testing.assert_array_equal(actual[key], expected[key])


def test_public_api_mechanics_on_resume(tmp_path):
    from tests.test_backend_checkpoint import make_simulation

    initial = make_simulation("numpy", 4)
    initial.simulate_parallel(sql=False, number_of_processes=1, output_dir=str(tmp_path))
    resumed = make_simulation("numpy", 8)
    resumed.simulate_parallel(
        sql=False, number_of_processes=1, output_dir=str(tmp_path),
        binary_mechanical_par=True, save_step_binary_mechanical_par=1,
    )
    data, coverage = read_mechanics(tmp_path)
    assert [k for a, b in coverage for k in range(a, b+1)] == list(range(5,9))
    np.testing.assert_array_equal(data["force_step"], np.arange(5,9))


def test_unsampled_force_is_preserved_at_checkpoint(tmp_path):
    from tumorsphere.core.mechanical_output import BinaryOutput_mechanical_parameters

    culture = make_culture("numpy", n=1, rho=0.01)
    culture.initial_fraction_elongated = 1.0
    run_steps(culture, 0, 0)
    output = BinaryOutput_mechanical_parameters("synthetic", str(tmp_path), save_step=10)
    output.start_segment(culture, 0)

    def finish(step):
        output.record_culture_state(step, culture.cells, culture.cell_positions,
                                    culture.cell_phies, culture.active_cell_indexes,
                                    culture.side, culture.cell_area)

    output.begin_force_step(1)
    output.record_projection(0, 1.0, -0.2, False)
    finish(1)
    output.begin_force_step(2)
    output.record_batch(np.array([1.0]), np.array([-1.25]), np.array([True]))
    finish(2)
    output.flush()
    output = pickle.loads(pickle.dumps(output))
    output.start_segment(culture, 2)
    output.record_request(0, False, 0.9)
    output.begin_force_step(3)
    output.record_projection(0, 1.0, -0.3, False)
    finish(3)
    output.finish_segment(culture, 3)
    data, coverage = read_mechanics(tmp_path)
    assert coverage == [(1, 2), (3, 3)]
    np.testing.assert_array_equal(data["force_step"], [1])
    assert len(data["requests"]) == 1
    row = data["requests"][0]
    assert row["step"] == 3 and row["force_step"] == 2
    assert row["mechanical_velocity_parallel"] == -1.25
    assert row["intrinsic_speed"] == 1.0
    assert not row["accepted"]
