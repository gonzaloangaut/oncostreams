"""The recorded sweep order is exact, optional and restart-safe."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from tests._helpers import assert_cultures_bitwise_equal, run_steps
from tests.test_individual_deformation_output import make_culture, read_events
from tests.test_binary_output import read_frames
from tests.test_cell_deformation_counts import read_counts
from tumorsphere.core.cell_deformation_output import COUNT_NAMES
from tumorsphere.core.deformation_output import EVENT_TYPES
from tumorsphere.core.output import create_output_demux, reconfigure_output_demux


def configure(culture, directory, *, store_order=True, save_step=100, full=False):
    outputs = ["binary_deformation_sweeps"]
    if full:
        outputs += ["binary_pos_ar", "binary_deformation_events", "binary_deformation_counts"]
    requested = create_output_demux(
        "sweeps", outputs, str(directory),
        save_step_binary_deformation_sweeps=save_step,
        binary_deformation_sweeps_store_order=store_order,
        save_step_binary_pos_ar=1,
    )
    culture.output, _ = reconfigure_output_demux(culture.output, requested)


def read_blocks(directory):
    blocks = []
    for path in sorted(Path(directory).glob("binary_deformation_sweeps/*/sweeps_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            blocks.append({key: data[key] for key in data.files})
    assert blocks
    return blocks


def coverage(blocks):
    return [(int(b["tic_start"]), int(b["tic_end"])) for b in blocks]


def columns(blocks):
    return tuple(np.concatenate([b[name] for b in blocks], axis=0)
                 for name in ("sweep_step", "elongation_enabled", "order"))


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_full_sweeps_reconstruct_attempts_and_event_geometry(backend, tmp_path):
    control, observed = make_culture(backend), make_culture(backend)
    configure(observed, tmp_path, save_step=7, full=True)
    run_steps(control, 0, 25)
    run_steps(observed, 0, 25)
    assert_cultures_bitwise_equal(control, observed)
    blocks = read_blocks(tmp_path)
    assert coverage(blocks) == [(1, 7), (8, 14), (15, 21), (22, 25)]
    steps, enabled, orders = columns(blocks)
    assert len(steps) == observed.deformation_attempt_count > 0
    assert np.all(enabled)
    assert orders.dtype == np.uint16
    np.testing.assert_array_equal(np.sort(orders, axis=1), np.tile(np.arange(len(observed.cells)), (len(steps), 1)))
    frames = read_frames(tmp_path)
    rows, _ = read_events(tmp_path)
    actual_counts, _ = read_counts(tmp_path)
    visits = np.zeros((len(observed.cells), 3), dtype=np.int64)
    # Reconstruct the actual phenotype at each visit, using the pre-sweep
    # snapshot and prior accepted events (no dynamics or RNG replay needed).
    for step, elongation_enabled, order in zip(steps, enabled, orders):
        frame_index = np.flatnonzero(frames["tic"] == step - 1).item()
        pos = frames["positions"][frame_index].copy()
        phi = frames["phi"][frame_index].copy()
        ar = frames["aspect_ratio"][frame_index].copy()
        step_rows = rows[rows["step"] == step]
        for rank, cell_id in enumerate(order):
            is_round = abs(ar[cell_id] - 1.0) <= 1e-8 + 1e-5
            visits[cell_id, 0 if is_round else 1] += 1
            visits[cell_id, 2] += int(is_round and elongation_enabled)
            for event in step_rows[step_rows["sweep_rank"] == rank]:
                assert event["cell_id"] == cell_id
                np.testing.assert_array_equal(event["position_before"], pos[cell_id])
                assert event["phi_before"] == phi[cell_id]
                assert event["ar_before"] == ar[cell_id]
                pos[cell_id] = event["position_after"]
                phi[cell_id] = event["phi_after"]
                ar[cell_id] = event["ar_after"]
        # Integration changes position and orientation but not aspect ratio.
        after = np.flatnonzero(frames["tic"] == step).item()
        np.testing.assert_array_equal(ar, frames["aspect_ratio"][after])
    assert len(rows) > 0
    assert np.all(np.isin(rows["step"], steps))
    for j, name in enumerate(("round_sweep_visits", "elliptical_sweep_visits", "round_elongation_attempts")):
        np.testing.assert_array_equal(visits[:, j], actual_counts[:, COUNT_NAMES.index(name)])


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_flags_only_match_full_during_sleep(backend, tmp_path):
    full, compact = make_culture(backend), make_culture(backend)
    # No valid elongations: guaranteed sleeping after one fruitless sweep.
    for culture in (full, compact):
        culture.initial_fraction_elongated = 0.0
        culture.cell_max_def_attempts = 0
        culture.elongation_sleep_steps = 3
        culture.deformation_warmup_steps = 0
        culture.deformation_probe_steps = 1
    configure(full, tmp_path / "full", full=True)
    configure(compact, tmp_path / "compact", store_order=False, full=True)
    run_steps(full, 0, 15)
    run_steps(compact, 0, 15)
    assert_cultures_bitwise_equal(full, compact)
    a = read_blocks(tmp_path / "full")
    b = read_blocks(tmp_path / "compact")
    steps, enabled, orders = columns(a)
    compact_steps, compact_enabled, empty = columns(b)
    np.testing.assert_array_equal(steps, compact_steps)
    np.testing.assert_array_equal(enabled, compact_enabled)
    assert np.any(enabled) and np.any(~enabled)
    assert empty.shape == (len(steps), 0)
    assert all(not bool(block["order_stored"]) for block in b)
    counts, _ = read_counts(tmp_path / "compact")
    assert np.all(counts[:, COUNT_NAMES.index("round_elongation_attempts")] == enabled.sum())
    assert np.all(counts[:, COUNT_NAMES.index("round_sweep_visits")] == len(steps))


def test_restart_preserves_order_and_discards_suffix(tmp_path):
    observed, control = make_culture("numpy"), make_culture("numpy")
    configure(observed, tmp_path / "resume", save_step=3)
    configure(control, tmp_path / "control", save_step=3)
    checkpoint = tmp_path / "checkpoint.pkl"
    observed.simulate(7, 0, str(checkpoint))
    observed.simulate(11, 7, None)
    with checkpoint.open("rb") as stream:
        restored, tic, state = pickle.load(stream)
    restored.rng.bit_generator.state = state
    configure(restored, tmp_path / "resume", save_step=3)
    restored.simulate(15, tic, None)
    control.simulate(15, 0, None)
    assert_cultures_bitwise_equal(control, restored)
    actual = read_blocks(tmp_path / "resume")
    expected = read_blocks(tmp_path / "control")
    for x, y in zip(columns(actual), columns(expected)):
        np.testing.assert_array_equal(x, y)
    assert [k for a, b in coverage(actual) for k in range(a, b + 1)] == list(range(1, 16))


def test_empty_sweep_blocks(tmp_path):
    culture = make_culture("numpy")
    culture.deformation = False
    configure(culture, tmp_path, save_step=3)
    run_steps(culture, 0, 7)
    blocks = read_blocks(tmp_path)
    assert coverage(blocks) == [(1, 3), (4, 6), (7, 7)]
    assert all(b["sweep_step"].size == 0 and b["order"].shape == (0, len(culture.cells)) for b in blocks)


def test_mode_change_at_segment_boundary(tmp_path):
    culture = make_culture("numpy")
    configure(culture, tmp_path, store_order=False)
    run_steps(culture, 0, 5)
    configure(culture, tmp_path, store_order=True)
    run_steps(culture, 5, 10)
    blocks = read_blocks(tmp_path)
    assert coverage(blocks) == [(1, 5), (6, 10)]
    assert not bool(blocks[0]["order_stored"])
    assert bool(blocks[1]["order_stored"])
    assert blocks[1]["order"].shape[1] == len(culture.cells)


def test_public_api_enables_sweeps_on_resume(tmp_path):
    from tests.test_backend_checkpoint import make_simulation

    initial = make_simulation("numpy", 4)
    initial.simulate_parallel(sql=False, number_of_processes=1, output_dir=str(tmp_path))
    resumed = make_simulation("numpy", 8)
    resumed.simulate_parallel(
        sql=False, number_of_processes=1, output_dir=str(tmp_path),
        binary_deformation_sweeps=True, save_step_binary_deformation_sweeps=3,
        binary_deformation_sweeps_store_order=False,
    )
    blocks = read_blocks(tmp_path)
    assert coverage(blocks) == [(5, 6), (7, 8)]
    steps, _, order = columns(blocks)
    assert len(steps) > 0 and np.all(steps >= 5)
    assert order.shape == (len(steps), 0)
