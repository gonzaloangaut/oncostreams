"""Regression tests for proposal diagnostics and legacy intervals."""

import csv
import pickle

import numpy as np
import pytest

from tests._helpers import fixed_n_grosmann_culture, run_steps
from tumorsphere.core.output import DatOutput_deformation_parameters, OutputDemux


def make_culture(backend, attempts=5, n=64):
    return fixed_n_grosmann_culture(
        backend=backend,
        seed=37,
        n=n,
        rho=0.75 if n > 1 else 0.01,
        dimension=2,
        eta=None,
        d_phi=None,
        attempts=attempts,
        deformation_period=0.005,
        output_dir=None,
    )


def check_counts(counts, attempts):
    histogram = counts["round_elongation_valid_count_histogram"]
    calls = counts["round_elongation_attempts"]
    assert counts["proposal_counts_complete"]
    assert len(histogram) == attempts + 1
    assert sum(histogram) == calls
    assert sum(histogram[1:]) == counts["round_elongation_successes"]
    assert counts["round_elongation_proposals"] == attempts * calls
    assert counts["round_elongation_valid_proposals"] == sum(
        k * value for k, value in enumerate(histogram)
    )
    assert counts["elliptical_elongation_proposals"] == counts[
        "elliptical_elongation_attempts"
    ]
    assert counts["elliptical_elongation_valid_proposals"] == counts[
        "elliptical_elongation_successes"
    ]


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_proposals_accumulate_and_reset(backend, tmp_path):
    culture = make_culture(backend)
    run_steps(culture, 0, 12)
    counts = culture.deformation_event_counts
    assert counts["round_elongation_attempts"] > 0
    check_counts(counts, 5)
    output = DatOutput_deformation_parameters("sample", str(tmp_path), 100)
    culture.output = OutputDemux("sample", [output])
    # A final partial interval is written even when not on the save grid.
    run_steps(culture, 12, 17)
    path, = (tmp_path / "dat_deformation_parameters").glob("*.dat")
    with path.open() as stream:
        row = next(csv.DictReader(stream))
    hist = [int(row[f"round_elongation_calls_valid_{k}"]) for k in range(6)]
    assert sum(hist) == int(row["round_elongation_attempts"])
    assert sum(hist[1:]) == int(row["round_elongation_successes"])
    assert int(row["round_elongation_proposals"]) == 5 * sum(hist)
    assert int(row["round_elongation_valid_proposals"]) == sum(
        k * value for k, value in enumerate(hist)
    )
    assert int(row["contraction_requests"]) == (
        int(row["contraction_events"]) + int(row["contraction_overlap_rejections"])
    )
    assert int(row["tic_start"]) == 1
    assert int(row["tic_end"]) == 17
    assert int(row["proposal_counts_complete"]) == 1
    check_counts(culture.deformation_event_counts, 5)
    assert sum(culture.deformation_event_counts[
        "round_elongation_valid_count_histogram"
    ]) == 0


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("attempts", [0, 1, 5])
def test_isolated_round_cell(backend, attempts):
    culture = make_culture(backend, attempts=attempts, n=1)
    run_steps(culture, 0, 2)
    counts = culture.deformation_event_counts
    check_counts(counts, attempts)
    assert counts["round_elongation_attempts"] == 1
    assert counts["round_elongation_valid_proposals"] == attempts
    assert counts["round_elongation_valid_count_histogram"][attempts] == 1
    assert counts["round_elongation_successes"] == int(attempts > 0)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_gradual_elongation_counts_single_fixed_angle_proposal(backend):
    culture = make_culture(backend, n=1)
    culture.trabajo_final = False
    culture.delta_aspect_ratio = 0.1
    run_steps(culture, 0, 4)
    counts = culture.deformation_event_counts
    check_counts(counts, 5)
    assert counts["round_elongation_attempts"] == 1
    assert counts["elliptical_elongation_attempts"] == 2
    assert counts["elliptical_elongation_valid_proposals"] == 2


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_legacy_checkpoint_partial_interval(backend, tmp_path):
    culture = make_culture(backend)
    run_steps(culture, 0, 6)
    counts = culture.deformation_event_counts
    assert counts["round_elongation_attempts"] > 0
    # Emulate a checkpoint written before proposal diagnostics existed.
    for key in tuple(counts):
        if "proposal" in key or key.endswith("_histogram"):
            del counts[key]
    path = tmp_path / "legacy.pkl"
    culture.save_checkpoint(str(path), 6)
    with path.open("rb") as stream:
        resumed, tic, state = pickle.load(stream)
    resumed.rng.bit_generator.state = state
    output = DatOutput_deformation_parameters("legacy", str(tmp_path), 2)
    resumed.output = OutputDemux("legacy", [output])
    run_steps(resumed, tic, 10)
    paths = sorted((tmp_path / "dat_deformation_parameters").glob("*.dat"))
    assert len(paths) == 2
    with paths[0].open() as stream:
        first = next(csv.DictReader(stream))
    with paths[1].open() as stream:
        second = next(csv.DictReader(stream))
    assert int(first["tic_start"]) == 1
    assert int(first["proposal_counts_complete"]) == 0
    assert np.isnan(float(first["round_elongation_valid_proposals"]))
    assert int(second["tic_start"]) == 9
    assert int(second["proposal_counts_complete"]) == 1
    assert int(second["round_elongation_proposals"]) == 5 * int(
        second["round_elongation_attempts"]
    )
