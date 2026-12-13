#!/usr/bin/env python3
"""Measure diagnostic costs from identical fixed-N microstates.

Run from the repository root, with the usual Oncostreams environment.
Without --checkpoint this is a synthetic benchmark, not an equilibrated
production realization. Only load trusted local pickle checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import random
import shutil
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from performance import (
    environment,
    git_metadata,
    initial_and_warm,
    make_culture,
    optional_float,
    sha_state,
)
from tumorsphere.core.output import create_output_demux

GLOBAL = [
    "dat_order_par", "dat_motion_par", "dat_deformation_par",
    "dat_overlap_par", "dat_cluster_par",
]
BINARY = [
    "binary_pos_ar", "binary_deformation_events", "binary_deformation_counts",
    "binary_mechanical_par", "binary_deformation_sweeps",
]
MODES = {
    "baseline": [],
    "global": GLOBAL,
    "positions": [BINARY[0]],
    "events": [BINARY[1]],
    "counts": [BINARY[2]],
    "mechanics": [BINARY[3]],
    "sweeps_compact": [BINARY[4]],
    "sweeps_full": [BINARY[4]],
    "statistical": GLOBAL + BINARY,
    "microscopic": GLOBAL + BINARY,
}


def fingerprint(culture):
    """Check physical state, not diagnostics reset by output writes."""
    digest = hashlib.sha256(sha_state(culture).encode())
    for name in ("nematic_tensors", "cell_instantaneous_velocities"):
        digest.update(np.asarray(getattr(culture, name)).tobytes())
    digest.update(bytes(int(c.shrink) for c in culture.cells))
    digest.update(repr(list(culture.active_cell_indexes)).encode())
    digest.update(repr([(key.hex(), list(ids)) for key, ids in
                        culture.grid.hash_table.items()]).encode())
    for name in ("deformation_attempt_count", "elongation_sleep_remaining",
                 "steps_without_deformation"):
        digest.update(repr(getattr(culture, name)).encode())
    return digest.hexdigest()


def restore(blob):
    culture, tic, rng = pickle.loads(blob)
    culture.rng.bit_generator.state = rng
    return culture, tic


def configure(culture, directory, mode, start):
    full = mode == "microscopic"
    settings = dict(
        save_step_dat_order_par=100,
        save_step_dat_motion_par=100,
        save_step_dat_deformation_par=100,
        save_step_dat_overlap_par=100,
        save_step_dat_cluster_summary=100,
        save_step_dat_cluster_raw=1000,
        save_step_binary_pos_ar=1 if full else 10,
        binary_pos_ar_dtype="float64" if full else "float32",
        save_step_binary_deformation_events=100,
        save_step_binary_deformation_counts=100,
        save_step_binary_mechanical_par=1 if full else 10,
        binary_mechanical_par_dtype="float64" if full else "float32",
        save_step_binary_deformation_sweeps=100 if full or mode == "sweeps_full" else 1000,
        binary_deformation_sweeps_store_order=full or mode == "sweeps_full",
    )
    # Do not reuse output objects or paths from the source checkpoint.
    culture.output = create_output_demux(
        "benchmark", MODES[mode], str(directory), **settings
    )
    # All modes use the same physical state and a clean observational interval.
    culture.reset_deformation_event_counts()
    culture.deformation_interval_start_tic = start + 1
    culture.max_normalized_overlap_interval = 0.0
    culture.normalized_overlap_sum_interval = 0.0
    culture.normalized_overlap_count_interval = 0
    culture.overlap_interval_start_tic = start + 1
    for output in culture.output.result_list:
        if type(output).__name__ == "DatOutput_motion_parameters":
            output.calculate_motion_parameters(culture.cell_positions, culture.side)
    return settings


def sizes(directory):
    totals = {}
    for path in directory.rglob("*"):
        if path.is_file():
            stat = path.stat()
            key = path.relative_to(directory).parts[0]
            group = totals.setdefault(key, {"bytes": 0, "files": 0,
                                            "allocated_bytes": 0})
            group["bytes"] += stat.st_size
            group["allocated_bytes"] += getattr(stat, "st_blocks", 0) * 512
            group["files"] += 1
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--rho", type=float, default=0.94)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=2)
    parser.add_argument("--delta-t", type=float, default=0.01)
    parser.add_argument("--deformation-period", type=float, default=0.01)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--initial-fraction", type=float, default=0.5)
    parser.add_argument("--eta", type=optional_float, default=0.033)
    parser.add_argument("--d-phi", type=optional_float, default=None)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--checkpoint-period", type=float, default=10.0)
    parser.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument("--keep-data", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=tuple(MODES),
                        default=list(MODES))
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).parent / "results" / "outputs")
    args = parser.parse_args()
    if min(args.steps, args.repeats, args.warmup) < 1:
        parser.error("steps, repeats and warmup must be positive")
    modes = list(dict.fromkeys(["baseline", *args.modes]))
    root = args.output_dir.resolve() / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True, exist_ok=False)
    if args.checkpoint is None:
        culture = make_culture(args, "numba")
        # Match the planned instantaneous-deformation protocol.
        culture.contraction_overlap_safety_ratio = 0.8
        initial_and_warm(culture, args.warmup)
        start = args.warmup
        blob = pickle.dumps((culture, start, culture.rng.bit_generator.state),
                            protocol=pickle.HIGHEST_PROTOCOL)
    else:
        blob = args.checkpoint.read_bytes()
        culture, start = restore(blob)
        if culture.backend != "numba" or culture.reproduction:
            parser.error("benchmark requires a fixed-N Numba checkpoint")
        # Warm JIT on a disposable copy; do not advance the timed microstate.
        configure(culture, root / "jit_warmup", "baseline", start)
        culture.simulate(start + 2, start, None)
        culture, start = restore(blob)
    if not culture.movement or not culture.deformation:
        parser.error("benchmark requires movement and deformation")
    n = len(culture.cells)
    physics = dict(
        N=n, rho=n * culture.cell_area / culture.side**2,
        start_tic=start, delta_t=culture.delta_t,
        f_E_initial=sum(not c.is_round for c in culture.cells) / n,
        contraction_overlap_safety_ratio=culture.contraction_overlap_safety_ratio,
        cell_max_def_attempts=culture.cell_max_def_attempts,
        aspect_ratio_max=culture.aspect_ratio_max,
        source_checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
        source_sha256=hashlib.sha256(blob).hexdigest(),
    )
    initial_hash = fingerprint(culture)
    records = []
    expected = None
    for repetition in range(args.repeats):
        ordered = modes.copy()
        random.Random(2041 + repetition).shuffle(ordered)
        for mode in ordered:
            culture, tic = restore(blob)
            assert tic == start and fingerprint(culture) == initial_hash
            directory = root / f"rep_{repetition:02d}" / mode
            directory.mkdir(parents=True, exist_ok=False)
            settings = configure(culture, directory, mode, start)
            checkpoint = None if args.no_checkpoints else str(directory / "checkpoints" / "state.pkl")
            before = time.perf_counter()
            culture.simulate(start + args.steps, start, checkpoint,
                             checkpoint_period=args.checkpoint_period)
            elapsed = time.perf_counter() - before
            final_hash = fingerprint(culture)
            by_output = sizes(directory)
            row = dict(mode=mode, repetition=repetition,
                       ms_per_step=elapsed * 1000 / args.steps,
                       total_bytes=sum(x["bytes"] for x in by_output.values()),
                       files=sum(x["files"] for x in by_output.values()),
                       by_output=by_output, final_state_sha256=final_hash,
                       settings=settings)
            records.append(row)
            # Save results before any failure, leaving raw data for diagnosis.
            (root / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
            if expected is None:
                expected = final_hash
            if final_hash != expected:
                raise RuntimeError(f"Physical state differs in {mode}; data retained at {root}")
            print(f"{mode:18s} rep {repetition + 1}: {row['ms_per_step']:.3f} ms/step, "
                  f"{row['total_bytes']/1e6:.3f} MB, {row['files']} files", flush=True)
            if not args.keep_data:
                shutil.rmtree(directory)
    summary = []
    baseline = statistics.median(r["ms_per_step"] for r in records if r["mode"] == "baseline")
    for mode in modes:
        group = [r for r in records if r["mode"] == mode]
        ms = statistics.median(r["ms_per_step"] for r in group)
        summary.append(dict(mode=mode, median_ms_per_step=ms,
                            overhead_percent=100 * (ms / baseline - 1),
                            median_bytes=statistics.median(r["total_bytes"] for r in group),
                            median_files=statistics.median(r["files"] for r in group)))
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (root / "summary.json").write_text(json.dumps(dict(
        git=git_metadata(), environment=environment(), physical_state=physics,
        steps=args.steps, repeats=args.repeats, checkpoints=not args.no_checkpoints,
        checkpoint_period=args.checkpoint_period, initial_state_sha256=initial_hash,
        final_state_sha256=expected, modes=summary), indent=2) + "\n")
    print(f"All physical fingerprints match. Results: {root}")


if __name__ == "__main__":
    main()
