"""Interval-resolved, per-cell deformation statistics (fixed population)."""

import os
import tempfile
from pathlib import Path

import numpy as np

from tumorsphere.core.output import TumorsphereOutput


COUNT_NAMES = (
    "round_sweep_visits", "elliptical_sweep_visits",
    "round_elongation_attempts", "round_elongation_proposals",
    "round_elongation_valid_proposals", "round_elongation_successes",
    "elliptical_elongation_attempts", "elliptical_elongation_proposals",
    "elliptical_elongation_valid_proposals", "elliptical_elongation_successes",
    "contraction_requests", "contraction_events",
    "contraction_overlap_rejections",
)


class BinaryOutput_deformation_counts(TumorsphereOutput):
    """Accumulate exact per-cell counts, without retaining every failed call.

    Each block covers inclusive integration steps. Sweep visits include
    round cells whose elongation is sleeping, unlike elongation attempts.
    A visit is classified by phenotype before the cell's evaluation.
    Blocks end at the requested cadence, checkpoints and segment boundaries.
    """

    def __init__(self, culture_name, output_dir=".", save_step=100):
        if int(save_step) != save_step or save_step < 1:
            raise ValueError("save_step must be a positive integer")
        self.culture_name = culture_name
        self.output_dir = output_dir
        self.save_step = int(save_step)
        self._started = False

    @property
    def folder(self):
        return (Path(self.output_dir) / "binary_deformation_counts"
                / self.culture_name)

    def individual_deformation_counts_output(self):
        return self

    def begin_culture(self, *args, **kwargs):
        pass

    def record_stemness(self, *args, **kwargs):
        pass

    def record_deactivation(self, *args, **kwargs):
        pass

    def record_cell(self, *args, **kwargs):
        pass

    def record_final_state(self, *args, **kwargs):
        pass

    def start_segment(self, culture, tic):
        if culture.reproduction:
            raise ValueError("Individual deformation counts require fixed N")
        if self._started and np.any(self._counts):
            raise RuntimeError("Unflushed individual deformation counts")
        self._ids = np.arange(len(culture.cells), dtype=np.int64)
        if (not np.array_equal([c._index for c in culture.cells], self._ids)
                or not np.array_equal(np.sort(culture.active_cell_indexes), self._ids)):
            raise ValueError("Individual deformation counts require active IDs")
        self._side = float(culture.side)
        self._cell_area = float(culture.cell_area)
        self._delta_t = float(culture.delta_t)
        self.folder.mkdir(parents=True, exist_ok=True)
        paths = sorted(self.folder.glob("counts_*.npz"))
        if tic == 0 and paths:
            raise FileExistsError(f"Count history already exists: {self.folder}")
        suffix = []
        previous_end = None
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                first, last = int(data["tic_start"]), int(data["tic_end"])
                if (first > last or (previous_end is not None and first <= previous_end)
                        or int(data["schema_version"]) != 1
                        or not np.array_equal(data["cell_id"], self._ids)
                        or tuple(data["count_names"]) != COUNT_NAMES
                        or data["counts"].shape != (len(self._ids), len(COUNT_NAMES))
                        or data["counts"].dtype != np.dtype("uint32")
                        or float(data["delta_t"]) != self._delta_t
                        or float(data["side"]) != self._side
                        or float(data["cell_area"]) != self._cell_area):
                    raise ValueError(f"Invalid deformation count block: {path}")
                if first <= tic < last:
                    raise ValueError(f"Checkpoint bisects count block: {path}")
                if first > tic:
                    suffix.append(path)
                previous_end = last
        for path in suffix:
            path.unlink()
        # Accumulate in uint64; validate before storing the compact uint32 form.
        self._counts = np.zeros((len(self._ids), len(COUNT_NAMES)), dtype=np.uint64)
        self._last_tic = self._written_through = int(tic)
        self._started = True

    def record_visit(self, cell_id, is_round):
        self._counts[cell_id, 0 if is_round else 1] += 1

    def record_proposals(self, cell_id, phenotype, n_proposals, n_valid):
        first = 2 if phenotype == "round" else 6
        row = self._counts[cell_id]
        row[first] += 1
        row[first + 1] += n_proposals
        row[first + 2] += n_valid
        # For gradual elongation, the caller passes the actual acceptance.
        row[first + 3] += int(n_valid > 0)

    def record_contraction(self, cell_id, accepted):
        self._counts[cell_id, 10] += 1
        self._counts[cell_id, 11 if accepted else 12] += 1

    def record_culture_state(
        self, tic, cells, cell_positions, cell_phies, active_cell_indexes,
        side, cell_area,
    ):
        if not self._started:
            return
        if tic != self._last_tic + 1:
            raise ValueError("Nonconsecutive deformation count step")
        if (len(cells) != len(self._ids) or len(active_cell_indexes) != len(self._ids)
                or side != self._side or cell_area != self._cell_area):
            raise ValueError("Population or geometry changed during recording")
        self._last_tic = int(tic)
        if tic % self.save_step == 0:
            self.flush()

    def finish_segment(self, culture, tic):
        if self._last_tic != tic:
            raise ValueError("Deformation counts end at unexpected step")
        self.flush()

    def flush(self):
        if not self._started or self._last_tic == self._written_through:
            return
        first, last = self._written_through + 1, self._last_tic
        if np.any(self._counts > np.iinfo(np.uint32).max):
            raise OverflowError("Individual count exceeds uint32; reduce save_step")
        path = self.folder / f"counts_{first:012d}_{last:012d}.npz"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.folder, suffix=".tmp", delete=False
            ) as stream:
                temporary = stream.name
                np.savez(
                    stream, schema_version=np.int64(1),
                    tic_start=np.int64(first), tic_end=np.int64(last),
                    cell_id=self._ids, side=self._side,
                    cell_area=self._cell_area, delta_t=self._delta_t,
                    count_names=np.asarray(COUNT_NAMES),
                    counts=self._counts.astype(np.uint32),
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        self._counts.fill(0)
        self._written_through = last
