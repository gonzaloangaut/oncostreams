"""Lossless event histories for fixed-population deformation sweeps."""

import os
import tempfile
from pathlib import Path

import numpy as np

from tumorsphere.core.output import TumorsphereOutput


EVENT_TYPES = {
    "round_elongation": 1,
    "elliptical_elongation": 2,
    "contraction_accepted": 3,
    "contraction_rejected": 4,
}
EVENT_DTYPE = np.dtype([
    ("step", "<i8"),
    ("sweep_rank", "<i4"),
    ("event_order", "u1"),
    ("cell_id", "<i4"),
    ("event_type", "u1"),
    ("position_before", "<f8", (3,)),
    ("position_after", "<f8", (3,)),
    ("phi_before", "<f8"),
    ("phi_after", "<f8"),
    ("ar_before", "<f8"),
    ("ar_after", "<f8"),
    ("proposed_max_overlap", "<f8"),
    ("n_proposals", "<i4"),
    ("n_valid_proposals", "<i4"),
])


class BinaryOutput_deformation_events(TumorsphereOutput):
    """Record accepted changes and all evaluated contraction requests.

    Step k denotes the deformation sweep before integration k, i.e. the
    physical time (k - 1)*delta_t. Rank is zero-based in that sweep.
    A rejected contraction can precede a gradual elongation at the same
    rank; event_order disambiguates them. Proposal counts are -1 for
    contractions. Positions are wrapped and captured before/after the event,
    not before/after movement. Rejected contractions leave geometry unchanged.
    Every block declares inclusive integration-step coverage, even if empty.
    """

    def __init__(self, culture_name, output_dir=".", save_step=100):
        if int(save_step) != save_step or save_step < 1:
            raise ValueError("save_step must be a positive integer")
        self.culture_name = culture_name
        self.output_dir = output_dir
        self.save_step = int(save_step)
        self._events = []
        self._started = False
        self._last_key = None

    @property
    def folder(self):
        return (Path(self.output_dir) / "binary_deformation_events"
                / self.culture_name)

    def individual_deformation_output(self):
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
            raise ValueError("Individual deformation history requires fixed N")
        if self._events:
            raise RuntimeError("Unflushed deformation events")
        self._ids = np.arange(len(culture.cells), dtype=np.int64)
        if (not np.array_equal(
                [cell._index for cell in culture.cells], self._ids)
                or not np.array_equal(
                    np.sort(culture.active_cell_indexes), self._ids)):
            raise ValueError("Individual deformation history requires active IDs")
        self._side = float(culture.side)
        self._cell_area = float(culture.cell_area)
        self._delta_t = float(culture.delta_t)
        self.folder.mkdir(parents=True, exist_ok=True)
        paths = sorted(self.folder.glob("events_*.npz"))
        if tic == 0 and paths:
            raise FileExistsError(f"Event history already exists: {self.folder}")
        suffix = []
        previous_end = None
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                first, last = int(data["tic_start"]), int(data["tic_end"])
                rows = data["events"]
                if (first > last or (previous_end is not None
                                     and first <= previous_end)
                        or int(data["schema_version"]) != 1
                        or rows.dtype != EVENT_DTYPE
                        or not np.array_equal(data["cell_id"], self._ids)
                        or float(data["delta_t"]) != self._delta_t
                        or float(data["side"]) != self._side
                        or float(data["cell_area"]) != self._cell_area
                        or np.any(rows["step"] < first)
                        or np.any(rows["step"] > last)):
                    raise ValueError(f"Invalid deformation block: {path}")
                if first <= tic < last:
                    raise ValueError(f"Checkpoint bisects event block: {path}")
                if first > tic:
                    suffix.append(path)
                previous_end = last
        # Do not delete anything until all blocks have been validated.
        for path in suffix:
            path.unlink()
        self._written_through = int(tic)
        self._last_tic = int(tic)
        self._last_key = None
        self._started = True

    def record_event(
        self, step, rank, cell_id, kind, old_position, old_phi, old_ar,
        new_position, new_phi, new_ar, proposed_overlap, n_proposals, n_valid,
    ):
        if not self._started or step != self._last_tic + 1:
            raise ValueError("Event is not in the current integration step")
        order = int(kind == "elliptical_elongation")
        key = (int(step), int(rank), order)
        if (self._last_key is not None and key <= self._last_key):
            raise ValueError("Deformation events must be ordered")
        if not (0 <= cell_id < len(self._ids) and 0 <= rank < len(self._ids)):
            raise ValueError("Invalid cell ID or sweep rank")
        self._events.append((
            int(step), int(rank), order, int(cell_id), EVENT_TYPES[kind],
            tuple(old_position), tuple(new_position), float(old_phi),
            float(new_phi), float(old_ar), float(new_ar),
            float(proposed_overlap), int(n_proposals), int(n_valid),
        ))
        self._last_key = key

    def record_culture_state(
        self, tic, cells, cell_positions, cell_phies, active_cell_indexes,
        side, cell_area,
    ):
        if not self._started:
            return
        if tic != self._last_tic + 1:
            raise ValueError("Nonconsecutive deformation history step")
        if (len(cells) != len(self._ids)
                or len(active_cell_indexes) != len(self._ids)
                or side != self._side or cell_area != self._cell_area):
            raise ValueError("Population or geometry changed during recording")
        self._last_tic = int(tic)
        # Flush only at complete step boundaries (never split a sweep).
        if tic % self.save_step == 0 or len(self._events) >= 8192:
            self.flush()

    def finish_segment(self, culture, tic):
        if self._last_tic != tic:
            raise ValueError("Deformation history ends at unexpected step")
        self.flush()

    def flush(self):
        if not self._started or self._last_tic == self._written_through:
            return
        first, last = self._written_through + 1, self._last_tic
        rows = np.asarray(self._events, dtype=EVENT_DTYPE)
        if np.any(rows["step"] > last):
            raise RuntimeError("Cannot flush a partially evaluated sweep")
        path = self.folder / f"events_{first:012d}_{last:012d}.npz"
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
                    event_type_names=np.asarray(["unused", *EVENT_TYPES]),
                    events=rows,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        self._events.clear()
        self._written_through = last
