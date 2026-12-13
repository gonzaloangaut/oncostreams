"""Optional deformation sweep histories for fixed-population cultures."""

import os
import tempfile
from pathlib import Path

import numpy as np

from tumorsphere.core.output import TumorsphereOutput


class BinaryOutput_deformation_sweeps(TumorsphereOutput):
    """Record actual deformation sweeps, without drawing extra random numbers.

    Step k denotes the sweep before integration k, at (k-1)*delta_t.
    Each row records whether elongation calls are enabled (contractions
    remain enabled). If store_order is True, order[row, rank] is the cell
    ID evaluated at that zero-based rank. Otherwise order has zero columns.
    Every file declares inclusive integration-step coverage, including
    steps without sweeps. Flush only at complete integration boundaries.
    """

    def __init__(self, culture_name, output_dir=".", save_step=100,
                 store_order=True):
        if int(save_step) != save_step or save_step < 1:
            raise ValueError("save_step must be a positive integer")
        if not isinstance(store_order, (bool, np.bool_)):
            raise ValueError("store_order must be boolean")
        self.culture_name = culture_name
        self.output_dir = output_dir
        self.save_step = int(save_step)
        self.store_order = bool(store_order)
        self._started = False
        self._steps = []
        self._enabled = []
        self._orders = []

    @property
    def folder(self):
        return (Path(self.output_dir) / "binary_deformation_sweeps"
                / self.culture_name)

    def deformation_sweeps_output(self):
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
            raise ValueError("Deformation sweep history requires fixed N")
        if self._steps or (self._started and self._last_tic != self._written_through):
            raise RuntimeError("Unflushed deformation sweep history")
        self._ids = np.arange(len(culture.cells), dtype=np.int64)
        if (not np.array_equal([c._index for c in culture.cells], self._ids)
                or not np.array_equal(np.sort(culture.active_cell_indexes), self._ids)):
            raise ValueError("Deformation sweep history requires active IDs")
        # The largest ID is N-1. Avoid unnecessarily wide integers.
        if len(self._ids) > 2**32:
            raise ValueError("Too many cells for sweep history")
        self._order_dtype = np.dtype("<u2" if len(self._ids) <= 2**16 else "<u4")
        self._side = float(culture.side)
        self._cell_area = float(culture.cell_area)
        self._delta_t = float(culture.delta_t)
        self.folder.mkdir(parents=True, exist_ok=True)
        paths = sorted(self.folder.glob("sweeps_*.npz"))
        if tic == 0 and paths:
            raise FileExistsError(f"Sweep history already exists: {self.folder}")
        suffix = []
        previous_end = None
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                first, last = int(data["tic_start"]), int(data["tic_end"])
                steps = data["sweep_step"]
                enabled = data["elongation_enabled"]
                order = data["order"]
                has_order = data["order_stored"]
                if (first > last or (previous_end is not None and first <= previous_end)
                        or path.name != f"sweeps_{first:012d}_{last:012d}.npz"
                        or int(data["schema_version"]) != 1
                        or not np.array_equal(data["cell_id"], self._ids)
                        or float(data["side"]) != self._side
                        or float(data["cell_area"]) != self._cell_area
                        or float(data["delta_t"]) != self._delta_t
                        or steps.ndim != 1 or steps.dtype != np.dtype("int64")
                        or np.any(steps < first) or np.any(steps > last)
                        or np.any(np.diff(steps) <= 0)
                        or enabled.shape != steps.shape or enabled.dtype != np.bool_
                        or has_order.shape != () or has_order.dtype != np.bool_
                        or order.dtype != self._order_dtype
                        or order.shape != (len(steps), len(self._ids) if bool(has_order) else 0)):
                    raise ValueError(f"Invalid deformation sweep block: {path}")
                if bool(has_order) and len(steps):
                    if not np.all(np.sort(order, axis=1) == self._ids):
                        raise ValueError(f"Invalid sweep permutation: {path}")
                if first <= tic < last:
                    raise ValueError(f"Checkpoint bisects sweep block: {path}")
                if first > tic:
                    suffix.append(path)
                previous_end = last
        # Validate all blocks before discarding uncheckpointed observations.
        for path in suffix:
            path.unlink()
        self._last_tic = self._written_through = int(tic)
        self._started = True

    def record_sweep(self, step, active_cell_indexes, elongation_enabled):
        if (not self._started or step != self._last_tic + 1
                or (self._steps and step <= self._steps[-1])):
            raise ValueError("Sweep is not in the current integration step")
        if len(active_cell_indexes) != len(self._ids):
            raise ValueError("Population changed during a deformation sweep")
        if self.store_order:
            # Culture has already generated this permutation. Copy it before
            # returning; do not sort, shuffle, or consume the physical RNG.
            self._orders.append(np.array(active_cell_indexes,
                                         dtype=self._order_dtype, copy=True))
        self._steps.append(int(step))
        self._enabled.append(bool(elongation_enabled))

    def record_culture_state(
        self, tic, cells, cell_positions, cell_phies, active_cell_indexes,
        side, cell_area,
    ):
        if not self._started:
            return
        if tic != self._last_tic + 1:
            raise ValueError("Nonconsecutive deformation sweep history step")
        if (len(cells) != len(self._ids) or len(active_cell_indexes) != len(self._ids)
                or side != self._side or cell_area != self._cell_area):
            raise ValueError("Population or geometry changed during recording")
        self._last_tic = int(tic)
        # Bound the buffer even for long cadences, but allow the compact
        # mode to batch many more observations without repeated metadata.
        limit = 128 if self.store_order else 8192
        if tic % self.save_step == 0 or len(self._steps) >= limit:
            self.flush()

    def finish_segment(self, culture, tic):
        if self._last_tic != tic:
            raise ValueError("Sweep history ends at unexpected step")
        self.flush()

    def flush(self):
        if not self._started or self._last_tic == self._written_through:
            return
        first, last = self._written_through + 1, self._last_tic
        steps = np.asarray(self._steps, dtype=np.int64)
        if np.any(steps > last):
            raise RuntimeError("Cannot flush a partially evaluated sweep")
        width = len(self._ids) if self.store_order else 0
        order = (np.stack(self._orders) if self._orders else
                 np.empty((len(steps), width), dtype=self._order_dtype))
        path = self.folder / f"sweeps_{first:012d}_{last:012d}.npz"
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
                    sweep_step=steps,
                    elongation_enabled=np.asarray(self._enabled, dtype=bool),
                    order_stored=np.bool_(self.store_order), order=order,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        self._steps.clear()
        self._enabled.clear()
        self._orders.clear()
        self._written_through = last
