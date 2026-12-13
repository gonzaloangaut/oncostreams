"""Chunked, observational binary outputs for fixed-population cultures."""

import os
import tempfile
from pathlib import Path

import numpy as np

from tumorsphere.core.output import TumorsphereOutput


class BinaryOutput_position_aspectratio(TumorsphereOutput):
    """Save full-precision or single-precision states in bounded NPZ blocks.

    Rows are indexed by permanent cell index. The first and final frames
    are included even when they are not on the regular recording grid.
    No open file or pending frame is serialized in a normal checkpoint.
    """

    def __init__(
        self, culture_name, output_dir=".", save_step=10, dtype="float64",
        chunk_frames=128,
    ):
        if int(save_step) != save_step or save_step < 1:
            raise ValueError("save_step must be a positive integer")
        if int(chunk_frames) != chunk_frames or chunk_frames < 1:
            raise ValueError("chunk_frames must be a positive integer")
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("dtype must be float32 or float64")
        self.culture_name = culture_name
        self.output_dir = output_dir
        self.save_step = int(save_step)
        self.dtype = dtype.name
        self.chunk_frames = int(chunk_frames)
        self._frames = []
        self._last_tic = None
        self._started = False

    @property
    def folder(self):
        return Path(self.output_dir) / "binary_pos_ar" / self.culture_name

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

    def _validate_population(self, cells, active_cell_indexes):
        ids = np.arange(len(cells), dtype=np.int64)
        if not np.array_equal(self._ids, ids):
            raise ValueError("Binary trajectory requires fixed population")
        if not np.array_equal(
            np.fromiter((cell._index for cell in cells), dtype=np.int64), ids
        ) or not np.array_equal(np.sort(active_cell_indexes), ids):
            raise ValueError("Binary trajectory requires permanent active IDs")

    def _existing_blocks(self, tic):
        """Validate saved blocks and discard only the uncheckpointed suffix."""
        blocks = []
        last = None
        for path in sorted(self.folder.glob("frames_*.npz")):
            with np.load(path, allow_pickle=False) as data:
                steps = data["tic"]
                if (
                    steps.ndim != 1 or not len(steps)
                    or np.any(np.diff(steps) <= 0)
                    or (last is not None and steps[0] <= last)
                    or not np.array_equal(data["cell_id"], self._ids)
                    or float(data["side"]) != self._side
                    or float(data["cell_area"]) != self._cell_area
                    or float(data["delta_t"]) != self._delta_t
                    or int(data["schema_version"]) != 1
                ):
                    raise ValueError(f"Invalid trajectory block: {path}")
                if steps[0] <= tic < steps[-1]:
                    raise ValueError(f"Checkpoint bisects trajectory block: {path}")
                last = int(steps[-1])
                blocks.append((path, int(steps[0]), last))
        # All checks precede any deletion. New runs must use a clean directory.
        if tic == 0 and blocks:
            raise FileExistsError(f"Trajectory already exists: {self.folder}")
        self._last_tic = None
        for path, first, last in blocks:
            if first > tic:
                path.unlink()
            else:
                self._last_tic = last

    def start_segment(self, culture, tic):
        if culture.reproduction:
            raise ValueError("Binary trajectory does not support reproduction")
        if self._frames:
            raise RuntimeError("Unflushed binary trajectory frames")
        self._ids = np.arange(len(culture.cells), dtype=np.int64)
        self._side = float(culture.side)
        self._cell_area = float(culture.cell_area)
        self._delta_t = float(culture.delta_t)
        self._validate_population(culture.cells, culture.active_cell_indexes)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._existing_blocks(tic)
        self._started = True
        self._record_boundary(culture, tic)

    def finish_segment(self, culture, tic):
        self._record_boundary(culture, tic)
        self.flush()

    def _record_boundary(self, culture, tic):
        self._append(
            tic, culture.cells, culture.cell_positions, culture.cell_phies,
            culture.active_cell_indexes, culture.side, culture.cell_area,
        )

    def record_culture_state(
        self, tic, cells, cell_positions, cell_phies, active_cell_indexes,
        side, cell_area,
    ):
        # Culture records its ordinary t=0 state before start_segment().
        if not self._started or tic % self.save_step:
            return
        self._append(
            tic, cells, cell_positions, cell_phies, active_cell_indexes,
            side, cell_area,
        )

    def _append(
        self, tic, cells, cell_positions, cell_phies, active_cell_indexes,
        side, cell_area,
    ):
        if self._last_tic is not None and tic <= self._last_tic:
            if tic == self._last_tic:
                return
            raise ValueError("Trajectory frames must be strictly increasing")
        self._validate_population(cells, active_cell_indexes)
        if side != self._side or cell_area != self._cell_area:
            raise ValueError("Binary trajectory requires constant box and area")
        # Copy: subsequent integration and deformations mutate live arrays.
        self._frames.append((
            int(tic),
            np.array(cell_positions, dtype=self.dtype, copy=True),
            np.array(cell_phies, dtype=self.dtype, copy=True),
            np.fromiter((c.aspect_ratio for c in cells), dtype=self.dtype),
        ))
        self._last_tic = int(tic)
        if len(self._frames) >= self.chunk_frames:
            self.flush()

    def flush(self):
        if not self._frames:
            return
        tics, positions, phies, ar = zip(*self._frames)
        path = self.folder / f"frames_{tics[0]:012d}_{tics[-1]:012d}.npz"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.folder, suffix=".tmp", delete=False
            ) as stream:
                temporary = stream.name
                np.savez(
                    stream,
                    schema_version=np.int64(1),
                    tic=np.asarray(tics, dtype=np.int64),
                    cell_id=self._ids,
                    side=self._side,
                    cell_area=self._cell_area,
                    delta_t=self._delta_t,
                    positions=np.stack(positions),
                    phi=np.stack(phies),
                    aspect_ratio=np.stack(ar),
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        self._frames.clear()
