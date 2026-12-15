"""Longitudinal mechanical velocity and evaluated contraction requests."""

import os
import tempfile
from pathlib import Path

import numpy as np

from tumorsphere.core.output import TumorsphereOutput


REQUEST_DTYPE = np.dtype([
    ("step", "<i8"), ("cell_id", "<i4"), ("accepted", "?"),
    ("force_step", "<i8"), ("intrinsic_speed", "<f8"),
    ("mechanical_velocity_parallel", "<f8"),
    ("proposed_max_overlap", "<f8"),
])


# Version 2 retains intrinsic_speed as the unscaled reference norm and
# identifies the intervention that generated each pending request.
INTERVENTION_REQUEST_DTYPE = np.dtype(REQUEST_DTYPE.descr + [
    ("source_alpha", "<f8"), ("source_beta", "<f8"),
])


class BinaryOutput_mechanical_parameters(TumorsphereOutput):
    """Sample the exact quantities used by the Grosmann shrinking condition.

    Force step k refers to the geometry after the deformation sweep and
    before movement k, at physical time (k-1)*delta_t. Sample this phase
    whenever (k-1) is divisible by save_step, to align with a trajectory
    frame at k-1 plus the accepted events in sweep k. Requests in sweep k
    use the force evaluation at k-1, not forces recomputed after deformation.
    Unknown source values (e.g. enabling on an old checkpoint) are NaN/-1.
    """

    def __init__(self, culture_name, output_dir=".", save_step=10,
                 dtype="float32"):
        if int(save_step) != save_step or save_step < 1:
            raise ValueError("save_step must be a positive integer")
        if np.dtype(dtype) not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("dtype must be float32 or float64")
        self.culture_name = culture_name
        self.output_dir = output_dir
        self.save_step = int(save_step)
        self.dtype = np.dtype(dtype).name
        self._samples = []
        self._requests = []
        self._started = False
        self._force_step = -1

    @property
    def folder(self):
        return (Path(self.output_dir) / "binary_mechanical_par"
                / self.culture_name)

    def mechanical_parameters_output(self):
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
        from tumorsphere.core.forces import Anisotropic_Grosmann

        if (culture.reproduction or not culture.movement
                or not isinstance(culture.force, Anisotropic_Grosmann)
                or culture.force.shrinking is not True):
            raise ValueError("Mechanical output requires moving fixed-N "
                             "Grosmann cultures with shrinking enabled")
        if self._samples or self._requests:
            raise RuntimeError("Unflushed mechanical output")
        self._activity = getattr(culture, "_activity_intervention", None)
        self._schema_version = 1 if self._activity is None else 2
        self._ids = np.arange(len(culture.cells), dtype=np.int64)
        if (not np.array_equal([c._index for c in culture.cells], self._ids)
                or not np.array_equal(np.sort(culture.active_cell_indexes),
                                      self._ids)):
            raise ValueError("Mechanical output requires fixed active IDs")
        self._side = float(culture.side)
        self._cell_area = float(culture.cell_area)
        self._delta_t = float(culture.delta_t)
        self.folder.mkdir(parents=True, exist_ok=True)
        paths = sorted(self.folder.glob("mechanics_*.npz"))
        if tic == 0 and paths:
            raise FileExistsError(f"Mechanical history already exists: {self.folder}")
        suffix = []
        previous_end = None
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                first, last = int(data["tic_start"]), int(data["tic_end"])
                if (first > last or (previous_end is not None and first <= previous_end)
                        or int(data["schema_version"]) != self._schema_version
                        or not np.array_equal(data["cell_id"], self._ids)
                        or float(data["side"]) != self._side
                        or float(data["cell_area"]) != self._cell_area
                        or float(data["delta_t"]) != self._delta_t):
                    raise ValueError(f"Invalid mechanical block: {path}")
                if self._schema_version == 2 and (
                    float(data["alpha"]) != self._activity[0]
                    or float(data["beta"]) != self._activity[1]
                ):
                    raise ValueError(f"Changed activity intervention: {path}")
                if first <= tic < last:
                    raise ValueError(f"Checkpoint bisects mechanical block: {path}")
                if first > tic:
                    suffix.append(path)
                previous_end = last
        for path in suffix:
            path.unlink()
        # Keep the last force evaluation from the serialized output, when
        # available. It may be needed before the first new integration.
        if (self._force_step != tic or not hasattr(self, "_speed")
                or self._speed.shape != self._ids.shape or tic == 0):
            self._force_step = -1
        self._written_through = self._last_tic = int(tic)
        self._started = True

    def begin_force_step(self, step):
        if step != self._last_tic + 1:
            raise ValueError("Unexpected mechanical integration step")
        n = len(self._ids)
        self._speed = np.full(n, np.nan, dtype=np.float64)
        self._parallel = np.full(n, np.nan, dtype=np.float64)
        self._flags = np.zeros(n, dtype=bool)
        self._observed = np.zeros(n, dtype=bool)
        self._force_step = int(step)

    def record_projection(self, index, speed, parallel, flag):
        self._speed[index] = speed
        self._parallel[index] = parallel
        self._flags[index] = flag
        self._observed[index] = True

    def record_batch(self, speed, parallel, flags, activity=None):
        self._source_activity = (1.0, 1.0) if activity is None else activity
        self._speed[:] = speed
        self._parallel[:] = parallel
        self._flags[:] = flags
        self._observed[:] = True

    def record_request(self, index, accepted, overlap):
        # The preceding integration, not the current force sweep, generated
        # the pending shrink flag. Never infer an absent mechanical history.
        known = (self._force_step == self._last_tic
                 and self._force_step >= 1 and self._observed[index]
                 and self._flags[index])
        row = (
            self._last_tic + 1, int(index), bool(accepted),
            self._force_step if known else -1,
            float(self._speed[index]) if known else np.nan,
            float(self._parallel[index]) if known else np.nan,
            float(overlap),
        )
        if getattr(self, "_activity", None) is not None:
            # A known evaluation from the old checkpoint used alpha=beta=1.
            # Unknown evaluations must remain unknown, including their scales.
            source = (getattr(self, "_source_activity", (1.0, 1.0))
                      if known else (np.nan, np.nan))
            row += tuple(source)
        self._requests.append(row)

    def record_culture_state(self, tic, cells, cell_positions, cell_phies,
                             active_cell_indexes, side, cell_area):
        if not self._started:
            return
        if (tic != self._last_tic + 1 or self._force_step != tic
                or not np.all(self._observed)
                or len(cells) != len(self._ids)
                or len(active_cell_indexes) != len(self._ids)
                or side != self._side or cell_area != self._cell_area):
            raise ValueError("Incomplete mechanical step or changed population")
        if (tic - 1) % self.save_step == 0:
            self._samples.append((
                int(tic), self._speed.astype(self.dtype),
                self._parallel.astype(self.dtype), self._flags.copy(),
                np.fromiter((c.is_round for c in cells), dtype=bool,
                            count=len(cells)),
            ))
        self._last_tic = int(tic)
        if len(self._samples) >= 128 or len(self._requests) >= 8192:
            self.flush()

    def finish_segment(self, culture, tic):
        if self._last_tic != tic:
            raise ValueError("Mechanical history ends at unexpected step")
        self.flush()

    def flush(self):
        if not self._started or self._last_tic == self._written_through:
            return
        first, last = self._written_through + 1, self._last_tic
        if self._samples:
            steps, speed, parallel, flags, is_round = zip(*self._samples)
            arrays = dict(force_step=np.asarray(steps, dtype=np.int64),
                          intrinsic_speed=np.stack(speed),
                          mechanical_velocity_parallel=np.stack(parallel),
                          shrinking_flag=np.stack(flags),
                          is_round=np.stack(is_round))
        else:
            shape = (0, len(self._ids))
            arrays = dict(force_step=np.empty(0, dtype=np.int64),
                          intrinsic_speed=np.empty(shape, dtype=self.dtype),
                          mechanical_velocity_parallel=np.empty(shape, dtype=self.dtype),
                          shrinking_flag=np.empty(shape, dtype=bool),
                          is_round=np.empty(shape, dtype=bool))
        schema = self._schema_version
        if schema == 2:
            alpha, beta = self._activity
            # These two arrays are derived from the stored reference speeds
            # at the configured output precision (not a second force sample).
            arrays.update(alpha=np.float64(alpha), beta=np.float64(beta),
                          reference_speed=arrays["intrinsic_speed"],
                          active_speed=alpha * arrays["intrinsic_speed"],
                          threshold_speed=beta * arrays["intrinsic_speed"])
        rows = np.asarray(self._requests, dtype=(INTERVENTION_REQUEST_DTYPE
                          if schema == 2 else REQUEST_DTYPE))
        if np.any(rows["step"] > last):
            raise RuntimeError("Cannot flush a partially evaluated sweep")
        path = self.folder / f"mechanics_{first:012d}_{last:012d}.npz"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=self.folder,
                                             suffix=".tmp", delete=False) as stream:
                temporary = stream.name
                np.savez(stream, schema_version=np.int64(schema),
                         tic_start=np.int64(first), tic_end=np.int64(last),
                         cell_id=self._ids, side=self._side,
                         cell_area=self._cell_area, delta_t=self._delta_t,
                         requests=rows, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        self._samples.clear()
        self._requests.clear()
        self._written_through = last
