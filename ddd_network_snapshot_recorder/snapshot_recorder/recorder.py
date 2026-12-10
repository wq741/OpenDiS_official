"""Pair snapshots at the native Python driver hooks and stop on structural errors."""
import json

import numpy as np

from .network_snapshot import Snapshot
from .periodic_image import analyze_pair
from .snapshot_comparator import Comparison, compare, validate_structure


class SnapshotInvariantError(RuntimeError):
    pass


class SnapshotRecorder:
    def __init__(self, writer, *, motion_bound=None, segment_bound=None, tolerance=1e-8):
        self.writer = writer
        self.motion_bound = self._bound(motion_bound)
        self.segment_bound = self._bound(segment_bound)
        if not np.isfinite(tolerance) or not 0 < tolerance < 0.5:
            raise ValueError("tolerance must be positive and below half a period")
        self.tolerance = float(tolerance)
        self.pending = None
        self._accepted_step = None

    @staticmethod
    def _bound(value):
        if value is None:
            return None
        bound = np.broadcast_to(np.asarray(value, dtype=float), (3,))
        if not np.isfinite(bound).all() or np.any(bound < 0):
            raise ValueError("Fractional image bounds must be finite and nonnegative")
        return bound.tolist()

    def begin(self, export, state, integrator):
        if self.pending is not None:
            raise SnapshotInvariantError(f"Step {self.pending.metadata['istep']} is missing its after snapshot")
        self.pending = Snapshot.capture(export, state, "step_begin", integrator)
        self._accepted_step = None

    def finish(self, export, state, integrator):
        if self.pending is None:
            raise SnapshotInvariantError("Received an after snapshot without a matching before snapshot")
        before = self.pending
        after = Snapshot.capture(export, state, "step_post_integrate", integrator)
        if before.metadata["istep"] != after.metadata["istep"]:
            raise SnapshotInvariantError(
                f"Mismatched step IDs: before {before.metadata['istep']}, after {after.metadata['istep']}"
            )
        result = compare(before, after)
        policy = {
            "motion_bound_fractional": self.motion_bound,
            "segment_bound_fractional": self.segment_bound,
            "half_period_tolerance_fractional": self.tolerance,
        }
        periodic = None
        if not result.errors:
            periodic = analyze_pair(before, after, self.motion_bound, self.segment_bound, self.tolerance)
        path = self.writer.write(before, after, result, periodic, policy)
        self.pending = None
        if result.errors:
            raise SnapshotInvariantError(f"Step {state['istep']} saved at {path}\n"
                                         + json.dumps(result.errors, ensure_ascii=False, indent=2))
        self._accepted_step = (after.metadata["istep"], after.metadata["time"], after.metadata["dt"])
        return path

    def post_topology(self, export, state, integrator):
        snapshot = Snapshot.capture(export, state, "post_topology", integrator)
        metadata = snapshot.metadata
        step = (metadata["istep"], metadata["time"], metadata["dt"])
        if step != self._accepted_step or metadata["dt"] is None:
            raise SnapshotInvariantError(
                f"post_topology {step} has no matching accepted integration step {self._accepted_step}"
            )
        result = Comparison()
        validate_structure(snapshot, result, "post_topology")
        path = self.writer.write_post_topology(snapshot, result.errors)
        self._accepted_step = None
        if result.errors:
            raise SnapshotInvariantError(f"Invalid post_topology snapshot saved at {path}\n"
                                         + json.dumps(result.errors, ensure_ascii=False, indent=2))
        return path


def make_recording_driver():
    """Return a subclass of the Python driver. The extension is imported only here."""
    from pyexadis_base import ExaDisNet, SimulateNetwork

    class RecordingSimulateNetwork(SimulateNetwork):
        def __init__(self, *args, snapshot_recorder, **kwargs):
            super().__init__(*args, **kwargs)
            self.snapshot_recorder = snapshot_recorder

        def step_begin(self, N, state):
            super().step_begin(N, state)
            self.snapshot_recorder.begin(
                N.get_disnet(ExaDisNet).export_data(), state, self.timeint.integrator_type
            )

        def step_post_integrate(self, N, state):
            super().step_post_integrate(N, state)
            self.snapshot_recorder.finish(
                N.get_disnet(ExaDisNet).export_data(), state, self.timeint.integrator_type
            )

        def step_topological_operations(self, N, state):
            super().step_topological_operations(N, state)
            self.snapshot_recorder.post_topology(
                N.get_disnet(ExaDisNet).export_data(), state, self.timeint.integrator_type
            )

    return RecordingSimulateNetwork
