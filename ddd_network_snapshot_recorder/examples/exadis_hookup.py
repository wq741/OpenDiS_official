"""Minimal hookup for an existing Python ExaDiS simulation configuration."""
from snapshot_recorder import SnapshotRecorder, SnapshotWriter, make_recording_driver


def build_driver(output_dir, **existing_simulation_kwargs):
    """Pass the same kwargs previously given to SimulateNetwork."""
    recorder = SnapshotRecorder(SnapshotWriter(output_dir))
    return make_recording_driver()(snapshot_recorder=recorder, **existing_simulation_kwargs)
