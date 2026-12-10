"""A self-contained NPZ, JSON and CSV bundle for each step."""
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from .network_snapshot import Snapshot


def json_value(value):
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def pack_snapshot(name, snapshot, arrays):
    fields = {}
    for group, values in snapshot.raw.items():
        fields[group] = {}
        for field, value in values.items():
            key = f"raw_{len(arrays)}"
            arrays[key] = value
            fields[group][field] = key
    derived = {}
    for field in ("segment_rows", "endpoint_tags", "box_lengths"):
        try:
            value = getattr(snapshot, field)
        except (IndexError, KeyError, TypeError, ValueError):
            # The original malformed arrays still belong in a failed snapshot.
            continue
        key = f"{name}_{field}"
        arrays[key] = value
        derived[field] = key
    return {"state": snapshot.metadata, "raw_arrays": fields, "derived_arrays": derived}


class SnapshotWriter:
    def __init__(self, root):
        self.root = Path(root)

    def write(self, before, after, comparison, periodic=None, image_policy=None):
        step = before.metadata["istep"]
        self.root.mkdir(parents=True, exist_ok=True)
        destination = self.root / f"step_{step:09d}"
        if destination.exists():
            raise FileExistsError(destination)

        arrays = {}
        stages = {}
        for name, snapshot in (("before", before), ("after", after)):
            stages[name] = pack_snapshot(name, snapshot, arrays)
        periodic_keys = {}
        if periodic is not None:
            for field, array in periodic.items():
                key = f"periodic_{field}"
                arrays[key] = array
                periodic_keys[field] = key

        metadata = {
            "schema_version": 1,
            "istep": step,
            "accepted_dt": after.metadata["dt"] if after.metadata["istep"] == step else None,
            "stages": stages,
            "sampling": {
                "kind": "global_step_endpoints",
                "post_integrate_includes_glide_plane_processing": True,
                "rkf_trial_positions": False,
                "rejected_trial_positions": False,
                "all_accepted_group_substeps": False,
            },
            "periodic_arrays": periodic_keys,
            "image_policy": image_policy,
            "comparison": {
                "passed": not comparison.errors,
                "physical_segments_equivalent": comparison.physical_equivalent,
                "errors": comparison.errors,
                "plane_changes": comparison.plane_changes,
            },
        }
        if periodic is not None:
            metadata["periodic_status_counts"] = {
                key: status_counts(periodic[key])
                for key in ("node_status", "segment_status")
            }

        staging = Path(mkdtemp(prefix=".step_", dir=self.root))
        try:
            np.savez_compressed(staging / "network.npz", **arrays)
            with (staging / "metadata.json").open("w", encoding="utf-8") as stream:
                json.dump(json_value(metadata), stream, ensure_ascii=False, indent=2, allow_nan=False)
            with (staging / "checks.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("istep", "severity", "type", "detail_json"))
                writer.writerow((step, "summary", "failed" if comparison.errors else "passed",
                                 json.dumps({"physical_segments_equivalent": comparison.physical_equivalent})))
                for severity, issues in (("error", comparison.errors), ("info", comparison.plane_changes)):
                    for issue in issues:
                        writer.writerow((step, severity, issue["type"], json.dumps(json_value(issue), ensure_ascii=False)))
                for key, counts in metadata.get("periodic_status_counts", {}).items():
                    writer.writerow((step, "info", key, json.dumps(counts)))
            if destination.exists():
                raise FileExistsError(destination)
            staging.rename(destination)
        except Exception:
            for name in ("network.npz", "metadata.json", "checks.csv"):
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()
            raise
        return destination

    def write_post_topology(self, snapshot, errors):
        directory = self.root / "post_topology"
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"step_{snapshot.metadata['istep']:09d}.npz"
        arrays = {}
        metadata = pack_snapshot("post_topology", snapshot, arrays)
        metadata.update(schema_version=1, validation_errors=errors)
        arrays["metadata_json"] = np.array(json.dumps(json_value(metadata), ensure_ascii=False, allow_nan=False))
        stream = destination.open("xb")
        try:
            with stream:
                np.savez_compressed(stream, **arrays)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        return destination


def status_counts(values):
    labels, counts = np.unique(values, return_counts=True)
    return dict(zip(labels.tolist(), counts.tolist()))


def unpack_snapshot(stage, archive):
    raw = {}
    for group, fields in stage["raw_arrays"].items():
        raw[group] = {field: archive[key] for field, key in fields.items()}
        for array in raw[group].values():
            array.setflags(write=False)
    derived = {field: archive[key] for field, key in stage["derived_arrays"].items()}
    return Snapshot(stage["state"], raw), derived


def read_post_topology(path):
    """Return the topology snapshot, embedded manifest, and derived arrays."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata_json"].item())
        snapshot, derived = unpack_snapshot(metadata, archive)
    return snapshot, metadata, derived


def read_step(directory):
    directory = Path(directory)
    with (directory / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    with np.load(directory / "network.npz", allow_pickle=False) as archive:
        snapshots = {}
        derived = {}
        for name, stage in metadata["stages"].items():
            snapshots[name], derived[name] = unpack_snapshot(stage, archive)
        periodic = {field: archive[key] for field, key in metadata["periodic_arrays"].items()}
    return snapshots, metadata, derived, periodic
