"""Verify capture timing, compatibility, and standalone post-topology files."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from snapshot_recorder import (
    SnapshotInvariantError, SnapshotRecorder, SnapshotWriter, make_recording_driver,
    read_post_topology, read_step,
)
from test_snapshot import network, state


class PostTopologyTests(TestCase):
    def run_mock_driver(self, root, steps, modules_enabled):
        calls = []
        original_bundles = {}
        shared = network()

        class Writer(SnapshotWriter):
            def write(self, *args, **kwargs):
                path = super().write(*args, **kwargs)
                original_bundles[path] = {file.name: file.read_bytes() for file in path.iterdir()}
                return path

            def write_post_topology(self, *args, **kwargs):
                calls.append("post_topology")
                return super().write_post_topology(*args, **kwargs)

        class MockDriver:
            def __init__(self):
                self.timeint = SimpleNamespace(integrator_type="Subcycling", dt=99.0)

            def step_begin(self, N, current):
                calls.append("begin")

            def step_post_integrate(self, N, current):
                calls.append("post_integrate")

            def step_topological_operations(self, N, current):
                calls.append("base_topology")
                if modules_enabled:
                    calls.extend(("CrossSlip", "Collision", "Topology", "Remesh"))
                    for name, value in shared["nodes"].items():
                        shared["nodes"][name] = np.concatenate((value, value[-1:]))
                    shared["nodes"]["tags"][-1] = (3, current["istep"])
                    shared["nodes"]["positions"][-1] += 1
                    shared["segs"]["nodeids"][0] = [len(shared["nodes"]["tags"]) - 1, 0]
                    shared["segs"]["burgers"][0] = [-1, 0, 0]

            def step(self, N, current):
                self.step_begin(N, current)
                calls.append("integrate")
                shared["nodes"]["positions"] += 0.25
                current["dt"] = 0.0625
                current["time"] += current["dt"]
                self.step_post_integrate(N, current)
                self.step_topological_operations(N, current)
                calls.append("response")
                current["strain"] += 0.5

        module = SimpleNamespace(ExaDisNet=object, SimulateNetwork=MockDriver)
        manager = SimpleNamespace(get_disnet=lambda _: SimpleNamespace(export_data=lambda: shared))
        with patch.dict("sys.modules", {"pyexadis_base": module}):
            driver = make_recording_driver()(snapshot_recorder=SnapshotRecorder(Writer(root)))
            for step in range(1, steps + 1):
                driver.step(manager, state(step))
        for directory, original in original_bundles.items():
            self.assertEqual(original, {file.name: file.read_bytes() for file in directory.iterdir()})
        shared["nodes"]["positions"][:] = -1
        return calls

    def test_two_steps_with_topology_and_last_step_files(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            calls = self.run_mock_driver(root, 2, True)
            self.assertEqual(calls, [
                "begin", "integrate", "post_integrate", "base_topology", "CrossSlip", "Collision",
                "Topology", "Remesh", "post_topology", "response",
            ] * 2)
            files = sorted((root / "post_topology").iterdir())
            self.assertEqual([p.name for p in files], ["step_000000001.npz", "step_000000002.npz"])
            for i, path in enumerate(files, 1):
                pair, pair_metadata, _, _ = read_step(root / f"step_{i:09d}")
                snapshot, metadata, derived = read_post_topology(path)
                self.assertEqual(set(pair), {"before", "after"})
                self.assertEqual(pair_metadata["schema_version"], 1)
                self.assertEqual(pair["before"].metadata["stage"], "step_begin")
                self.assertEqual(pair["after"].metadata["stage"], "step_post_integrate")
                self.assertEqual(snapshot.metadata, dict(
                    istep=i, time=i * 0.125 + 0.0625, dt=0.0625, strain=0.01,
                    stage="post_topology", phase="post_topology", integrator="Subcycling",
                    response_updated=False,
                ))
                self.assertEqual(metadata["validation_errors"], [])
                self.assertEqual(len(snapshot.raw["nodes"]["tags"]), 3 + i)
                self.assertEqual(len(pair["after"].raw["nodes"]["tags"]), 2 + i)
                np.testing.assert_array_equal(snapshot.raw["nodes"]["tags"][-1], [3, i])
                np.testing.assert_array_equal(snapshot.raw["nodes"]["constraints"][-1], [0])
                self.assertGreater(snapshot.raw["nodes"]["positions"][-1, 0], 0)
                np.testing.assert_array_equal(snapshot.raw["segs"]["nodeids"][0], [2 + i, 0])
                np.testing.assert_array_equal(derived["endpoint_tags"][0], [[3, i], [0, 7]])
                np.testing.assert_array_equal(snapshot.raw["segs"]["burgers"][0], [-1, 0, 0])
                np.testing.assert_array_equal(snapshot.raw["segs"]["planes"], network()["segs"]["planes"])
                for key, expected in network()["cell"].items():
                    np.testing.assert_array_equal(snapshot.raw["cell"][key], expected)

    def test_one_step_without_topology_modules(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            calls = self.run_mock_driver(root, 1, False)
            self.assertEqual(calls, ["begin", "integrate", "post_integrate", "base_topology",
                                     "post_topology", "response"])
            pair, _, _, _ = read_step(root / "step_000000001")
            topo, _, _ = read_post_topology(root / "post_topology/step_000000001.npz")
            for group, fields in pair["after"].raw.items():
                for key, value in fields.items():
                    np.testing.assert_array_equal(topo.raw[group][key], value)

    def test_preserves_invalid_topology_and_does_not_index_invalid_endpoints(self):
        with TemporaryDirectory() as root:
            recorder = SnapshotRecorder(SnapshotWriter(root))
            raw = network()
            recorder.begin(raw, state(), "Subcycling")
            recorder.finish(raw, state(after=True), "Subcycling")
            invalid = deepcopy(raw)
            invalid["segs"]["nodeids"][0, 0] = 99
            with self.assertRaisesRegex(SnapshotInvariantError, "invalid_nodeids"):
                recorder.post_topology(invalid, state(after=True), "Subcycling")
            path = Path(root) / "post_topology/step_000000001.npz"
            snapshot, metadata, derived = read_post_topology(path)
            self.assertEqual(snapshot.raw["segs"]["nodeids"][0, 0], 99)
            self.assertNotIn("endpoint_tags", derived)
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                recorder.writer.write_post_topology(snapshot, metadata["validation_errors"])
            self.assertEqual(path.read_bytes(), original)

    def test_rejects_wrong_step_or_accepted_dt(self):
        with TemporaryDirectory() as root:
            recorder = SnapshotRecorder(SnapshotWriter(root))
            raw = network()
            recorder.begin(raw, state(), "Subcycling")
            after = state(after=True)
            recorder.finish(raw, after, "Subcycling")
            for changed in (dict(after, istep=2), dict(after, dt=2.0)):
                with self.assertRaisesRegex(SnapshotInvariantError, "no matching accepted integration step"):
                    recorder.post_topology(raw, changed, "Subcycling")
            self.assertFalse((Path(root) / "post_topology").exists())
