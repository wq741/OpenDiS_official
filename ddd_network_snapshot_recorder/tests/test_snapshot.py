from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from snapshot_recorder import SnapshotInvariantError, SnapshotRecorder, SnapshotWriter, make_recording_driver, read_step
from snapshot_recorder.network_snapshot import Snapshot
from snapshot_recorder.snapshot_comparator import compare


def network():
    return {
        "cell": {"h": np.diag([10., 20., 30.]), "origin": np.array([1., 2., 3.]),
                 "is_periodic": [1, 0, 1]},
        "nodes": {"tags": np.array([[0, 7], [1, 7], [1, 9]]),
                  "positions": np.array([[1., 2., 3.], [2., 2., 3.], [3., 2., 3.]]),
                  "constraints": np.array([[0], [1], [0]]),
                  "extra": np.ones((3, 2), dtype=np.float32)},
        "segs": {"nodeids": np.array([[1, 0], [0, 2]]),
                 "burgers": np.array([[1., 0., 0.], [0., 1., 0.]]),
                 "planes": np.array([[0., 0., 1.], [0., 0., 1.]])},
    }


def state(step=1, after=False):
    return {"istep": step, "time": (step + int(after)) * 0.125,
            "dt": 0.125, "strain": 0.01}


def pair(old=None, new=None):
    old = network() if old is None else old
    new = deepcopy(old) if new is None else new
    return (Snapshot.capture(old, state(), "step_begin", "Subcycling"),
            Snapshot.capture(new, state(after=True), "step_post_integrate", "Subcycling"))


class SnapshotTests(TestCase):
    def test_empty_network_and_first_step_without_previous_dt(self):
        data = network()
        for group in ("nodes", "segs"):
            data[group] = {key: value[:0] for key, value in data[group].items()}
        with TemporaryDirectory() as root:
            recorder = SnapshotRecorder(SnapshotWriter(root), motion_bound=0.25, segment_bound=0.25)
            recorder.begin(data, {"istep": 1, "strain": 0.0}, "Subcycling")
            path = recorder.finish(data, state(after=True), "Subcycling")
            snapshots, meta, derived, periodic = read_step(path)
            self.assertIsNone(snapshots["before"].metadata["dt"])
            self.assertEqual(snapshots["before"].metadata["time"], 0.0)
            self.assertEqual(meta["accepted_dt"], 0.125)
            self.assertEqual(derived["before"]["endpoint_tags"].shape, (0, 2, 2))
            self.assertEqual(periodic["segment_corner_positions"].shape, (0, 4, 3))

    def test_capture_copies_and_resolves_full_tags(self):
        data = network()
        snapshot, _ = pair(data)
        np.testing.assert_array_equal(snapshot.endpoint_tags, [[[1, 7], [0, 7]], [[0, 7], [1, 9]]])
        np.testing.assert_array_equal(snapshot.segment_rows, [0, 1])
        data["nodes"]["positions"][0] = 99
        data["nodes"]["tags"][0] = 99
        data["segs"]["nodeids"][0] = 2
        data["cell"]["h"][0, 0] = 99
        np.testing.assert_array_equal(snapshot.raw["nodes"]["positions"][0], [1, 2, 3])
        np.testing.assert_array_equal(snapshot.endpoint_tags[0], [[1, 7], [0, 7]])
        np.testing.assert_array_equal(snapshot.box_lengths, [10, 20, 30])

    def test_multiple_steps_round_trip_all_fields(self):
        with TemporaryDirectory() as root:
            recorder = SnapshotRecorder(SnapshotWriter(root))
            for step in (1, 3, 6):
                old = network()
                expected = deepcopy(old)
                recorder.begin(old, state(step), "Subcycling")
                old["nodes"]["positions"] += 0.125
                path = recorder.finish(old, state(step, True), "Subcycling")
                old["nodes"]["tags"][:] = -1
                snapshots, meta, derived, periodic = read_step(path)
                self.assertEqual(meta["istep"], step)
                self.assertEqual(meta["accepted_dt"], 0.125)
                self.assertFalse(meta["sampling"]["all_accepted_group_substeps"])
                self.assertEqual(snapshots["after"].metadata["stage"], "step_post_integrate")
                self.assertEqual(snapshots["before"].metadata["integrator"], "Subcycling")
                for group, fields in expected.items():
                    for key, value in fields.items():
                        np.testing.assert_array_equal(snapshots["before"].raw[group][key], value)
                np.testing.assert_array_equal(snapshots["after"].raw["nodes"]["positions"],
                                              expected["nodes"]["positions"] + 0.125)
                np.testing.assert_array_equal(derived["before"]["box_lengths"], [10, 20, 30])
                self.assertTrue(np.all(periodic["node_status"] == "ambiguous_no_bound"))
            self.assertEqual(len(list(Path(root).glob("step_*"))), 3)

    def test_rejects_wrong_step_and_missing_before(self):
        with TemporaryDirectory() as root:
            recorder = SnapshotRecorder(SnapshotWriter(root))
            with self.assertRaisesRegex(SnapshotInvariantError, "without a matching"):
                recorder.finish(network(), state(2), "Subcycling")
            recorder.begin(network(), state(1), "Subcycling")
            with self.assertRaisesRegex(SnapshotInvariantError, "missing its after"):
                recorder.begin(network(), state(2), "Subcycling")
            with self.assertRaisesRegex(SnapshotInvariantError, "before 1, after 2"):
                recorder.finish(network(), state(2), "Subcycling")
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_saves_failed_pair_before_raising(self):
        with TemporaryDirectory() as root:
            recorder = SnapshotRecorder(SnapshotWriter(root))
            recorder.begin(network(), state(), "Subcycling")
            after = network()
            after["segs"]["nodeids"][0, 0] = 999
            with self.assertRaisesRegex(SnapshotInvariantError, "invalid_nodeids"):
                recorder.finish(after, state(after=True), "Subcycling")
            path = Path(root) / "step_000000001"
            snapshots, meta, _, _ = read_step(path)
            self.assertFalse(meta["comparison"]["passed"])
            self.assertEqual(snapshots["after"].raw["segs"]["nodeids"][0, 0], 999)
            self.assertIn("invalid_nodeids", (path / "checks.csv").read_text())
            with self.assertRaises(FileExistsError):
                SnapshotWriter(root).write(*pair(), compare(*pair()))

    def test_failed_nonfinite_time_still_writes_standard_json(self):
        with TemporaryDirectory() as root:
            recorder = SnapshotRecorder(SnapshotWriter(root))
            recorder.begin(network(), state(), "Subcycling")
            with self.assertRaisesRegex(SnapshotInvariantError, "nonfinite_metadata"):
                recorder.finish(network(), dict(state(after=True), time=float("nan")), "Subcycling")
            _, meta, _, _ = read_step(Path(root) / "step_000000001")
            self.assertEqual(meta["stages"]["after"]["state"]["time"], "nan")

    def test_adapter_hooks_with_fake_driver(self):
        calls = []
        old_nodes = object()
        shared = network()

        class FakeDriver:
            def __init__(self, timeint):
                self.timeint = timeint

            def step_begin(self, N, state):
                calls.append("begin")

            def step_post_integrate(self, N, state):
                calls.append("post")

            def step(self, N, state):
                self.step_begin(N, state)
                calls.append("integrate")
                shared["nodes"]["positions"] += 1
                self.step_post_integrate(N, state)
                calls.append("topology")

        fake_module = SimpleNamespace(ExaDisNet=object, SimulateNetwork=FakeDriver)
        manager = SimpleNamespace(get_disnet=lambda cls: SimpleNamespace(export_data=lambda: shared))
        with TemporaryDirectory() as root, patch.dict("sys.modules", {"pyexadis_base": fake_module}):
            driver = make_recording_driver()(timeint=SimpleNamespace(integrator_type="Subcycling"),
                                            snapshot_recorder=SnapshotRecorder(SnapshotWriter(root)))
            current = dict(state(), oldnodes_dict=old_nodes)
            driver.step(manager, current)
            self.assertEqual(calls, ["begin", "integrate", "post", "topology"])
            self.assertIs(current["oldnodes_dict"], old_nodes)
            shared["segs"]["burgers"] *= 2

            def corrupt_after_begin(self, N, state):
                self.step_begin(N, state)
                shared["segs"]["burgers"] *= 2
                self.step_post_integrate(N, state)
                calls.append("topology")

            with patch.object(FakeDriver, "step", corrupt_after_begin):
                with self.assertRaises(SnapshotInvariantError):
                    driver.step(manager, state(2))
            self.assertEqual(calls.count("topology"), 1)
