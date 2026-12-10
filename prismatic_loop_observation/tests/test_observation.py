"""Local tests. The geometry test runs official NumPy code without a native system."""
import ast
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import config as cfg
from geometry import inspect_geometry, periodic_distance, segment_distance
import run_simulation as runner


def official_numpy_geometry():
    source = cfg.ROOT / "core/exadis/python/pyexadis_utils.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    targets = {"generate_prismatic_config", "insert_prismatic_loop"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in targets]
    if {node.name for node in functions} != targets:
        raise AssertionError("Expected official NumPy geometry entry points")

    def capture(cell, nodes, segs):
        nodes = np.asarray(nodes)
        segs = np.asarray(segs)
        return {"cell": {"h": cell.h, "origin": cell.origin, "is_periodic": np.ones(3, dtype=int)},
                "nodes": {"positions": nodes[:, :3] % cfg.LBOX_B,
                          "tags": np.column_stack((np.zeros(len(nodes), dtype=int), np.arange(len(nodes)))),
                          "constraints": nodes[:, 3:4].astype(int)},
                "segs": {"nodeids": segs[:, :2].astype(int), "burgers": segs[:, 2:5], "planes": segs[:, 5:8]}}

    namespace = dict(np=np, pyexadis=SimpleNamespace(
        Cell=lambda length: SimpleNamespace(h=np.eye(3) * length, origin=np.zeros(3))),
        NodeConstraints=SimpleNamespace(UNCONSTRAINED=0), ExaDisNet=capture)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["generate_prismatic_config"](**cfg.generation_parameters())


class ObservationTests(unittest.TestCase):
    def test_units_and_preserved_parameters(self):
        self.assertAlmostEqual(cfg.LBOX_B * cfg.B_MAG, 3e-6)
        np.testing.assert_allclose(np.asarray(cfg.EDGE_B) * cfg.B_MAG, [1.2e-6, 1.4e-6], rtol=1e-12, atol=0)
        self.assertAlmostEqual(cfg.MAXSEG, 785.0980392156862)
        self.assertEqual(cfg.MINSEG, cfg.MAXSEG / 4)
        self.assertEqual((cfg.PRINT_FREQ, cfg.WRITE_FREQ), (1, 1))

    def test_official_geometry_and_reproducibility(self):
        first, second = official_numpy_geometry(), official_numpy_geometry()
        np.testing.assert_array_equal(first["nodes"]["positions"], second["nodes"]["positions"])
        self.assertEqual(inspect_geometry(first), inspect_geometry(second))
        geo = inspect_geometry(first)
        self.assertEqual(len(geo["rings"]), 6)
        self.assertEqual(geo["nodes_outside_primary_cell"], 0)
        self.assertGreater(geo["closest_pair"]["distance_b"], cfg.MIN_CLEARANCE_B)
        self.assertAlmostEqual(geo["density_m2"] * cfg.BOX_M**3, geo["total_line_length_m"])
        self.assertEqual(len(geo["pair_distances"]), 15)

    def test_periodic_and_intersection_distances(self):
        L = cfg.LBOX_B
        a, b = np.array([1., 0, 0]), np.array([1., 2, 0])
        c, d = np.array([L - 1, 0, 0]), np.array([L - 1, 2, 0])
        self.assertAlmostEqual(periodic_distance(a, b, c, d), 2)
        self.assertAlmostEqual(segment_distance(a, b, np.array([0., 1, 0]), np.array([2., 1, 0])), 0)

    def test_output_cannot_be_reused(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "results"
            self.assertEqual(cfg.new_output(target), target)
            with self.assertRaises(FileExistsError):
                cfg.new_output(target)

    def test_pairing_and_failed_completion_without_native_execution(self):
        cfg.setup_paths()
        from snapshot_recorder import SnapshotRecorder, SnapshotWriter, read_step

        @contextmanager
        def no_native():
            yield

        def fake_runner(data, output, state, stream):
            recorder = SnapshotRecorder(SnapshotWriter(output / "network_snapshots"))
            for step in (1, 2):
                state.update(istep=step, time=(step - 1) * 1e-9, strain=0.001)
                recorder.begin(data, state, "Subcycling")
                state.update(time=step * 1e-9, dt=1e-9)
                recorder.finish(data, state, "Subcycling")
            return state

        with TemporaryDirectory() as folder:
            folder = Path(folder)
            initial = folder / "initial.npz"
            data = official_numpy_geometry()
            np.savez(initial, **{f"{group}_{key}": value for group, fields in data.items()
                                 for key, value in fields.items()})
            out = folder / "run"
            with patch.object(runner, "exadis_cpu", no_native), patch.object(runner, "run_native", fake_runner):
                with self.assertRaisesRegex(RuntimeError, "Target strain"):
                    runner.run(initial, out)
            completion = json.loads((out / "completion.json").read_text())
            self.assertFalse(completion["target_reached"])
            self.assertEqual(completion["status"], "failed")
            for step in (1, 2):
                snapshots, _, _, _ = read_step(out / f"network_snapshots/step_{step:09d}")
                self.assertEqual([frame.metadata["istep"] for frame in snapshots.values()], [step, step])
            self.assertEqual(len((out / "network_checks.csv").read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
