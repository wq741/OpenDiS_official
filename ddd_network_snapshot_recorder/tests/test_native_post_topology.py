"""Run one native step when the local pyexadis extension is available."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from snapshot_recorder import SnapshotRecorder, SnapshotWriter, make_recording_driver, read_post_topology, read_step


class NativeSnapshotTest(TestCase):
    def test_one_native_loop_step(self):
        root = Path(__file__).resolve().parents[2]
        old_path = sys.path[:]
        self.addCleanup(sys.path.__setitem__, slice(None), old_path)
        sys.path.extend(str(root / directory) for directory in ("core/exadis/python", "lib", "python"))
        try:
            import pyexadis
        except ImportError as error:
            self.skipTest(f"Native pyexadis unavailable: {error}")
        from pyexadis_base import CalForce, DisNetManager, ExaDisNet, MobilityLaw, TimeIntegration

        with TemporaryDirectory() as folder:
            folder = Path(folder)
            pyexadis.initialize()
            try:
                angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
                points = np.column_stack((5 + np.cos(angles), 5 + np.sin(angles), np.full(20, 5.0)))
                segments = [[i, (i + 1) % 20, 1.0, 0.0, 0.0] for i in range(20)]
                cell = pyexadis.Cell(h=10 * np.eye(3), is_periodic=[0, 0, 0])
                manager = DisNetManager(ExaDisNet(cell, points, segments))
                state = dict(burgmag=3e-10, mu=160e9, nu=0.31, a=0.01,
                             maxseg=0.3, minseg=0.1, rann=0.02)
                driver = make_recording_driver()(
                    state=state, calforce=CalForce(force_mode="LineTension", state=state, Ec=1e6),
                    mobility=MobilityLaw(mobility_law="SimpleGlide", state=state),
                    timeint=TimeIntegration(integrator="EulerForward", dt=1e-8, state=state),
                    max_step=1, snapshot_recorder=SnapshotRecorder(SnapshotWriter(folder)),
                    applied_stress=np.array([0.0, 0.0, 0.0, 0.0, -2e6, 0.0]),
                )
                driver.run(manager, state)
            finally:
                pyexadis.finalize()

            pair, _, _, _ = read_step(folder / "step_000000001")
            snapshot, manifest, _ = read_post_topology(folder / "post_topology/step_000000001.npz")
            self.assertEqual(snapshot.metadata["dt"], state["dt"])
            self.assertEqual(snapshot.metadata["time"], state["time"])
            self.assertEqual(manifest["validation_errors"], [])
            for group, fields in pair["after"].raw.items():
                for name, value in fields.items():
                    np.testing.assert_array_equal(snapshot.raw[group][name], value)
