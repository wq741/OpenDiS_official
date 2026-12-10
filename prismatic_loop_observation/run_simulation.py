"""Run the six-ring loading case with per-step Python snapshot recording."""
import argparse
import csv
import json
import math
from pathlib import Path
import traceback

import numpy as np

import config as cfg
from generate_initial_network import exadis_cpu
from geometry import inspect_geometry


def load_initial(path):
    with np.load(path, allow_pickle=False) as archive:
        return {group: {key[len(group) + 1:]: archive[key] for key in archive.files
                        if key.startswith(group + "_")} for group in ("cell", "nodes", "segs")}


def aggregate_checks(output):
    snapshots = output / "network_snapshots"
    with (output / "network_checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("istep", "time_s", "accepted_dt_s", "passed", "error_count", "plane_change_count"))
        for path in sorted(snapshots.glob("step_*/metadata.json")):
            meta = json.loads(path.read_text(encoding="utf-8"))
            check = meta["comparison"]
            writer.writerow((meta["istep"], meta["stages"]["after"]["state"]["time"], meta["accepted_dt"],
                             check["passed"], len(check["errors"]), len(check["plane_changes"])))


def run_native(data, output, state, config_timeline):
    from pyexadis_base import (CalForce, Collision, CrossSlip, DisNetManager, ExaDisNet, MobilityLaw,
                               Remesh, TimeIntegration, Topology)
    from snapshot_recorder import SnapshotRecorder, SnapshotWriter, make_recording_driver

    inspect_geometry(data)
    G = ExaDisNet().import_data(data)
    if not G.is_sane():
        raise ValueError("ExaDiS rejected the loaded initial network")
    initial = G.export_data()
    geometry = inspect_geometry(initial)
    if geometry["nodes_outside_primary_cell"]:
        raise ValueError("Loaded initial positions must be in the primary cell")
    cfg.write_json(output / "initial_geometry.json", dict(provenance="loaded native network", **geometry))
    manager = DisNetManager(G)
    force = CalForce(state=state, cell=G.cell, **cfg.FORCE)
    mobility = MobilityLaw(state=state, **cfg.MOBILITY)
    integrator = TimeIntegration(state=state, force=force, mobility=mobility, **cfg.INTEGRATOR)
    collision = Collision(state=state, collision_mode=cfg.MODULES["collision_mode"])
    topology = Topology(state=state, force=force, mobility=mobility,
                        topology_mode=cfg.MODULES["topology_mode"])
    remesh = Remesh(state=state, remesh_rule=cfg.MODULES["remesh_rule"])
    cross_slip = CrossSlip(state=state, force=force, cross_slip_mode=cfg.MODULES["cross_slip_mode"])
    RecorderDriver = make_recording_driver()

    # step_end is after the stock native output and response update.
    # Native config.<istep>.data has no simulation time field.
    class ObservationDriver(RecorderDriver):
        def step_end(self, N, state):
            super().step_end(N, state)
            step = state["istep"]
            timeline.writerow((step, state["time"], state["dt"], state["strain"], state["stress"],
                               state["density"], f"config.{step}.data",
                               f"network_snapshots/step_{step:09d}"))
            config_timeline.flush()

    timeline = csv.writer(config_timeline)
    timeline.writerow(("istep", "time_s", "dt_s", "strain", "stress_pa", "density_m2",
                       "native_config", "snapshot_directory"))
    timeline.writerow((0, 0.0, "", 0.0, 0.0, geometry["density_m2"], "config.0.data", ""))
    config_timeline.flush()
    sim = ObservationDriver(
        snapshot_recorder=SnapshotRecorder(SnapshotWriter(output / "network_snapshots")),
        calforce=force, mobility=mobility, timeint=integrator, collision=collision,
        topology=topology, remesh=remesh, cross_slip=cross_slip, vis=None, state=state,
        burgmag=cfg.B_MAG, print_freq=cfg.PRINT_FREQ, write_freq=cfg.WRITE_FREQ,
        write_dir=str(output), **cfg.LOADING,
    )
    try:
        return sim.run(manager, state)
    finally:
        sim.write_results()


def finite_state_value(state, key):
    value = state.get(key)
    return float(value) if value is not None and math.isfinite(value) else None


def run(initial_path, output_path):
    output = cfg.new_output(output_path)
    state = cfg.STATE.copy()
    target = cfg.LOADING["max_strain"]
    completion = dict(status="incomplete", target_reached=False, target_total_strain=target)
    cfg.write_json(output / "completion.json", completion)
    settings = cfg.configuration()
    settings["initial_network_file"] = str(initial_path.resolve())
    cfg.write_json(output / "simulation_config.json", settings)
    try:
        data = load_initial(initial_path)
        with exadis_cpu(), (output / "step_state.csv").open("w", encoding="utf-8", newline="") as stream:
            state = run_native(data, output, state, stream)
        strain = finite_state_value(state, "strain")
        if strain is None or strain < target:
            raise RuntimeError(f"Target strain {target:g} was not reached: {strain}")
        aggregate_checks(output)
        completion.update(status="completed", target_reached=True)
    except BaseException as error:
        completion.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                          error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        if not (output / "network_checks.csv").exists():
            try:
                aggregate_checks(output)
            except (OSError, KeyError, ValueError) as report_error:
                completion["summary_error"] = str(report_error)
        raise
    finally:
        completion.update(last_istep=state.get("istep"), final_total_strain=finite_state_value(state, "strain"),
                          last_time_s=finite_state_value(state, "time"))
        cfg.write_json(output / "completion.json", completion)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=cfg.RESULTS / "initial_network/initial_network.npz")
    parser.add_argument("--output-dir", type=Path, default=cfg.RESULTS / "simulation_001")
    args = parser.parse_args()
    print(run(args.initial, args.output_dir))


if __name__ == "__main__":
    main()
