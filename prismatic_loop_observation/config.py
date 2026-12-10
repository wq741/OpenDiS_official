"""Units are b, Pa and s unless a name explicitly indicates otherwise."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
BOX_M = 3.0e-6
EDGE_M = (1.2e-6, 1.4e-6)
NUM_LOOPS = 6
SEED = 42
UNIFORM = True
B_MAG = 2.55e-10
LBOX_B = BOX_M / B_MAG
EDGE_B = tuple(length / B_MAG for length in EDGE_M)
# Preserve the actual numerical settings of the preceding 1e12 project.
MAXSEG = (1.0e-6 / B_MAG) / 5 * 1.001
MINSEG = MAXSEG / 4
STATE = dict(crystal="fcc", burgmag=B_MAG, mu=54.6e9, nu=0.324, a=1.0,
             rtol=0.25, rann=0.5, nextdt=1e-10, maxdt=1e-9,
             maxseg=MAXSEG, minseg=MINSEG)
FORCE = dict(force_mode="SUBCYCLING_MODEL", Ngrid=64)
MOBILITY = dict(mobility_law="FCC_0", Medge=64103.0, Mscrew=64103.0, vmax=4000.0)
INTEGRATOR = dict(integrator="Subcycling", rgroups=[0.0, 100.0, 600.0, 1600.0])
MODULES = dict(collision_mode="Retroactive", topology_mode="TopologyParallel",
               remesh_rule="LengthBased", cross_slip_mode="ForceBasedParallel")
LOADING = dict(loading_mode="strain_rate", erate=1000.0, edir=(0.0, 0.0, 1.0), max_strain=0.002)
PRINT_FREQ = WRITE_FREQ = 1
MIN_CLEARANCE_B = 2 * STATE["rann"]
FCC_DIRECTIONS = ((1, 1, 0), (-1, 1, 0), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1))


def setup_paths():
    root = Path(os.environ.get("EXADIS_ROOT", ROOT)).expanduser().resolve()
    for path in (root / "core/exadis/python", root / "lib", root / "python",
                 ROOT / "ddd_network_snapshot_recorder"):
        if str(path) not in sys.path:
            sys.path.append(str(path))


def generation_parameters():
    return dict(crystal="fcc", Lbox=LBOX_B, num_loops=NUM_LOOPS, radius=list(EDGE_B),
                maxseg=MAXSEG, seed=SEED, uniform=UNIFORM)


def configuration():
    return dict(backend_required="CPU (Serial/OpenMP build)", box_m=BOX_M, edge_range_m=EDGE_M,
                generation=generation_parameters(), state=STATE, force=FORCE, mobility=MOBILITY,
                integrator=INTEGRATOR, modules=MODULES, loading=LOADING, print_freq=PRINT_FREQ,
                write_freq=WRITE_FREQ, min_initial_clearance_b=MIN_CLEARANCE_B)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def new_output(path):
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path
