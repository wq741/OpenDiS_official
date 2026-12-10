"""Generate and validate the six-ring initial network using official ExaDiS."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import config as cfg
from geometry import inspect_geometry


@contextmanager
def exadis_cpu():
    cfg.setup_paths()
    import pyexadis

    # The installed extension must be a CPU build. device_id does not select
    # the Kokkos execution-space backend.
    pyexadis.initialize(verbose=True)
    try:
        yield pyexadis
    finally:
        pyexadis.finalize()


def export_initial(output):
    from pyexadis_utils import generate_prismatic_config

    network = generate_prismatic_config(**cfg.generation_parameters())
    raw = network.export_data()
    origin = np.asarray(raw["cell"]["origin"])
    positions = raw["nodes"]["positions"]
    network.set_positions(origin + (positions - origin) % cfg.LBOX_B)
    if not network.is_sane():
        raise ValueError("ExaDiS rejected the initial network")
    data = network.export_data()
    geometry = inspect_geometry(data)
    if geometry["nodes_outside_primary_cell"]:
        raise ValueError("Wrapped initial nodes must be inside the primary cell")
    np.savez_compressed(output / "initial_network.npz",
                        **{f"{group}_{key}": value for group, fields in data.items()
                           for key, value in fields.items()})
    network.write_data(str(output / "initial.data"))
    cfg.write_json(output / "geometry.json", dict(provenance="native ExaDiS export_data",
                                                   seed=cfg.SEED, **geometry))
    return geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=cfg.RESULTS / "initial_network")
    args = parser.parse_args()
    with exadis_cpu():
        output = cfg.new_output(args.output_dir)
        cfg.write_json(output / "simulation_config.json", cfg.configuration())
        geometry = export_initial(output)
    print(f"{geometry['nodes']} nodes, {geometry['segments']} segments, "
          f"density {geometry['density_m2']:.9g} m^-2; "
          f"closest rings {geometry['closest_pair']}")


if __name__ == "__main__":
    main()
