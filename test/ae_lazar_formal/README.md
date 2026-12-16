# Lazar AE source migration

This package targets the cloud sync checkout with ExaDiS at
`267ac537297efb020a7e8c55d9998997d8503790`. The GitHub feature branch is
based on GitHub main solely for transport. Its parent repository records a
different ExaDiS revision. Apply only this additive migration commit to the
existing cloud branch. Preserve its submodule checkout.

Use the supplied seeded input. The validated CPU driver uses a fixed box-center
field point, free-space Lazar surface quadrature of order 12 and ell = 0.3079 b.
It accumulates accepted and retained RKF motion by node tag, excludes topology
from swept surfaces, and checks the source image consistently within each step.
The Cu loading target is 0.005, with density 1e12 per square metre and nu 0.324.

## Later Linux build and short check

In this directory, activate opendis_cpu and verify the ExaDiS submodule
revision above and its Kokkos and pybind11 submodules. Required dependencies
include Python with development files, NumPy, SciPy, CMake, a C++ compiler,
FFTW development headers/library and Ninja for the example below.
The build script needs a new private work directory. It copies the engine
and applies overlay there. CMake places the extension and Python wrappers
in native/. Existing public engine sources and binaries stay in place.

    python build_native.py ../lazar_build_private -G Ninja -DCMAKE_BUILD_TYPE=Release
    python -B run_simulation_1to1p5um_1e12_lazar.py --steps 10 --output-dir short_cloud_10
    python -B check_short.py short_cloud_10

Each run requires a new output directory. No Linux build or simulation was
performed as part of this migration. The validated Windows binaries and local
output files are excluded.
