"""Stage a private build tree and apply the verified diagnostic source overlay."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(__doc__)
parser.add_argument("work",type=Path,help="New independent build workspace")
parser.add_argument("cmake_args",nargs=argparse.REMAINDER)
args=parser.parse_args()
work=args.work.resolve()
work.mkdir(parents=True,exist_ok=False)
src=work/"engine"
shutil.copytree(here.parents[1]/"core"/"exadis",src,ignore=shutil.ignore_patterns(".git","__pycache__","*.pyd","*.so"))
shutil.copytree(here/"overlay",src,dirs_exist_ok=True)
shutil.copy2(here/"mingw_io.h",work)
(work/"CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.19)
project(LocalLazar LANGUAGES CXX)
if(WIN32)
  add_library(LIBDL INTERFACE)
endif()
add_subdirectory(engine)
if(MINGW)
  target_compile_options(pyexadis PRIVATE -include ${CMAKE_CURRENT_SOURCE_DIR}/mingw_io.h -Wa,-mbig-obj)
endif()
""")
subprocess.run(["cmake","-S",str(work),"-B",str(work/"build"),
                "-DKokkos_ENABLE_OPENMP=OFF","-DEXADIS_PYTHON_BINDING=ON",
                "-DPYTHON_EXECUTABLE="+sys.executable,"-DPYEXADIS_OUTPUT_DIR="+str(here/"native"),
                *args.cmake_args],check=True)
subprocess.run(["cmake","--build",str(work/"build"),"--target","pyexadis"],check=True)
