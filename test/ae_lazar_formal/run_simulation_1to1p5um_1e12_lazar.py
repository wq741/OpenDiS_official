"""Formal Lazar displacement run. Use the production launcher."""
import argparse
import json
import os
from pathlib import Path
import hashlib
import platform
import subprocess
import sys
LOCAL = Path(__file__).resolve().parent
ROOT = LOCAL.parents[1]
sys.path.insert(0,str(LOCAL.parent))
sys.path.insert(0,str(LOCAL/"native"))
sys.path.insert(0,str(LOCAL))

from generate_loops_1to1p5um_1e12 import (HERE, SIZE_UM, B_MAG, MU, NU, LBOX_B, MAXSEG, MINSEG,
                            DATA_PATH, DEFAULT_OUTPUT, NUM_LOOPS, setup_exadis)
from ae_displacement_lazar import AELazarDisplacementRecorder
from bridge import driver_class

# ---- 动力学与数值参数（单位 b，除非另注）----
A_CORE = 1.0
RTOL = 0.25            # = 0.25 * a（官方默认关系）
RANN = 0.5             # = 2 * rtol（官方默认关系）
NEXTDT = 1e-10         # s
MAXDT = 1e-9           # s

# ---- 加载 ----
ERATE = 1000.0         # 1/s
EDIR = (0.0, 0.0, 1.0)  # [001]
MAX_STRAIN = 0.005

# ---- 位移场点（相对盒子中心的偏移，单位 b；(0,0,0) = 盒子中心）----
# 要多个场点就往列表里加，例如 (2000.0, 0.0, 0.0)。每多一个场点，每步位移计算时间约线性增加。
FIELD_OFFSETS_B = [(0.0, 0.0, 0.0)]
ELL_B = 0.3079

# ---- 输出（print_freq 同时决定 stress_strain_dens.dat 的写出频率）----
PRINT_FREQ = 10
WRITE_FREQ = 10


def last_strain_from_file(output):
    """从 stress_strain_dens.dat 最后一行读应变（第 2 列 = Strain，SimulateNetwork 写出的格式）。"""
    path = output / 'stress_strain_dens.dat'
    try:
        rows = [ln.split() for ln in path.read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith('#')]
        return float(rows[-1][1])
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT+"_lazar")
    parser.add_argument("--steps",type=int,default=10,help="Number of global steps for this local check")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    dest = (LOCAL/args.output_dir).resolve()
    if os.environ.get("EXADIS_MOTION_TRACE") != str(dest/"current.trace") or os.environ.get("EXADIS_STEP_MOTION")!="1":
        env = dict(os.environ, EXADIS_MOTION_TRACE=str(dest/"current.trace"),EXADIS_STEP_MOTION="1",
                   PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),*sys.argv[1:]],env=env,check=True)
        return
    data_path = LOCAL/DATA_PATH.name

    setup_exadis()
    import numpy as np
    import pyexadis
    from pyexadis_base import (ExaDisNet, DisNetManager, SimulateNetwork,
                               CalForce, MobilityLaw, TimeIntegration, Collision,
                               Topology, Remesh, CrossSlip)
    from pyexadis_utils import get_segments_length

    output = Path(args.output_dir).expanduser()
    if not output.is_absolute():
        output = LOCAL / output
    output = output.resolve()
    if output == HERE or output in HERE.parents:
        raise ValueError('输出目录不能是脚本所在目录或其上级目录。')
    if output.exists():
        raise FileExistsError('请换一个新的输出目录：%s' % output)
    if not data_path.is_file():
        raise FileNotFoundError('请先运行 generate_loops_1to1p5um_1e12.py：缺少 %s' % data_path)

    state = {
        'crystal': 'fcc', 'burgmag': B_MAG, 'mu': MU, 'nu': NU,
        'a': A_CORE, 'maxseg': MAXSEG, 'minseg': MINSEG,
        'rtol': RTOL, 'rann': RANN, 'nextdt': NEXTDT, 'maxdt': MAXDT,
    }

    # 所有 pyexadis 调用都必须在 initialize / finalize 之间。CPU 运行：不指定 GPU 设备。
    pyexadis.initialize()
    ae = None
    try:
        G = ExaDisNet()
        G.read_paradis(str(data_path))
        if hasattr(G, 'is_sane') and not G.is_sane():
            raise RuntimeError('输入网络没有通过 is_sane() 检查。')
        net = DisNetManager(G)
        if not np.allclose(np.asarray(net.cell.h), np.eye(3) * LBOX_B, rtol=1e-6, atol=1e-3):
            raise ValueError('输入构型的盒子不是预期的 5 um 立方体。')
        lmax = float(np.max(get_segments_length(net)))
        if lmax > MAXSEG * (1 + 1e-6):
            print('Short check complete.  构型中最长线段 %.2f b 超过 maxseg %.2f b，'
                  '构型可能不是用当前 SIZE_MIN_UM / SIZE_MAX_UM 生成的。' % (lmax, MAXSEG))

        # 场点 = 盒子中心 + 偏移（单位 b，与模拟内部坐标一致）
        cell = net.cell
        center = np.asarray(cell.origin, dtype=float) + 0.5 * np.asarray(cell.h, dtype=float).sum(axis=1)
        field_points = center[None, :] + np.asarray(FIELD_OFFSETS_B, dtype=float)
        output.mkdir(parents=True)
        ae = AELazarDisplacementRecorder(field_points=field_points, ell=ELL_B, nu=NU, order=12,
                                    output_file=str(output / 'ae_displacement_lazar.dat'))
        print('field points (b): %s' % field_points.tolist())

        print('size = %g um | loops = %d | data = %s' % (SIZE_UM, NUM_LOOPS, data_path.name))
        print('output = %s' % output)
        print('maxseg = %.2f b | minseg = %.2f b | a = %g | rtol = %g | rann = %g'
              % (MAXSEG, MINSEG, A_CORE, RTOL, RANN))

        calforce = CalForce(force_mode='SUBCYCLING_MODEL', state=state, Ngrid=64, cell=net.cell)
        mobility = MobilityLaw(mobility_law='FCC_0', state=state,
                               Medge=64103.0, Mscrew=64103.0, vmax=4000.0)
        timeint = TimeIntegration(integrator='Subcycling', rgroups=[0.0, 100.0, 600.0, 1600.0],
                                  state=state, force=calforce, mobility=mobility)
        collision = Collision(collision_mode='Retroactive', state=state)
        topology = Topology(topology_mode='TopologyParallel', state=state,
                            force=calforce, mobility=mobility)
        remesh = Remesh(remesh_rule='LengthBased', state=state)
        cross_slip = CrossSlip(cross_slip_mode='ForceBasedParallel', state=state, force=calforce)
        print('  Cross-slip   : ON, mode = ForceBasedParallel')

        Driver = driver_class(SimulateNetwork, ExaDisNet)
        sim = Driver(
            calforce=calforce, mobility=mobility, timeint=timeint, collision=collision,
            topology=topology, remesh=remesh, cross_slip=cross_slip, vis=None,
            loading_mode='strain_rate', erate=ERATE, edir=np.array(EDIR),
            max_strain=MAX_STRAIN, burgmag=B_MAG, state=state,
            print_freq=PRINT_FREQ, write_freq=WRITE_FREQ, write_dir=str(output),
            ae_recorder=ae)
        if Path(pyexadis.__file__).resolve().parent != LOCAL/"native":
            raise RuntimeError("Unexpected native extension")
        sim.short_steps = args.steps
        commit = subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True).stdout.strip() if (ROOT/".git").exists() else None
        def digest(path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        parameters = dict(state_input={k:state[k] for k in
            ("crystal","burgmag","mu","nu","a","maxseg","minseg","rtol","rann","nextdt","maxdt")},
            target_strain=MAX_STRAIN,strain_rate=ERATE,direction=EDIR,density_target_m2=1e12,
            loop_range_um=[1.,1.5],box_um=5.,seed=42,loop_count=NUM_LOOPS,short_steps=args.steps,
            ngrid=64,rgroups=[0,100,600,1600],mobility="FCC_0",Medge=64103,Mscrew=64103,vmax=4000,
            collision="Retroactive",topology="TopologyParallel",remesh="LengthBased",cross_slip="ForceBasedParallel",
            force="SUBCYCLING_MODEL",integrator="Subcycling",field_points_b=field_points.tolist(),
            ell_b=ELL_B,order=12,periodic="fixed lab point, nearest old segment midpoint, free-space kernel",
            commit=commit,extension_sha256=digest(pyexadis.__file__),input_sha256=digest(data_path),
            source_sha256={str(p.relative_to(LOCAL)):digest(p) for p in [*LOCAL.glob("*.py"),*(p for p in (LOCAL/"overlay").rglob("*") if p.is_file())]},
            python=sys.version,platform=platform.platform(),numpy=np.__version__,device="CPU Serial")
        (output/"parameters.json").write_text(json.dumps(parameters,indent=2))
        final_state = sim.run(net, state)

        strain = None
        try:
            strain = float(final_state['strain'])
        except Exception:
            pass
        if strain is None or not np.isfinite(strain):
            strain = last_strain_from_file(output)
        reached = bool(strain is not None and abs(strain) >= MAX_STRAIN * (1 - 1e-3))
        output.mkdir(parents=True, exist_ok=True)
        (output / 'completion.json').write_text(json.dumps({
            'size_um': SIZE_UM, 'final_total_strain': strain, 'target_total_strain': MAX_STRAIN,
            'target_reached': reached, 'strain_rate_s': ERATE, 'loading_direction': list(EDIR),
            'field_offsets_b': [list(o) for o in FIELD_OFFSETS_B],
        }, indent=2) + '\n', encoding='utf-8')
        if reached:
            print('Completed: total strain = %.8g; results: %s' % (strain, output))
        else:
            print('Short check complete.  短步应变（当前 %s，目标 %g）。结果目录：%s' % (strain, MAX_STRAIN, output))
    finally:
        if ae is not None:
            ae.close()
        pyexadis.finalize()


if __name__ == '__main__':
    main()
