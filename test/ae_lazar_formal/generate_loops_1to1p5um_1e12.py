"""生成 FCC 棱柱位错环的初始构型（边长在 [SIZE_MIN_UM, SIZE_MAX_UM] 内均匀随机）。先运行本脚本，再运行 run_simulation.py。

只改下面的 SIZE_MIN_UM / SIZE_MAX_UM：环数、radius 范围、maxseg、minseg、文件名都由它们自动算出。
每个环的边长由官方函数在 [min, max] 内均匀随机抽取（radius 传 [min, max] 列表）。
run_simulation.py 会从本文件导入这些常数，所以两个脚本放在同一个目录即可。

做法：调用官方 generate_prismatic_config（依次轮流使用 6 个 1/2<110> 柏氏矢量，
每个环占该柏氏矢量对应的两个 {111} 面；位置为网格加抖动；不做环间距检查）。
所有传给 ExaDiS 的长度单位都是 b。

用法：python generate_loops_1to1p5um_1e12.py
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ============================ 每次只改这一行 ============================
SIZE_MIN_UM = 1.0      # 环边长下限 (um)
SIZE_MAX_UM = 1.5      # 环边长上限 (um)；两者相等 = 固定尺寸
# ========================================================================

# ---- 材料与盒子 ----
B_MAG = 2.55e-10       # m，柏氏矢量模长
MU = 54.6e9            # Pa，剪切模量
NU = 0.324             # 泊松比
CELL_M = 5.0e-6        # m，立方盒子边长
RHO = 1.0e12           # m^-2，目标位错线密度
SEED = 42              # 随机种子（必须 > 0 才会生效）
UNIFORM = True         # 环的位置：网格加抖动，分布更均匀

# ---- 离散化：maxseg 使一条边正好分成 SEGS_PER_EDGE 段，minseg = maxseg / 4 ----
SEGS_PER_EDGE = 5
MAXSEG_SAFETY = 1.001  # 避免浮点误差把 5.0000..1 向上取整成 6 段

# ---- 由 SIZE_UM 推出的量（不要改）----
LBOX_B = CELL_M / B_MAG                                   # 盒子边长，单位 b
SIZE_UM = 0.5 * (SIZE_MIN_UM + SIZE_MAX_UM)               # 平均边长（run_simulation.py 仍按此名导入）
RADIUS_MIN_B = SIZE_MIN_UM * 1e-6 / B_MAG                 # 官方函数的 radius = 菱形边长，单位 b
RADIUS_MAX_B = SIZE_MAX_UM * 1e-6 / B_MAG
RADIUS_B = [RADIUS_MIN_B, RADIUS_MAX_B]                   # 传给官方函数的 [min, max]
# 环数 = 目标总线长 / 每环平均周长(4*平均边长)，四舍五入。实际总线长取决于随机抽到的边长，
# 所以密度只是接近目标，不会正好等于目标。
NUM_LOOPS = int(math.floor(RHO * CELL_M ** 3 / (4.0 * SIZE_UM * 1e-6) + 0.5 + 1e-9))
MAXSEG = RADIUS_MIN_B / SEGS_PER_EDGE * MAXSEG_SAFETY     # 按最小的环：最小环每边 5 段，大环每边更多段
MINSEG = MAXSEG / 4.0
if SIZE_MIN_UM == SIZE_MAX_UM:
    TAG = ('%g' % SIZE_MIN_UM).replace('.', 'p') + 'um'
else:
    TAG = ('%gto%g' % (SIZE_MIN_UM, SIZE_MAX_UM)).replace('.', 'p') + 'um'   # 1~1.5 -> '1to1p5um'
TAG = TAG + '_rho' + ('%g' % RHO).replace('+', '').replace('.', 'p')          # 追加密度，例如 _rho1e12
DATA_PATH = HERE / ('prismatic_%s_N%d.data' % (TAG, NUM_LOOPS))
MANIFEST_PATH = HERE / ('prismatic_%s_N%d.json' % (TAG, NUM_LOOPS))
DEFAULT_OUTPUT = 'output_prismatic_%s' % TAG

# 官方 generate_prismatic_config 里 FCC 的 6 个柏氏矢量方向（顺序一致）
BURG_DIRS = np.array([[1., 1., 0.], [-1., 1., 0.], [1., 0., 1.],
                      [-1., 0., 1.], [0., 1., 1.], [0., -1., 1.]])
BURG_DIRS = BURG_DIRS / np.linalg.norm(BURG_DIRS, axis=1)[:, None]
BURG_NAMES = ['[ 1 1 0]', '[-1 1 0]', '[ 1 0 1]', '[-1 0 1]', '[ 0 1 1]', '[ 0-1 1]']
NEAR_THRESHOLDS_B = [0.5, 10.0, 100.0, 1000.0]            # 环间近距离统计的阈值，单位 b


def setup_exadis():
    """把 pyexadis 相关目录加入 sys.path。
    默认从本文件向上找仓库根目录（含 core/exadis/python/pyexadis_base.py），
    也可以用环境变量 EXADIS_ROOT 指定仓库根目录。"""
    env = os.environ.get('EXADIS_ROOT')
    roots = [Path(env).expanduser().resolve()] if env else list(HERE.parents)
    root = next((p for p in roots
                 if (p / 'core' / 'exadis' / 'python' / 'pyexadis_base.py').is_file()), None)
    if root is None:
        raise RuntimeError('找不到 core/exadis/python/pyexadis_base.py：请把脚本放在仓库内 '
                           '（如 my_work/simulation/），或设置环境变量 EXADIS_ROOT。')
    for sub in (('core', 'exadis', 'python'), ('python',), ('lib',)):
        d = root.joinpath(*sub)
        if d.is_dir() and str(d) not in sys.path:
            sys.path.append(str(d))
    return root


# ======================= 环间距离统计（纯 numpy）=======================
def seg_seg_dist(p1, q1, p2, q2):
    """两组线段之间的最短距离（向量化，最后一维是 xyz）。线段 1: p1->q1，线段 2: p2->q2。
    算法：Ericson《Real-Time Collision Detection》的 ClosestPtSegmentSegment。"""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    denom = a * e - b * b
    ok = denom > 1e-12 * a * e
    s = np.where(ok, np.clip((b * f - c * e) / np.where(ok, denom, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / e
    t_lo = t < 0.0
    t_hi = t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s = np.where(t_lo, np.clip(-c / a, 0.0, 1.0), s)
    s = np.where(t_hi, np.clip((b - c) / a, 0.0, 1.0), s)
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t[..., None]
    return np.linalg.norm(c1 - c2, axis=-1)


def loop_labels_from_segments(nodeids, nnodes):
    """并查集：被线段连着的节点属于同一个环。返回每个节点的环编号（0 开始）。"""
    parent = np.arange(nnodes)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in np.asarray(nodeids):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(nnodes)])
    _, label = np.unique(roots, return_inverse=True)
    return label


def min_loop_distances(r1, r2, seg_loop, box_len, chunk=100):
    """每一对环之间的最短线到线距离（立方盒子周期边界）。返回 (Nloop, Nloop) 矩阵，
    对角线为 inf。r1, r2 为线段端点（r2 已取 r1 的最近镜像）。
    镜像选择：用线段中点之差的最近镜像。线段长度（<= maxseg）远小于半个盒子，
    对我们关心的近距离没有歧义。同一个环与自己的镜像之间不比较。"""
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    seg_loop = np.asarray(seg_loop)
    nseg = len(r1)
    nloop = int(seg_loop.max()) + 1
    mid = 0.5 * (r1 + r2)
    M = np.full((nloop, nloop), np.inf)
    for i0 in range(0, nseg, chunk):
        i1 = min(i0 + chunk, nseg)
        delta = mid[None, :, :] - mid[i0:i1, None, :]
        shift = -box_len * np.round(delta / box_len)
        p2 = r1[None, :, :] + shift
        q2 = r2[None, :, :] + shift
        p1 = np.broadcast_to(r1[i0:i1, None, :], p2.shape)
        q1 = np.broadcast_to(r2[i0:i1, None, :], p2.shape)
        D = seg_seg_dist(p1, q1, p2, q2)
        li = seg_loop[i0:i1][:, None]
        lj = seg_loop[None, :]
        D = np.where(li == lj, np.inf, D)
        np.minimum.at(M, (np.broadcast_to(li, D.shape), np.broadcast_to(lj, D.shape)), D)
    return M


def near_stats(M, thresholds):
    """对每个阈值：(阈值, 有近邻的环数, 近距离的环对数)。"""
    iu = np.triu_indices(M.shape[0], k=1)
    nearest = M.min(axis=1)
    return [(t, int(np.sum(nearest < t)), int(np.sum(M[iu] < t))) for t in thresholds]


def predict_edges_um(seed, num_loops, uniform):
    """按官方函数的随机数调用顺序，在本地重现每个环的边长 (um)，用于核对（纯 numpy）。
    官方顺序：seed -> (uniform 时) 排列 + 位置抖动 / (否则) 位置 -> 边长 R。"""
    np.random.seed(seed)
    if uniform:
        ngrid = np.ceil((1.0 * num_loops) ** (1.0 / 3.0))
        n = int(ngrid) ** 3
        np.random.permutation(n)
        np.random.rand(n, 3)
    else:
        np.random.rand(num_loops, 3)
    if SIZE_MIN_UM == SIZE_MAX_UM:
        return SIZE_MIN_UM * np.ones(num_loops)
    return np.random.uniform(SIZE_MIN_UM, SIZE_MAX_UM, size=(num_loops,))


# ============================== 主流程 ==============================
def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    setup_exadis()
    import pyexadis
    from pyexadis_base import DisNetManager
    from pyexadis_utils import (generate_prismatic_config, write_data,
                                dislocation_density, get_segments_end_points)

    if DATA_PATH.exists() or MANIFEST_PATH.exists():
        raise FileExistsError('目标文件已存在，请先移走再重新生成：%s' % DATA_PATH)

    lines, warnings = [], []

    def log(s=''):
        print(s)
        lines.append(s)

    def warn(s):
        warnings.append(s)
        log('WARNING: ' + s)

    log('size = %g ~ %g um (mean %g) | loops = %d | radius(edge) = %.2f ~ %.2f b | maxseg = %.2f b | minseg = %.2f b'
        % (SIZE_MIN_UM, SIZE_MAX_UM, SIZE_UM, NUM_LOOPS, RADIUS_MIN_B, RADIUS_MAX_B, MAXSEG, MINSEG))
    edges_um = predict_edges_um(SEED, NUM_LOOPS, UNIFORM)
    nseg_edge = np.ceil(edges_um * 1e-6 / B_MAG / MAXSEG - 1e-9).astype(int)   # 官方：ceil(边长/maxseg)
    log('predicted edge lengths: min %.3f, max %.3f, mean %.3f um' % (edges_um.min(), edges_um.max(), edges_um.mean()))

    if os.environ.get('EXADIS_CPU') == '1':
        pyexadis.initialize()
    else:
        pyexadis.initialize(num_threads=1, device_id=0, verbose=True)
    try:
        G = generate_prismatic_config('fcc', LBOX_B, NUM_LOOPS, RADIUS_B, maxseg=MAXSEG,
                                      seed=SEED, uniform=UNIFORM)
        if hasattr(G, 'is_sane') and not G.is_sane():
            raise RuntimeError('生成的网络没有通过 is_sane() 检查。')
        N = DisNetManager(G)

        data = N.export_data()
        rn = np.asarray(data['nodes']['positions'])
        segs = data['segs']
        nodeids = np.asarray(segs['nodeids']).astype(int)
        nnodes, nsegs = len(rn), len(nodeids)
        expect_nodes = int(4 * nseg_edge.sum())
        log('nodes = %d (expected %d) | segments = %d' % (nnodes, expect_nodes, nsegs))
        if nnodes != expect_nodes:
            warn('节点数与按重现的边长预测的不符：随机数顺序可能与官方函数不一致，或 maxseg 取整有偏差。')

        rho = float(dislocation_density(N, B_MAG))
        rho_expect = 4.0 * edges_um.sum() * 1e-6 / CELL_M ** 3
        log('density = %.5e m^-2 (target %.1e, ratio %.3f; analytic for this loop count %.5e)'
            % (rho, RHO, rho / RHO, rho_expect))
        if abs(rho / rho_expect - 1.0) > 1e-4:
            warn('密度与解析值相差超过 1e-4。')

        write_data(N, str(DATA_PATH))
        log('written: %s' % DATA_PATH)

        # ------ 统计（失败不影响已写出的构型文件）------
        summary = {}
        try:
            node_label = loop_labels_from_segments(nodeids, nnodes)
            nl = int(node_label.max()) + 1
            log('connected loops found = %d (expected %d)' % (nl, NUM_LOOPS))
            if nl != NUM_LOOPS:
                warn('连通分量数与环数不符（环之间可能已经共用了节点）。')
            seg_loop = node_label[nodeids[:, 0]]

            counts = np.bincount(np.arange(NUM_LOOPS) % 6, minlength=6)
            log('loops per Burgers direction (official cycling order, by construction):')
            for nm, c in zip(BURG_NAMES, counts):
                note = '   <- z 分量为 0，[001] 加载下分切应力为 0' if nm.strip() in ('[ 1 1 0]', '[-1 1 0]') else ''
                log('   %s : %d%s' % (nm, c, note))
            log('loops with zero driving force under [001] (by construction): %d / %d'
                % (counts[0] + counts[1], NUM_LOOPS))
            burg = segs.get('burgers')
            if burg is not None and nl == NUM_LOOPS:
                burg = np.asarray(burg)
                got = np.zeros(6, dtype=int)
                for k in range(nl):
                    bk = burg[np.where(seg_loop == k)[0][0]]
                    got[np.argmax(np.abs(BURG_DIRS @ (bk / np.linalg.norm(bk))))] += 1
                if sorted(got.tolist()) != sorted(counts.tolist()):
                    warn('按线段读出的各方向环数与官方轮流顺序的预期不一致：%s' % got.tolist())
                else:
                    log('(与导出数据中读出的柏氏矢量方向一致)')

            r1, r2 = get_segments_end_points(N)
            M = min_loop_distances(np.asarray(r1), np.asarray(r2), seg_loop, LBOX_B)
            dmin = float(M.min())
            log('closest loop-to-loop line distance: %.3f b (%.2f nm)' % (dmin, dmin * B_MAG * 1e9))
            log('threshold(b) | loops with a closer neighbour | loop pairs closer')
            rows = []
            for t, nlp, npr in near_stats(M, NEAR_THRESHOLDS_B):
                tag = '   <- 约等于 rann，开跑后第一步就可能被判为碰撞' if abs(t - 0.5) < 1e-9 else ''
                log('  %8.1f   |   %4d / %d                 |   %d%s' % (t, nlp, nl, npr, tag))
                rows.append({'threshold_b': t, 'loops_with_neighbour': nlp, 'pairs': npr})
            summary = {'closest_distance_b': dmin, 'near_stats': rows,
                       'loops_per_burgers_direction': counts.tolist()}
        except Exception as exc:  # 统计只是辅助信息，出错也不挡路
            warn('统计部分出错（构型文件已写出，不受影响）：%r' % (exc,))

        manifest = dict(size_um=SIZE_UM, size_min_um=SIZE_MIN_UM, size_max_um=SIZE_MAX_UM,
                        predicted_edges_um=[round(float(x), 5) for x in edges_um], seed=SEED, uniform=UNIFORM, crystal='fcc',
                        burgmag_m=B_MAG, cell_m=CELL_M, target_density_m2=RHO,
                        actual_density_m2=rho, num_loops=NUM_LOOPS, num_nodes=nnodes,
                        num_segments=nsegs, radius_min_b=RADIUS_MIN_B, radius_max_b=RADIUS_MAX_B, maxseg_b=MAXSEG,
                        minseg_b=MINSEG, warnings=warnings, summary=summary)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        (HERE / ('prismatic_%s_N%d_stats.txt' % (TAG, NUM_LOOPS))).write_text(
            '\n'.join(lines) + '\n', encoding='utf-8')
        print('Wrote %s\nNext: python run_simulation.py' % MANIFEST_PATH)
    finally:
        pyexadis.finalize()


if __name__ == '__main__':
    main()