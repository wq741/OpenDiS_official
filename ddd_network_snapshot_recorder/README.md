# ExaDiS 双时刻网络快照记录器

本工程为 Python `SimulateNetwork` 的每个全局步保存积分前、积分后和拓扑操作后三份网络快照。在积分后、拓扑操作前验证积分区间的结构不变量。结构检查失败时先保存证据，再抛出 `SnapshotInvariantError`。仅滑移面法向变化会单独记录，仍可通过结构检查。

## 工程结构

- `snapshot_recorder/network_snapshot.py` 保存原始数组和派生索引。
- `snapshot_recorder/snapshot_comparator.py` 检查节点和有向位错段。
- `snapshot_recorder/periodic_image.py` 在有可靠上界时判断周期像和四端点一致性。
- `snapshot_recorder/snapshot_writer.py` 写入并读取独立的每步数据包。
- `snapshot_recorder/recorder.py` 管理步号配对和 Python 驱动钩子。
- `tests/` 提供合成数据、周期像和模拟驱动接口测试。
- `examples/exadis_hookup.py` 提供接入现有模拟参数的入口。

## 测试

在本目录使用 Python 3.10 或以上及已安装的 NumPy。

```powershell
python -B -m unittest discover -s tests -v
```

本仓库 Windows 环境可用已有虚拟环境。

```powershell
& ../edge_dislocation_validation/.venv/Scripts/python.exe -B -m unittest discover -s tests -v
```

单元测试以合成网络和模拟驱动验证调用顺序、异常阻断及末步文件。另有一个单步原生小环测试，只有能导入 `pyexadis` 时才执行。

## 电光云接入

让云端 Python 能导入本目录和与模拟匹配的原生 `pyexadis`。确认原脚本使用 `pyexadis_base.SimulateNetwork`，其积分器是 `TimeIntegration`。用下面的构造替换原驱动的实例化，原力、迁移率、积分器、碰撞和其他参数继续原样传入。

```python
from snapshot_recorder import SnapshotRecorder, SnapshotWriter, make_recording_driver

recorder = SnapshotRecorder(SnapshotWriter("results/run_001"))
Driver = make_recording_driver()
sim = Driver(snapshot_recorder=recorder, **existing_simulation_kwargs)
sim.run(N, state)
```

`existing_simulation_kwargs` 是原脚本传给 `SimulateNetwork` 的参数字典。用新的结果目录运行，已有步号目录会被拒绝覆盖。`SimulateNetworkPerf` 的 C++ 时间步不经过这些 Python 钩子。若已有记录器处理同一钩子，将它安排在本记录器的结构核验之后，再接收位移数据。

首次接入时先在现有小网络上运行少量步，核对三帧的 `istep`、实际步长和检查结果。

## 文件格式

每个步号目录如 `results/run_001/step_000000001/` 可以独立读取。一对数据先写入临时目录，完整写入后发布。未配对或步号错配的调用直接报错，避免形成混合步号的数据包。

| 文件 | 内容 |
|---|---|
| `network.npz` | 两帧 `export_data()` 的 `cell`、`nodes`、`segs` 内的原始数组及可保存的额外字段。也保存派生的完整端点 tag、原始段行号和盒矢量长度。 |
| `metadata.json` | 格式版本、两个阶段的状态、NPZ 键映射、步长、周期像策略、异常和法向变化。 |
| `checks.csv` | 步号、严重级别、检查类型和 JSON 详情，包括结构检查总结果、异常、法向变化和周期状态计数。 |

```python
from snapshot_recorder import read_step

snapshots, metadata, derived, periodic = read_step("results/run_001/step_000000001")
old = snapshots["before"].raw
new = snapshots["after"].raw
tags_of_endpoints = derived["after"]["endpoint_tags"]
```

- 原始节点域为 `tags[N,2]`、`positions[N,3]`、`constraints[N,1]`。段域为 `nodeids[M,2]`、`burgers[M,3]`、`planes[M,3]`。完整端点 tag 形状为 `[M,2,2]`，由各帧自己的 `tags[nodeids]` 得到，保留有向端点顺序。派生盒尺寸是 `cell.h` 三列的范数，倾斜胞元的完整几何以 `h` 和 `origin` 为准。失败的数据包若无法生成某个派生量，仍保存原始数组。
- 阶段状态直接使用 `state["istep"]`、`state["strain"]` 和当时的 `state["time"]`、`state["dt"]`。首步尚无 `time` 时沿用原驱动的零值约定。积分前的 `dt` 可能来自上一步或缺失。本步实际步长在包级 `accepted_dt` 中取积分后值。积分后应变仍是本步宏观响应更新前的状态。积分器来自 `self.timeint.integrator_type`。
- `step_post_integrate` 含原生积分后的滑移面处理。采样仅含全局步端点，省略 RKF 中间试算位置、被拒绝的试算和各组内部的接受子步位置。未来的原生采样可以写独立的子步记录，以 `istep`、组号和局部时间关联这些全局步数据包。

## 拓扑操作后的快照

原生拓扑方法正常返回即写出 `results/run_001/post_topology/step_000000001.npz`，包括最后一步和全部拓扑模块禁用的时间步。原双帧目录和 `read_step()` 继续适用于旧数据。若积分检查失败，或拓扑操作本身未完成，则该步没有拓扑操作后文件。

```python
from snapshot_recorder import read_post_topology

snapshot, manifest, derived = read_post_topology(
    "results/run_001/post_topology/step_000000001.npz"
)
```

新 NPZ 内的 `metadata_json` 使用与双帧包相同的原始及派生数组映射。`snapshot.metadata` 含 `phase="post_topology"`、`istep`、`time` 和已接受的全局 `dt`。`response_updated=false` 表示记录点位于 `step_update_response` 前，保存的应变仍是当时的状态值。`manifest["validation_errors"]` 只报告该帧自身的结构问题。合法的节点增删与段重接可以出现在这帧中。

可以直接比较同一步的 `post_integrate` 和 `post_topology`，观察整组拓扑操作的净变化。比较时使用各帧自己的原始有向端点和完整 tag。跨拓扑操作或跨步的相同 tag 可能来自编号复用，不能单独证明节点身份延续。

## 周期坐标和后续扫掠面

折回坐标、晶胞矩阵、原点和周期标志始终来自原始快照。周期方向默认没有可独立证明的运动上界，因此默认将周期像标记为 `ambiguous_no_bound`。若研究工况已有独立依据，可显式提供 `motion_bound` 和 `segment_bound`，分别表示端点步内净位移和同一段端点差在晶胞分数坐标各轴的绝对上界。支持标量或长度为三的序列，仅对周期轴应用。上界应来自物理或数值约束，不能从同一对折回坐标反推。

解析器检查在上界内是否存在唯一的整数晶格平移，并检查四端点的一致性。半周期、多个候选、上界冲突、胞元变化或四端点不一致会给出 `ambiguous_*` 状态。歧义坐标用 NaN，位移数组中的零占位不能解释为已选定的平移。启用可靠上界后，`after_lattice_shifts` 保存整数向量 `k`，连续坐标为原始坐标加 `h @ k`。有解时的段四角点顺序为旧起点、旧终点、新起点、新终点，另有同顺序的晶格平移。

后续构造扫掠面时，只消费通过结构检查且周期像已解析的积分对。按同一段的方向和 Burgers 矢量读取四角点，再选定面参数化。端点之间的插值是几何近似，无法代表所有 Subcycling 内部运动。本工程不计算扫掠面积、Lazar 位移或 AE。
