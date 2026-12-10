# 六个 FCC 棱柱位错环的 DDD 观察工程

本项目使用 Python `SimulateNetwork` 和独立 Network Snapshot Recorder，保存全局积分前、积分后、拓扑操作后的网络及步末原生构型。源代码位于 `config.py`、`generate_initial_network.py`、`geometry.py` 和 `run_simulation.py`。模拟数据默认写入本项目的 `results/`，已有目录拒绝覆盖。

## 参数及依据

| 项目 | 本工程 |
|---|---|
| 初始构型 | 全周期 3 µm 立方盒、六个 FCC 菱形棱柱环、边长 1.2–1.4 µm、种子 42、保留原脚本的网格加随机扰动 |
| FCC Cu | Burgers 矢量模长 2.55e-10 m，剪切模量 54.6e9 Pa，泊松比 0.324 |
| 加载 | `strain_rate`，1000 s⁻¹，方向 (0, 0, 1)，目标总应变 0.002 |
| 原生数值参数 | `a=1.0`、`rtol=0.25`、`rann=0.5`、`nextdt=1e-10 s`、`maxdt=1e-9 s` |
| 段长限制 | `maxseg=785.0980392156862 b`、`minseg=196.27450980392155 b`，沿用此前 1e12 脚本实际值 |
| 算力、迁移率 | `SUBCYCLING_MODEL`、`Ngrid=64`、`FCC_0`、`Medge=Mscrew=64103`、`vmax=4000` |
| 积分 | `Subcycling`、`rgroups=[0, 100, 600, 1600]` |
| 操作组 | `ForceBasedParallel` CrossSlip → `Retroactive` Collision → `TopologyParallel` → `LengthBased` Remesh |
| 输出 | `PRINT_FREQ=1`、`WRITE_FREQ=1`，记录器由钩子每步调用 |
| 初始间距验收 | 采用最小线到线距离至少 `2*rann=1 b`。仅用于初始几何检查。 |

数值继承自 `../test/run_simulation_1to1p5um_1e12.py` 和 `../test/generate_loops_1to1p5um_1e12.py`。段长阈值保留原物理模拟中的数值，不按新环尺寸重新求值。其余未显式设置的参数沿用现有 Python 模块默认值。官方对照 `../core/exadis/examples/22_fcc_Cu_15um_1e3/example_fcc_Cu_15um_1e3.py` 使用 15 µm 链状构型、`a=6`、`rtol=rann=10`、`maxseg=2000`、`minseg=300`，目标应变 0.01，以 Perf 驱动运行，CrossSlip 未启用，每 100 步写构型。本工程优先采用上一版六方向棱柱环工作中明确选定的动力学配置，再应用本次给定的几何、加载和输出要求。上一版使用 5 µm 盒、1.0–1.5 µm 边长、密度导出的环数和每十步输出。

## 初始几何

原生入口调用 `pyexadis_utils.generate_prismatic_config`。FCC 的 `radius` 对应菱形边长，盒长和边长均用物理长度除以 `B_MAG` 转成内部单位。官方插入函数存储给定方向的负号，因而按原始有向端点检查实际 Burgers 矢量。生成后折回初始节点坐标，验证有向闭环、四角形状、边长、滑移面、分段数和周期闭合。按实际段长求总线长和密度。环间距按连续菱形边计算有限线段最小距离，枚举所有可能改善距离上界的周期像。

[geometry_preview.json](geometry_preview.json) 保存本地运行官方 **NumPy 生成函数**得到的几何预览。预览用内存适配对象代替原生 Cell 和网络构造，未运行原生 DDD。预览得到 168 节点和 168 段，每边 7 段，总线长 30.74469687 µm，密度 1.13869248e12 m⁻²，最小间距 121.06422283 nm（环 1 与 3）。正式生成会从原生 `export_data()` 重新核验并写 `geometry.json`。验收失败会停止生成或运行，保留指定环数和尺寸。

## 电光云运行

使用已编译且与解释器匹配的 **CPU 版** `pyexadis`，Kokkos 使用 Serial 或 OpenMP。启动日志会打印默认执行空间，可核实实际是 CPU。Python 的 `initialize(device_id=...)` 不能把 GPU 构建切换成 CPU。将本目录与 `ddd_network_snapshot_recorder` 并列放置。如 OpenDiS 源码在其他目录，将 `EXADIS_ROOT` 指向该仓库根；本工程读取同一导入路径上的 Python 包装与原生扩展。

在本目录运行：

```bash
python -B generate_initial_network.py
python -B run_simulation.py
```

指定独立结果目录时可用生成脚本的 `--output-dir`，以及运行脚本的 `--initial` 和 `--output-dir`。正式模拟读取生成的 `initial_network.npz`，保留原始 tag 与数组行序。ParaDiS 格式的 `initial.data` 用于查看。默认路径：

```text
results/
  initial_network/
    initial_network.npz
    initial.data
    geometry.json
    simulation_config.json
  simulation_001/
    config.0.data
    config.<istep>.data
    network_snapshots/step_<九位istep>/
      network.npz
      metadata.json
      checks.csv
    network_snapshots/post_topology/step_<九位istep>.npz
    step_state.csv
    network_checks.csv
    stress_strain_dens.dat
    initial_geometry.json
    simulation_config.json
    completion.json
```

`PRINT_FREQ=1` 触发原生控制台状态和应力/应变/密度记录。`WRITE_FREQ=1` 在拓扑和宏观响应更新后写出 `config.<istep>.data`，另有初始 `config.0.data`。原生状态表的最后一列是墙钟时间，原生构型文件也没有模拟时间字段。本工程在 `step_end` 保存 `step_state.csv`，用统一的 `istep` 将原生文件、快照和实际模拟时间关联。原生表在步末写出阶段可能暂时落后一行，驱动退出时刷新。快照由公开的 `make_recording_driver()` 接入，不受这两个输出频率控制。结构检查失败时按记录器逻辑先保存异常对，再中止该步。

`completion.json` 先标记为不完整。捕获到的异常或中断会写明具体原因，并在已成功初始化的情况下调用 finalize。正常返回但应变未达到 0.002 也会报失败。进程若因强制终止或原生致命错误而无法运行 Python 清理代码，初始的不完整标记仍保留。

## 读取每步记录

在模拟环境或配置了记录器导入路径的分析环境：

```python
from snapshot_recorder import read_post_topology, read_step

frames, metadata, derived, periodic = read_step(
    "results/simulation_001/network_snapshots/step_000000001"
)
before = frames["before"].raw
after = frames["after"].raw
endpoints = derived["after"]["endpoint_tags"]
topology, topology_metadata, topology_derived = read_post_topology(
    "results/simulation_001/network_snapshots/post_topology/step_000000001.npz"
)
```

同一步的 `before` 和 `after` 用于观察积分运动。比较 `after` 与 `post_topology` 可观察整个拓扑操作组的净变化，包括最后一个时间步。`post_topology` 已完成拓扑操作，宏观响应尚未更新。段端点应使用各自快照的完整 tag 和原始方向。跨操作组时，同一 tag 可能被释放再复用。原生 ParaDiS 构型可查看末步几何，其文件编号不能用作跨步持久身份。记录器保留原始折回坐标，默认没有提供独立的连续位移上界，因此周期像可标为歧义。本工程不计算扫掠面、位移或 AE。

## 验证状态

本地已通过 Python 语法检查、本工程 5 项 unittest 和记录器原有 22 项 unittest。合成驱动测试验证了配对、独立路径和未达目标时的结束标记。本地原生 `pyexadis` 导入失败。正式初始网络写入、CPU 后端、真实 Subcycling、各拓扑模块的演化和达到 0.2% 应变均待云端验证。
