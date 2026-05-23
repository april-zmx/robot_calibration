# robot_calibration

`robot_calibration` 是一个面向多关节机器人的 Python 标定仓库，当前主要围绕以下流程提供工具和示例：

- 激励轨迹生成与优化
- 基于 URDF / Pinocchio 的动力学建模
- 动力学参数辨识与结果导出

仓库中常用目录：

- `src/robot_calibration`：核心算法与数据结构
- `examples`：可直接运行的示例脚本
- `docs`：补充说明文档

## 1. 仓库基本介绍

推荐先准备 Python 环境，再按 Piper 示例跑通整条链路：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv venv .venv
UV_CACHE_DIR=/tmp/uv-cache uv pip install -e ".[dev]"
UV_CACHE_DIR=/tmp/uv-cache uv pip install -e ".[pinocchio]"
UV_CACHE_DIR=/tmp/uv-cache uv pip install -e ".[cvxpy]"
source .venv/bin/activate
```

Piper 示例依赖 AgileX 的 URDF 仓库：

```bash
git clone https://github.com/agilexrobotics/agx_arm_urdf.git agx_arm_urdf
```

如果只做激励轨迹生成，`pinocchio` 是必要依赖；如果还要运行动力学参数辨识，额外安装 `cvxpy`。

## 2. 激励轨迹生成

运行下面的命令生成 Piper 激励轨迹：

```bash
python examples/piper/piper_excitation_trajectory.py \
  --urdf agx_arm_urdf/piper/urdf/piper_description.urdf \
  --duration 8.0 \
  --sample-count 240 \
  --n-harmonics 12 \
  --max-evaluations 1000 \
  --acceleration-limit 10.0 \
  --seed 1 \
  --output-dir outputs/piper_excitation \
  --no-motor-dynamics
```

默认会在 `outputs/piper_excitation` 下生成：

- `piper_excitation.npz`：轨迹数据
- `piper_excitation_summary.json`：优化摘要
- `piper_excitation_plot.png`：关节位置、速度、加速度曲线

结果文件格式说明：

- `piper_excitation.npz`
  - `time`：形状为 `(T,)` 的时间轴，单位为秒
  - `q`：形状为 `(n_joints, T)` 的关节位置轨迹，单位为弧度
  - `qd`：形状为 `(n_joints, T)` 的关节速度轨迹，单位为弧度每秒
  - `qdd`：形状为 `(n_joints, T)` 的关节加速度轨迹，单位为弧度每二次方秒
  - `sine_coefficients`：形状为 `(n_joints, n_harmonics)` 的 Fourier 正弦系数
  - `cosine_coefficients`：形状为 `(n_joints, n_harmonics)` 的 Fourier 余弦系数
  - `joint_names`：形状为 `(n_joints,)` 的关节名称数组
- `piper_excitation_summary.json`
  - 记录本次优化与导出的摘要信息，例如 `urdf`、`include_motor_dynamics`、`dynamics_variant`、`n_harmonics`、`max_evaluations`
  - 同时包含 `condition_number`、`objective_value`、`observation_rank`、`target_rank`
  - 以及 `sample_count`、`duration`、`max_abs_position`、`max_abs_velocity`、`max_abs_acceleration`
- `piper_excitation_plot.png`
  - 一张 3 行子图的轨迹图，分别对应 `q`、`qd`、`qdd`

仓库里也整理放了一份现成的 Piper 轨迹样本在 `examples/piper/piper_excitation/`，需要直接做后续演示时可以复用其中的 `piper_excitation.npz`。

## 3. 激励轨迹预览（可选）

先加载 ROS 2 环境，再发布轨迹并打开 `rviz2`：

```bash
source /opt/ros/humble/setup.bash
python3 examples/piper/piper_rviz_visualization.py \
  --trajectory outputs/piper_excitation/piper_excitation.npz \
  --urdf agx_arm_urdf/piper/urdf/piper_description.urdf \
  --agx-root agx_arm_urdf
```

另开一个终端运行：

```bash
source /opt/ros/humble/setup.bash
rviz2
```

这一步主要用于检查轨迹在 URDF 模型上的整体形态是否合理，不是真机采集的必选步骤。

## 4. 真机执行激励并采集数据

先启动与你当前环境匹配的 `piper_ros`，并确认脚本使用的命令/反馈 topic 已经连通。然后建议先做一次 dry-run，只检查轨迹和输出目录，不真正发命令：

```bash
source /opt/ros/humble/setup.bash
python examples/piper/run_piper_excitation_collection.py \
  --trajectory outputs/piper_excitation/piper_excitation.npz \
  --output-dir outputs/piper_excitation_collection
```

确认工作空间安全后，再加上 `--execute` 真正执行：

```bash
source /opt/ros/humble/setup.bash
python examples/piper/run_piper_excitation_collection.py \
  --trajectory outputs/piper_excitation/piper_excitation.npz \
  --output-dir outputs/piper_excitation_collection \
  --execute
```

脚本会在 `--output-dir` 下自动创建一个时间戳目录，例如 `outputs/piper_excitation_collection/piper_excitation_20260521_115001/`，其中至少包含：

- `piper_excitation_collection.npz`：后续辨识所需的主数据文件
- `metadata.json`：本次采集参数、topic、阶段定义等元数据
- `left_command.csv`：发给机械臂的命令流
- `left_feedback.csv`：机械臂反馈的关节位置、速度、effort
- `left_control_feedback.csv`：控制反馈流
- `left_status.csv`：状态流，若启用了状态订阅则会生成

如果你已经有采好的目录，例如当前整理好的样本 `examples/piper/piper_excitation_20260521_115001/`，可以直接跳到下一步做辨识。

## 5. 动力学参数辨识

Piper 的动力学参数辨识示例使用 `examples/piper/piper_dynamics_cvxpy_identification.py`。运行前需要准备采集数据目录，并确保其中包含 `piper_excitation_collection.npz`。

示例命令：

```bash
python examples/piper/piper_dynamics_cvxpy_identification.py \
  --data-dir outputs/piper_excitation_collection/piper_excitation_20260521_115001 \
  --urdf agx_arm_urdf/piper/urdf/piper_description.urdf \
  --output-dir outputs/piper_dynamics_identification \
  --solver CLARABEL
```

如果你当前保存的数据目录就在仓库根目录下，也可以直接这样运行：

```bash
python examples/piper/piper_dynamics_cvxpy_identification.py \
  --data-dir examples/piper/piper_excitation_20260521_115001 \
  --urdf agx_arm_urdf/piper/urdf/piper_description.urdf \
  --output-dir outputs/piper_dynamics_identification \
  --solver CLARABEL
```

如果某些 `full dynamic parameters` 因为机器人结构设计而难以辨识，可以用 `--freeze-full-parameter-indices` 把它们直接固定到 URDF nominal。例如冻结第 1 个关节参数块中的 `Ixx` 和 `Iyy`：

```bash
python examples/piper/piper_dynamics_cvxpy_identification.py \
  --data-dir examples/piper/piper_excitation_20260521_115001 \
  --urdf agx_arm_urdf/piper/urdf/piper_description.urdf \
  --output-dir outputs/piper_dynamics_identification \
  --solver CLARABEL \
  --freeze-full-parameter-indices 4 6
```

索引规则说明：

- `--freeze-full-parameter-indices` 接受的是一组离散的 `0-based` full 参数索引，不是区间，也不是左闭右开写法
- 每个关节对应一块 `10` 维参数，顺序固定为 `[m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]`
- 因此第 `k` 个关节（按 `1~6` 计数）的参数块起点是 `(k - 1) * 10`
- 例如：
  - `joint1` 的参数索引是 `0~9`
  - `joint2` 的参数索引是 `10~19`
  - `joint1` 的 `Ixx` 和 `Iyy` 分别是索引 `4` 和 `6`
  - 如果想冻结整个 `joint1` 参数块，可以传 `0 1 2 3 4 5 6 7 8 9`
- 这些被冻结的 full 参数会在 SDP 求解中被直接约束为 URDF nominal，`summary.json` 中也会记录本次使用的 `freeze_full_parameter_indices`

输入数据格式说明：

- `--data-dir` 目录下需要包含文件 `piper_excitation_collection.npz`
- 该 `.npz` 文件中的字段名需要与脚本保持一致，至少包括：
  - `left_feedback_time`：形状为 `(N,)` 的反馈时间戳，单位为秒
  - `left_feedback_position`：形状为 `(N, >=6)` 的关节位置，脚本实际使用前 6 列
  - `left_feedback_velocity`：形状为 `(N, >=6)` 的关节速度，脚本实际使用前 6 列
  - `left_feedback_effort`：形状为 `(N, >=6)` 的关节力矩/effort，脚本实际使用前 6 列
  - `left_command_time`：形状为 `(M,)` 的指令时间戳，单位为秒
  - `left_command_phase`：形状为 `(M,)` 的指令阶段标记
- 其中 `left_command_phase == 1` 的时间段会被当作激励轨迹有效区间，再结合 `--edge-trim-sec` 在首尾各裁掉一小段
- 辨识脚本会基于这些原始数据自动完成：
  - 截取有效时间窗
  - 对 `qd` 和 `tau` 做低通滤波
  - 通过 `qd` 数值微分得到 `qdd`
  - 构建动力学回归矩阵并进行 CVXPY 约束辨识

默认会输出：

- `summary.json`：辨识结果摘要
- `piper_dynamics_parameters_cvxpy.csv`：辨识后的动力学参数
- `piper_dynamics_parameter_comparison_cvxpy.csv`：URDF 参数与辨识参数对比
- `piper_torque_prediction_cvxpy.csv`：力矩预测结果
- `piper_velocity_filter_comparison.png`：关节速度滤波前后对比
- `piper_acceleration_filter_comparison.png`：关节加速度滤波前后对比
- `piper_torque_filter_comparison.png`：关节力矩滤波前后对比
- `piper_dynamics_identification_cvxpy.npz`：完整中间结果，包含 `qd_raw`、`qd_filtered`、`qdd_pre_filter`、`qdd_filtered`、`tau_raw`、`tau_filtered` 等中间数组

如果需要更详细的背景说明，可以继续参考：

- `docs/features.md`
- `docs/piper_excitation_notes.md`
