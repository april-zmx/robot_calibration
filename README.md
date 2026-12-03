# robot_calibration

`robot_calibration` 是一个面向多关节机器人的 Python 标定仓库。

这个仓库现在按两层边界组织：

- `src/robot_calibration`：通用标定能力。这里放数据结构、滤波、运动学、动力学建模、参数辨识、激励轨迹优化等可复用模块。
- `examples/`：面向具体机器人、具体数据格式、具体工作流的脚本。这里可以放 UR、Piper、AgileX Nero 这类定制化流程，而不把机器人特例写回核心库。

## 快速开始

```bash
UV_CACHE_DIR=/tmp/uv-cache uv venv .venv
UV_CACHE_DIR=/tmp/uv-cache uv pip install -e ".[dev]"
source .venv/bin/activate
```

当前仓库默认把下面这些库视为必需依赖：

- `pinocchio`
- `cvxpy`
- `scipy`
- `pymoo`

安装完成后，先跑最小 smoke examples：

```bash
python examples/kinematics_2r.py
python examples/dynamics_ols.py
python -m robot_calibration.cli.main --help
```

## 仓库结构

- `src/robot_calibration`
  通用核心库。
- `examples`
  机器人定制脚本和端到端示例入口。索引见 [examples/README.md](examples/README.md)。
- `tests`
  核心库与 examples 的回归测试。
- `docs`
  设计说明、特性文档和补充分析。

## 常用入口

- 通用库 smoke examples
  - [examples/kinematics_2r.py](examples/kinematics_2r.py)
  - [examples/dynamics_ols.py](examples/dynamics_ols.py)
- 参考 UR 工作流
  - [examples/reference_ur/README.md](examples/reference_ur/README.md)
  - [examples/reference_ur/identify_ur_current.py](examples/reference_ur/identify_ur_current.py)
  - [examples/matlab_reference_consistency.py](examples/matlab_reference_consistency.py)
- Piper 工作流
  - [examples/piper/README.md](examples/piper/README.md)
  - [examples/piper/piper_excitation_trajectory.py](examples/piper/piper_excitation_trajectory.py)
  - [examples/piper/run_piper_excitation_collection.py](examples/piper/run_piper_excitation_collection.py)
  - [examples/piper/piper_dynamics_cvxpy_identification.py](examples/piper/piper_dynamics_cvxpy_identification.py)

- AgileX Nero 工作流（7-DOF + 夹爪 + D405）
  - [examples/nero/README.md](examples/nero/README.md)
  - [examples/nero/nero_excitation_trajectory.py](examples/nero/nero_excitation_trajectory.py)
  - [examples/nero/run_nero_excitation_collection.py](examples/nero/run_nero_excitation_collection.py)
  - [examples/nero/nero_dynamics_identification.py](examples/nero/nero_dynamics_identification.py)
  - [examples/nero/nero_sim2real_realtime.py](examples/nero/nero_sim2real_realtime.py)

## AgileX Nero 真机动力学辨识与外力估计成果展示

基于本仓库构建的 **工作台无碰撞激励轨迹 → ROS2 多速度真机采集 → 驱动增益与 J6 传动比标定 → WLS Physical SDP 物理一致性辨识 → MuJoCo 实时虚实对比与外力估计** 全流程，在实机 AgileX Nero 7-DOF 机械臂（搭载夹爪与 D405 相机）上取得了高精度物理模型辨识结果（参数与导出模型见 [examples/nero/results/](examples/nero/results/)）。

### 1. 真机独立验证集力矩预测精度

在未参与训练的独立真机验证轨迹（`rate_scale=0.8, amp_scale=1.0`）上，对比标称 URDF 与辨识后的 **WLS Physical SDP** 模型（已通过 `calibrate_nero_drive_gains(..., mode="grouped")` 修正 `pyAgxArm` 沿用 Piper 力矩系数导致的 1.43×–4.87× 偏差及 J6 `1.2048×` 速度传动比）：

| 模型 | 整体 RMSE (Nm) | 整体相对误差 | J1 Fit% | J2 Fit% | J3 Fit% | J4 Fit% | J5 Fit% | J6 Fit% | J7 Fit% |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal URDF（名义参数） | `0.6412` | `50.7%` | `2.2%` | `63.2%` | `16.3%` | `51.7%` | `12.2%` | `-15.8%` | `44.3%` |
| OLS（无约束最小二乘） | `1.4621` | `115.7%` | `-167.0%` | `-34.9%` | `70.4%` | `84.2%` | `66.8%` | `61.0%` | `87.2%` |
| **WLS Physical SDP（本方案）** | **`0.2678`** | **`21.2%`** | **`77.7%`** | **`76.8%`** | **`73.7%`** | **`84.1%`** | **`82.9%`** | **`62.8%`** | **`88.9%`** |

<p align="center">
  <img src="examples/nero/results/nero_torque_fit.png" alt="AgileX Nero 真机力矩拟合效果" width="88%" />
</p>

<p align="center">
  <img src="examples/nero/results/nero_rmse_comparison.png" alt="AgileX Nero 各关节 RMSE 对比" width="72%" />
</p>

### 2. 实时动力学残差外部接触力估计（真机按压 vs MuJoCo 3D 可视化）

利用辨识得到的物理一致模型，在 [nero_sim2real_realtime.py](examples/nero/nero_sim2real_realtime.py) 中实时计算关节外部残差力矩 $\tau_{\text{ext}} = \tau_{\text{id}} - \tau_{\text{real}}$（带零速静摩擦自适应死区），通过最远端活跃关节定位受力连杆并用阻尼雅可比反算 3D 作用力，直接在 MuJoCo 孪生视图中渲染**受力连杆高亮、3D 红色外力矢量箭头与 7 关节受力状态球**。

- 实机自由运动 5906 帧验证中误报率仅 **0.24%**（14 / 5906 帧）。
- 下方为真机人工按压不同连杆/末端夹爪（背景已做模糊脱敏处理）与 MuJoCo 实时外力可视化对齐拼接效果（完整同步视频见 [nero_external_force_demo.mp4](examples/nero/results/nero_external_force_demo.mp4)）：

<p align="center">
  <img src="examples/nero/results/nero_external_force_demo.gif" alt="AgileX Nero 真机按压 vs MuJoCo 实时外部接触力估计" width="85%" />
</p>

<p align="center">
  <img src="examples/nero/results/nero_external_force_showcase.png" alt="AgileX Nero 外力估计关键帧四联图" width="88%" />
</p>

## 开发与验证

跑完整测试：

```bash
python -m pytest -q
```

仓库重构时建议至少补跑这些 examples：

```bash
python examples/kinematics_2r.py
python examples/dynamics_ols.py
python examples/reference_ur/identify_ur_current.py /path/to/ur.csv --drive-gains ...
python examples/matlab_reference_consistency.py --output /tmp/matlab_reference_consistency.json
python examples/piper/piper_dynamics_cvxpy_identification.py
python examples/piper/piper_rviz_visualization.py --help
python examples/piper/run_piper_excitation_collection.py --help
```

## 说明

- 根 README 只保留仓库定位、安装和入口索引。
- 与某一台机器人强相关的使用说明，尽量放进对应 `examples/<robot>/README.md`。
- 如果某个脚本依赖外部资产仓库、ROS2 环境或真机链路，也放在对应 example 文档里说明，不把这些假设扩散到核心库文档。
