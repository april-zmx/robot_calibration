# robot_calibration

`robot_calibration` 是一个面向多关节机器人的 Python 标定仓库。

这个仓库现在按两层边界组织：

- `src/robot_calibration`：通用标定能力。这里放数据结构、滤波、运动学、动力学建模、参数辨识、激励轨迹优化等可复用模块。
- `examples/`：面向具体机器人、具体数据格式、具体工作流的脚本。这里可以放 UR、Piper 这类定制化流程，而不把机器人特例写回核心库。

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
