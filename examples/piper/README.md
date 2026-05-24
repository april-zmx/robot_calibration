# Piper Examples

这组脚本把通用库能力串成一条 Piper 工作流：

1. 从 URDF 生成激励轨迹
2. 在 RViz 里预览轨迹
3. 通过 `piper_ros` 执行轨迹并记录数据
4. 用采集数据做动力学辨识

这些内容放在 `examples/`，因为它们依赖具体的 Piper URDF、ROS2 节点和采集数据格式，不属于通用库 API。

## 依赖

Piper 相关脚本通常还需要 AgileX URDF 仓库：

```bash
git clone https://github.com/agilexrobotics/agx_arm_urdf.git agx_arm_urdf
```

其中：

- 纯离线脚本
  - `piper_excitation_trajectory.py`
  - `piper_dynamics_cvxpy_identification.py`
- 需要 ROS2 / `piper_ros` 的脚本
  - `piper_rviz_visualization.py`
  - `run_piper_excitation_collection.py`

## 1. 生成激励轨迹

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

默认输出：

- `piper_excitation.npz`
- `piper_excitation_summary.json`
- `piper_excitation_plot.png`

仓库里还带了一份现成样例：

- `examples/piper/piper_excitation/`

## 2. RViz 预览

```bash
source /opt/ros/humble/setup.bash
python examples/piper/piper_rviz_visualization.py \
  --trajectory outputs/piper_excitation/piper_excitation.npz \
  --urdf agx_arm_urdf/piper/urdf/piper_description.urdf \
  --agx-root agx_arm_urdf
```

另开终端：

```bash
source /opt/ros/humble/setup.bash
rviz2
```

如果只是确认脚本入口是否正常，直接跑：

```bash
python examples/piper/piper_rviz_visualization.py --help
```

## 3. 真机执行与采集

先启动 `piper_ros`，再建议先 dry-run：

```bash
source /opt/ros/humble/setup.bash
python examples/piper/run_piper_excitation_collection.py \
  --trajectory outputs/piper_excitation/piper_excitation.npz \
  --output-dir outputs/piper_excitation_collection
```

确认工作空间安全后再真正执行：

```bash
source /opt/ros/humble/setup.bash
python examples/piper/run_piper_excitation_collection.py \
  --trajectory outputs/piper_excitation/piper_excitation.npz \
  --output-dir outputs/piper_excitation_collection \
  --execute
```

如果只是 smoke 验证入口：

```bash
python examples/piper/run_piper_excitation_collection.py --help
```

## 4. 动力学辨识

现在这个脚本默认就会读取仓库内置样例数据目录：

- `examples/piper/piper_excitation_20260521_115001/`

最简单的用法是直接跑：

```bash
python examples/piper/piper_dynamics_cvxpy_identification.py
```

脚本会默认：

- 用仓库内置样例数据
- 用 `agx_arm_urdf/piper/urdf/piper_description.urdf`
- 输出到 `outputs/piper_dynamics_identification`
- 使用 `--solver auto`
- 自动把样本数限制到 `240`，让 example 更容易在开发环境里跑通

如果要显式指定输入：

```bash
python examples/piper/piper_dynamics_cvxpy_identification.py \
  --data-dir examples/piper/piper_excitation_20260521_115001 \
  --urdf agx_arm_urdf/piper/urdf/piper_description.urdf \
  --output-dir outputs/piper_dynamics_identification \
  --solver auto
```

常用参数：

- `--solver auto`
  先试 `CLARABEL`，失败时回退到 `SCS`
- `--max-samples 240`
  等间隔降采样后的上限。设为 `0` 表示保留全部样本
- `--freeze-full-parameter-indices ...`
  把某些 full dynamic parameters 直接固定到 URDF nominal

输出包括：

- `summary.json`
- `piper_dynamics_parameters_cvxpy.csv`
- `piper_dynamics_parameter_comparison_cvxpy.csv`
- `piper_torque_prediction_cvxpy.csv`
- `piper_dynamics_identification_cvxpy.npz`
- 若干滤波与拟合图

## 备注

- Piper 相关脚本是机器人工作流示例，不是核心库稳定 API。
- 如果后面新增别的机器人整链路流程，建议继续按 `examples/<robot>/...` 的方式组织。
