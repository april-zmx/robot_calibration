# Reference UR Examples

这组脚本用于复现和对照参考 UR10e 工作流。

它们属于 `examples/`，因为这里的输入数据格式、默认路径和对照资产都明显依赖特定机器人与历史参考仓库，不应该沉到 `src/robot_calibration` 里。

## 文件

- [common.py](common.py)
  读取 UR 风格 CSV，并提供与参考 notebook/MATLAB 对齐的预处理 helper。
- [identify_ur_current.py](identify_ur_current.py)
  用通用库 API 拼出一个 current-driven 动力学辨识脚本。
- [../matlab_reference_consistency.py](../matlab_reference_consistency.py)
  把 Python 结果与参考 notebook / MATLAB 结果做数值对照。

## `identify_ur_current.py`

最小 smoke 用法：

```bash
python examples/reference_ur/identify_ur_current.py \
  /path/to/ur_style.csv \
  --drive-gains 10,20,1,1,1,1 \
  --regressor acceleration-diagonal \
  --no-filter \
  --no-friction
```

更接近真实工作流的 Pinocchio 用法：

```bash
python examples/reference_ur/identify_ur_current.py \
  /path/to/ur_style.csv \
  --drive-gains 14.87,13.26,11.13,10.62,11.03,11.47 \
  --regressor pinocchio \
  --urdf /path/to/ur10e.urdf \
  --include-motor-dynamics \
  --method cvxpy \
  --physical-consistency
```

脚本会输出：

- torque residual RMSE
- 动力学参数估计值
- 可选 friction 参数
- observation matrix 形状

## `matlab_reference_consistency.py`

这个脚本默认对照外部参考仓库：

- `/home/april/robotics/dynamic_calibration/URe/urdf/ur10e.urdf`
- `/home/april/robotics/dynamic_calibration/dataset_ur10e/...`
- `/home/april/robotics/dynamic_calibration/trajectory_optmzn/...`

如果你的参考资产不在这些默认位置，可以手动传参覆盖。

典型用法：

```bash
python examples/matlab_reference_consistency.py \
  --output /tmp/matlab_reference_consistency.json
```

输出报告里会给出：

- `pi_base_urdf`
- `pi_base`
- `pi_full`
- `pi_frictions`
- 轨迹与条件数相关的对照指标

## 备注

- 这里的 helper 只服务于参考 UR 工作流，不代表核心库只支持 UR。
- 如果后面接入新的机器人 CSV 格式，建议按这个模式在 `examples/<robot>/` 里放解析和工作流脚本，而不是继续把机器人格式塞回 `src`。
