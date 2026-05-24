# Examples

`examples/` 目录只放两类内容：

- 通用能力的最小演示
- 某个具体机器人或具体数据格式的端到端脚本

核心原则是：`src/robot_calibration` 提供通用模块，`examples/` 负责把这些模块拼成机器人工作流。

## 通用示例

- [kinematics_2r.py](kinematics_2r.py)
  最小 2R 运动学标定示例。
- [dynamics_ols.py](dynamics_ols.py)
  最小 OLS 动力学辨识示例。

## 参考 UR 工作流

目录：[`reference_ur/`](reference_ur/)

- [reference_ur/README.md](reference_ur/README.md)
  说明参考资产、CSV 格式和脚本入口。
- [reference_ur/identify_ur_current.py](reference_ur/identify_ur_current.py)
  面向 UR 风格 CSV 的 current-driven 动力学辨识脚本。
- [matlab_reference_consistency.py](matlab_reference_consistency.py)
  对照 MATLAB / notebook 结果的一致性检查。

## Piper 工作流

目录：[`piper/`](piper/)

- [piper/README.md](piper/README.md)
  说明 Piper 激励、采集、辨识、RViz 预览的完整流程。
- [piper/piper_excitation_trajectory.py](piper/piper_excitation_trajectory.py)
  从 URDF 生成激励轨迹。
- [piper/piper_rviz_visualization.py](piper/piper_rviz_visualization.py)
  在 ROS2/RViz 中预览轨迹。
- [piper/run_piper_excitation_collection.py](piper/run_piper_excitation_collection.py)
  通过 `piper_ros` 执行轨迹并记录数据。
- [piper/piper_dynamics_cvxpy_identification.py](piper/piper_dynamics_cvxpy_identification.py)
  基于采集数据做约束动力学辨识。

## 参考材料

- [robot_dynamics.ipynb](robot_dynamics.ipynb)
  历史 notebook 参考，不作为核心库 API。
