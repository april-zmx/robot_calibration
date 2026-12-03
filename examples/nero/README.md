# AgileX Nero 动力学参数辨识与 MuJoCo 虚实对比工作流

本目录面向真实工作台上的 **AgileX Nero（7 轴）+ AGX 二指夹爪 + 腕部 RealSense D405 与支架** 提供完整闭环流程：

1. **MuJoCo 工作台建模与碰撞审计**（`workcell_config.py`, `nero_mujoco.py`）
   - 完整还原 `../table_robots` 中的现场障碍物（`base_link` 坐标系）：桌面、底座压块与后部走线、未清空桌面纸巾盒与竖立纸巾包、外置 D435i 立柱/三节悬臂/相机头/线缆环、周围沙发、床与床头板、床边箱体与墙面。
   - 使用 Pinocchio `buildReducedModel` 将夹爪锁定为闭合状态，与 MuJoCo 保持严格一致的 7 轴刚体动力学模型。
2. **无碰撞激励轨迹 & 独立验证轨迹生成**（`nero_excitation_trajectory.py`）
   - 默认优化一条辨识轨迹（`nero_excitation.npz`）和一条独立验证轨迹（`nero_validation.npz`），最小化**列归一化观测矩阵条件数**，同时施加关节限位、速度、加速度、名义力矩及 MuJoCo `mj_geomDistance` 环境/自碰撞安全距离硬约束。
   - 生成轨迹后按 200 Hz 稠密重采样审计，并渲染 MuJoCo 工作台多帧预览图。
3. **官方 ROS2 (`agx_arm_ros`) `/control/move_js` 播放与采集**（`run_nero_excitation_collection.py`）
   - 已核实 `pyAgxArm` 中 `move_js` 为 MIT 透传模式（无固件内部平滑/插值），适合激励轨迹播放，同时本脚本在软件侧严格执行余弦起步插值、逐帧步长限幅（`--max-step-rad`）、跟踪误差看门狗与断电无抱闸保护（异常/Ctrl+C 保持当前位置，绝不自动失能）。
   - 支持 `--rate-scale`、`--amp-scale`、`--cycles` 逐级放开速度与幅值。
4. **高物理匹配度动力学参数辨识**（`nero_dynamics_identification.py`）
   - 统一零相位 4 阶 Butterworth 滤波 + 均匀重采样 + 频域/中心差分求导。
   - Gautier-Khalil QR 基参数分解：显式输出可辨识基参数线性组合、不可辨识零空间参数、奇异值谱、共线诊断与 `%RSD` 可辨识度分级。
   - 两步异方差加权（WLS）+ STL 质心包围盒约束 + 4×4 伪惯性半正定（LMI）+ CAD 先验正则化凸 SDP，对比 OLS / 无正则 SDP / WLS 物理 SDP，并导出 `nero_identified.urdf` 与 `nero_identified_mujoco.xml`。
5. **MuJoCo 虚实对比验证与实时数字孪生监控**（`nero_sim2real_validation.py`, `nero_sim2real_realtime.py`）
   - 提供 3 个离线虚实对比验证例子（逆动力学力矩回放、闭环 PD 前向仿真、准静态重力补偿检查）及 1 个支持 ROS2 实时话题与离线回放的实时虚实对比器。

6. **MuJoCo 仿真参数辨识验收基准**（`nero_sim_parameter_acceptance.py`）
   - 在仿真中注入已知真实惯量/质心/摩擦及 `link7` `0.500 kg` 已知负载作为真值，定量验证基参数、关节摩擦（$F_c, F_v, b_0$）与末端负载质量/质心的参数级恢复精度并输出 PASS/FAIL 验收报告与对比图。

---

## 快速使用命令

### 1. 生成无碰撞激励轨迹与验证轨迹

```bash
.venv/bin/python examples/nero/nero_excitation_trajectory.py \
  --duration 12.0 \
  --n-harmonics 5 \
  --max-vel-rad-s 1.4 \
  --max-acc-rad-s2 4.0 \
  --env-margin 0.04 \
  --output-dir outputs/nero_excitation
```

输出文件：`nero_excitation.npz`、`nero_validation.npz`、各自 `*_summary.json`、`*_plot.png` 与 `*_mujoco_preview.png`。

### 2. 启动官方 `agx_arm_ros` 并采集真机数据（`move_js`）

终端 1 启动官方驱动（先激活 CAN：`can_nero`，1 Mbps）：

```bash
source /opt/ros/humble/setup.bash
source ~/robotics/agilex/agx_arm_ws/install/setup.bash
ros2 launch agx_arm_ctrl start_single_agx_arm.launch.py \
  can_port:=can_nero \
  arm_type:=nero \
  effector_type:=agx_gripper \
  pub_rate:=200 \
  speed_percent:=100
```

终端 2 先做 **dry-run 检查**（不发控制指令）：

```bash
source /opt/ros/humble/setup.bash
python3 examples/nero/run_nero_excitation_collection.py \
  --trajectory outputs/nero_excitation/nero_excitation.npz \
  --rate-scale 0.3 \
  --amp-scale 1.0 \
  --cycles 2
```

确认工作台与碰撞预览无误后，按 `--rate-scale 0.3 -> 0.5 -> 0.75 -> 1.0` 逐级真机执行（并可用同一命令加 `--trajectory outputs/nero_excitation/nero_validation.npz` 采集独立验证轨迹）：

```bash
source /opt/ros/humble/setup.bash
python3 examples/nero/run_nero_excitation_collection.py \
  --trajectory outputs/nero_excitation/nero_excitation.npz \
  --rate-scale 0.3 \
  --cycles 2 \
  --output-dir outputs/nero_excitation_collection \
  --execute
```

### 3. 动力学参数辨识

真机建议联合多组激励数据并使用 `--calibrate-drive-gains grouped`（自动标定真实电机力矩常数并修复 `pyAgxArm` 沿用 Piper 系数的尺度偏差及 `joint6` 连杆传动速度比）：

```bash
PYTHONPATH=src:. .venv/bin/python examples/nero/nero_dynamics_identification.py \
  --data-npz \
    outputs/nero_real_exc_r03_a05/<时间戳目录>/nero_excitation_collection.npz \
    outputs/nero_real_exc_r03_a10/<时间戳目录>/nero_excitation_collection.npz \
    outputs/nero_real_exc_r06_a10/<时间戳目录>/nero_excitation_collection.npz \
    outputs/nero_real_exc_r10_a10/<时间戳目录>/nero_excitation_collection.npz \
  --val-npz outputs/nero_real_val_r08_a10/<时间戳目录>/nero_excitation_collection.npz \
  --calibrate-drive-gains grouped \
  --vel-source position_diff \
  --cutoff-hz 5.0 \
  --edge-trim-sec 0.4 \
  --max-samples 450 \
  --friction-tanh-scale 0.01 \
  --prior-reg-sweep \
  --output-dir outputs/nero_real_id
```

主要产出：`nero_identified_params.json`、`nero_identified.urdf`、`nero_identified_mujoco.xml`、`nero_identifiability_report.json`、`nero_base_identifiability.csv`、`nero_parameter_comparison.csv` 及拟合/残差/频谱图。

### 4. MuJoCo 离线虚实对比验证（3 个验证例子）

```bash
.venv/bin/python examples/nero/nero_sim2real_validation.py \
  --params-json outputs/nero_dynamics_identification/nero_identified_params.json \
  --train-npz outputs/nero_excitation_collection/<时间戳目录>/nero_excitation_collection.npz \
  --val-npz outputs/nero_validation_collection/<时间戳目录>/nero_excitation_collection.npz \
  --output-dir outputs/nero_sim2real_validation
```

无真机时也可先用 `--generate-synthetic-demo` 生成带扰动的 MuJoCo 仿真采集数据进行全链路演练。

### 5. 实时 ROS2 ↔ MuJoCo 虚实对比与外力 3D 可视化监控

直接在 `--viewer` MuJoCo 3D 孪生视图中实时叠加受力连杆高亮、3D 外力矢量箭头、各关节残差力矩发光球与轴向力矩箭头，不在终端外额外弹出占用计算资源的 matplotlib 实时窗口：

真机实时运行（MuJoCo 3D 孪生 + 外力叠加）：

```bash
source /opt/ros/humble/setup.bash
source /home/april/robotics/agilex/agx_arm_ws/install/setup.bash
PYTHONPATH=src:.:$PYTHONPATH .venv/bin/python examples/nero/nero_sim2real_realtime.py \
  --params-json outputs/nero_real_id/nero_identified_params.json \
  --source ros2 \
  --tare-samples 40 \
  --threshold-scale 1.0 \
  --viewer
```

说明：
- `--tare-samples 40`：启动时用前 40 帧静止采样扣除零偏残差；
- `--threshold-scale`：外力触发死区阈值缩放系数（默认 `1.0`，已内置低速静摩擦带自适应补偿，减小误触发）；
- `--viewer` 画面中各关节球颜色随 $|\tau_{\text{ext},i}| / \text{threshold}_i$ 由绿 → 黄 → 红渐变，超过阈值时额外绘制紫色关节轴向受力指示与红色 3D 外力箭头。

离线按实时节奏回放真实采集数据：

```bash
PYTHONPATH=src:. .venv/bin/python examples/nero/nero_sim2real_realtime.py \
  --params-json outputs/nero_real_id/nero_identified_params.json \
  --source replay \
  --npz outputs/nero_real_val_r08_a10/<时间戳目录>/nero_excitation_collection.npz \
  --viewer
```

不连真机先验证 3D 外力渲染效果（`--source demo-force`，自动注入小臂 `link4` 与末端 `link7` 推力，并输出静态三视图 `demo_force_overlay_preview.png`）：

```bash
PYTHONPATH=src:. .venv/bin/python examples/nero/nero_sim2real_realtime.py \
  --params-json outputs/nero_real_id/nero_identified_params.json \
  --source demo-force \
  --viewer
```

### 6. MuJoCo 仿真参数辨识验收基准（真机前参数恢复精度自证）

在连接真机前，可运行三组带已知真值的 MuJoCo 仿真验收实验（Case 1 无噪理想基准、Case 2 含传感噪声+200 Hz 闭环仿真整臂参数恢复、Case 3 `link7` 已知 `0.500 kg` 负载质量/质心恢复），直接检验目标参数本身的恢复误差与物理一致性：

```bash
PYTHONPATH=src:. .venv/bin/python examples/nero/nero_sim_parameter_acceptance.py \
  --output-dir outputs/nero_sim_acceptance
```

主要产出：`acceptance_report.json`、`case1_oracle_base_params.csv`、`case2_noisy_base_params.csv`、`case2_noisy_friction_params.csv`、`case3_payload_recovery.csv` 以及 `nero_sim_acceptance_base_params.png`、`nero_sim_acceptance_friction.png`、`nero_sim_acceptance_payload.png`。
