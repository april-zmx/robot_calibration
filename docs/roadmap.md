# Repository Roadmap

## Purpose

这份 roadmap 描述的是当前仓库在“通用核心库 + 机器人专用 examples”边界下，接下来更值得做的事情。

目标不是把所有工作流都做成一个大而全的平台，而是让：

- `src/robot_calibration` 越来越像稳定、清晰、可复用的标定库
- `examples/` 越来越像清楚、可运行、可替换的机器人工作流集合

## Guiding Priorities

近阶段优先级如下：

1. 保持 `src` 的通用性，不把机器人专用格式和真机假设塞回核心库。
2. 继续提升 examples 的可运行性、可读性和验证覆盖。
3. 在不打破现有 runnable workflows 的前提下，收紧 API 和模块职责。
4. 优先做能提升实际标定链路质量的工作，而不是堆很多平行后端。

## Stage 1: Boundary And Documentation Cleanup

Goal:

- 让仓库边界一眼可读，不需要靠聊天记录猜结构。

Status:

- 已基本完成。

Completed direction:

- 根 README 只保留 quickstart 和索引。
- `examples/` 补了工作流索引和机器人专属 README。
- UR 参考脚本已经从核心包移到 `examples/reference_ur/`。
- CLI 现在只保留通用 demo，不再混机器人专用入口。

Remaining polish:

- 持续清理零散文档中的旧边界表述。
- 为未来新增机器人 example 约定统一模板。

## Stage 2: Stronger Core Workflow APIs

Goal:

- 让核心库更容易被脚本和上层应用复用，而不是只能靠若干自由函数拼接。

Possible directions:

- 继续统一 observation-building、solver-selection、reporting 这类共享逻辑。
- 收紧 `dynamics` 和 `trajectory` 的高层导出面。
- 提炼更稳定的 workflow result objects，减少脚本里对内部细节的依赖。

Non-goal:

- 不把具体机器人的“默认参数、默认路径、默认数据格式”拉回 `src`。

## Stage 3: Example Productization

Goal:

- 让 examples 更像“可复用模板”，而不是只能看一次的临时脚本。

Next improvements:

- 给新机器人 example 建立统一目录模板：
  - `README.md`
  - `common.py`
  - `identify_*.py` 或 `run_*.py`
  - 对应 smoke tests
- 统一 examples 的输出摘要格式，例如 `summary.json`、关键图、参数 CSV。
- 把 examples 的默认路径、帮助文本和运行成本调到更适合开发环境验证。

Why this matters:

- examples 是仓库对真实机器人工作流的主要承载面。
- 如果 example 入口清楚、参数稳定，核心库的复用价值会更高。

## Stage 4: Excitation Trajectory Workflow Maturity

Goal:

- 继续提升轨迹生成和优化链路的可用性。

Next improvements:

- 为轨迹生成补更稳定的导出格式和报告格式。
- 考虑增加通用 CLI 入口，覆盖“生成轨迹”这类不依赖特定机器人的操作。
- 扩展优化目标，例如更明确地区分：
  - 原始 observation matrix 条件数
  - base-projected observation matrix 条件数
  - 其他实验设计指标

Keep in mind:

- 真机执行、ROS2 启动、RViz 预览这些仍应优先放在 `examples/`。

## Stage 5: Real-Data Adapters And Reporting

Goal:

- 降低从“核心算法能跑”到“真实数据能落地”的距离。

Next improvements:

- 支持更多日志格式的 example-level adapters。
- 强化参数辨识后的报告输出：
  - measured vs predicted torque
  - residual summaries
  - parameter deltas
  - filtering diagnostics
- 对 reference workflows 增加更稳定的资产存在性检查和跳过策略。

Design rule:

- 只在多个机器人工作流都需要同一种抽象时，才把它提升进 `src`。
- 单一机器人专属的解析逻辑，继续留在 `examples/<robot>/`.

## Stage 6: Higher-Confidence Dynamics Workflows

Goal:

- 让动力学辨识链路更稳、更易解释。

Next improvements:

- 进一步统一 base-parameter identification 与 full-parameter reporting。
- 增强 physical consistency 相关约束和结果说明。
- 扩充针对真实数据的验证报告与回归样例。

Note:

- 这一层优先做“让现有路径更可靠”的事，而不是急着叠很多新求解器。

## What Is Intentionally Not Prioritized

当前不优先做：

- 把核心库做成包含大量 vendor-specific tooling 的平台
- 过早引入很多优化后端
- 把 ROS2 / 真机依赖深度耦合进 `src`
- 为了“抽象而抽象”做大范围重命名或搬家

## Suggested Working Order

实际推荐顺序：

1. 继续清理内部文档和 examples 模板
2. 收紧核心 workflow API 和共享 builder
3. 提升 trajectory/reporting 的通用入口
4. 为更多真实机器人数据补 example-level adapters
5. 再考虑是否有足够共性，值得把某些 example 逻辑提升回核心库
