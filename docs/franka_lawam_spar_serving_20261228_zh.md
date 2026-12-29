# Franka 真机推理服务设计 · LaWAM 与 SPAR

2026-12-28 · 设计提案。服务端和客户端已在本地实现。实际启动参数、与提案的区别和使用限制见[运行说明](franka_real_serving.md)，验证范围见[无机器人记录](../experiment_records/2026-12-28_franka_lawam_spar_serving/README.md)。

## 1. 推荐架构

**两个独立推理服务，共用 OpenPI 的 WebSocket + MessagePack 传输。客户端按执行方式分流，在每个 10 Hz 控制拍汇合。** 操作员仍在同一个工作台选模型、填地址、输入任务、启停、接管和查看录像。模型服务不持有机器人连接。

| 分工 | π0.5 / LaWAM | SPAR |
|---|---|---|
| 服务端 | 给定当前观测，预测未来多拍的名义增量 | 维护多轮上下文，每轮给一个名义目标和夹爪事件 |
| 请求时机 | 消费队列，按剩余拍数触发下一块 | 上一路点到位、夹爪稳定后重新观测 |
| 客户端 | 原有动作队列，可选 TTC 延迟补偿 | 新增路点执行器，逐拍插值、提交、检查到位 |
| 汇合点 | 每拍一个物理 Action7，可附六向容差 | 同一接口。路点本身禁止直接入动作队列 |

保留 [franka_control 的控制线程](../../franka_control/src/data_collection/key_control.py)、[规划入口](../../franka_control/src/planning/action_planner.py)、IPOPT、夹爪驱动、C++ 实时后端与 [RolloutArchive](../../franka_control/src/data_collection/rollout_archive.py)。网络、图像预处理和模型生成均在控制回调之外。1 kHz 控制和机器人约束由本地后端负责，参见 [FCI 架构](https://frankarobotics.github.io/docs/overview.html) 和 [机器人控制条件](https://frankarobotics.github.io/docs/robot_specifications.html)。

### 版本依据

- [LaWAM 上游](https://github.com/RLinf/LaWAM) 与本地均为 `3e8df57`。使用本项目 [双 Token 策略](../examples/lawam_tasktol/policy.py) 和 [TTC v1](../examples/lawam_tasktol/ttc.py)。[上游 WebSocket](../../LaWAM/deployment/model_server/tools/websocket_policy_server.py) 把预测包在 `data` 下，真机客户端读取顶层 `actions`。
- [SPAR 上游](https://github.com/manyuan97/spar) 核对到 `2a12a9b`，本地为 `5739060`。[通用提示词](https://github.com/manyuan97/spar/blob/main/spar/protocol/prompt.py) 以当前量为基准。项目 [Panda V6 模板](../analysis/2026-12-24_spar_panda16_v6_tol800/runner/code/episode_format.py) 以**上一个名义路点**为基准，另含六向容差。按权重绑定模板、分词器、状态字段、图像处理和历史策略，禁止互换。
- 真机客户端基于 `franka_control c5247ee`。冻结的实验脚本只用于对照。把部署需要的代码抽到正式模块，保留原实验及 SHA。

## 2. 先修握手，再接模型

[当前客户端](../../franka_control/src/client/openpi_protocol.py) 根据 `tasktol_sampling.version == 1` 或 `pi05_tasktol_real_*` 判断单位。[请求线程](../../franka_control/src/data_collection/policy_inference.py) 对未命中的服务把前六维乘以 0.01。LaWAM 当前只声明可选 TTC，直接接入会把 10 mm 变成 0.1 mm。`tasktol_sampling` 还涉及噪声注入，不能借它声明单位。

沿用服务端先发送 metadata 的顺序。新增顶层 `franka`，下表为提议字段。旧 π0.5 保持原解析路径。

| 字段 | LaWAM | SPAR |
|---|---|---|
| `franka.version / model / execution` | `1 / lawam / delta_chunk` | `1 / spar / nominal_waypoint` |
| `franka.frame / control_hz` | `panda_base / 10` | `panda_base / 10` |
| `franka.motion` | `delta_m_left_rotvec_rad` | `absolute_nominal_m_R33` |
| `franka.gripper` | `positive_close_else_open` | `open_close_hold` |
| `franka.observation` | `real224_rgb_state7` | `panda512x384_rgb_measured_nominal` |
| `franka.tolerance` | `none` 或 `phase_bounds6_rad` | V6 为 `phase_bounds6_rad` |
| `franka.horizon` | 8 | 省略 |
| 顶层 `ttc` | 仅支持的权重声明 TTC v1 | 省略 |

实际握手另带 checkpoint、预处理、训练数据版本及对应摘要，SPAR 带 `prompt_schema`、图像数和上下文上限。校验基座、TCP 定义和相机顺序。现场限值由客户端配置决定。新服务首个请求必须回显 `franka.version` 和 `execution`，老客户端误连会在出动作前被拒绝。新客户端选择 LaWAM 或 SPAR 时缺少声明、字段未知、任务模式不匹配均停止。仅旧服务配置允许兼容分支。

- 请求保留 `prompt`、`observation/image`、`observation/wrist_image`，图像为主、腕顺序的 HWC RGB uint8。附 `episode_id / generation / request_id / obs_id`，响应原样回显。客户端用本机单调时钟判断观测年龄、双相机时差和截止时间。异步线程只读控制线程冻结的状态快照，避免拼出不同时刻的参考和实测值。
- 容差按 `[Rx−, Rx+, Ry−, Ry+, Rz−, Rz+]`，各项为非负 rad，任务约定上限 π/6，APP ZXY、EXEC XYZ。抓取、释放强制严格。分别校验模型能力与用户的 `none / task / model`。任务预设由本地提供，不依赖模型返回容差。要求模型容差却缺字段时拒绝执行。保留旧 π0.5 的历史行为。
- 服务只绑定回环或受控内网。远程推理使用认证加密通道。限制帧大小、数组类型和并发，每台机器人只允许一个活动控制会话。错误只回错误码与请求 ID，禁止将运行栈、凭据或内部路径发给客户端。

## 3. LaWAM 服务

建议入口 `openpi/examples/lawam_tasktol/serve_real.py`。在 LaWAM 的 PyTorch 环境启动独立进程，使用 [OpenPI WebSocket 服务](../src/openpi/serving/websocket_policy_server.py) 的线协议。可复用其策略包装方式，加载器与 JAX 训练配置分开。保留现有 [π0.5 入口](../scripts/serve_policy.py)。

1. 首选基于 [1228 真机 LeRobot](../experiment_records/2026-12-28_tasktol_real19_datasets/README.md) 的训练与推理配方。复用客户端 224×224 等比补边双图，训练与服务共用一次 224→256 变换及相同插值。若改用原视频直出 256，须另建图像版本。现有 Panda 仿真配方从视频直接缩到 256，两种输入需分开验收。
2. 组装 `primary_image=[main], wrist_image=[wrist], lang=prompt, state=state7[None], action_hz=10`。state7 为实测位置、基座系旋转向量、半开度。沿用当前配方时 `embodiment_id=25`，`use_state=false`，最终读权重配置。未来图像仅用于训练。
3. 按权重区分 Action7 和双 Token。后者走 `load_policy` 和 `predict(policy, example, stats=real_stats)`，显式注入随权重发布的真机 q01/q99，防止默认回读 Panda 仿真统计。仅反归一化运动六维，夹爪保留原通道。头部、父权重、统计或预处理不匹配时启动失败。旧 Action7 可做离线连通测试。
4. 顶层返回 `actions[8,7]`，双 Token 再带 `rotation_tolerance[8,6]`。两者均为物理量。若收到 `_ttc`，另返回 `ttc.blocks` 中两组原始归一化值，保持已承诺前缀逐元素相等。服务器仅推理，客户端切块一次。

**建议先验证 H=8、每 5 拍请求一次、d=2。** 首块 d=0。执行旧块 0…4 后发请求，旧块 5、6 作前缀并继续执行，切换时从新块 2 开始。需满足 `d ≤ min(max_delay, 5, H−5)`。未训练延迟补偿的权重仅普通分块。若承诺动作被拒绝或实质限幅，作废相关前缀与在途响应，基于新观测从 d=0 重启。尾部耗尽时保持已接受参考，禁止重复最后一个增量或追赶补发。

## 4. SPAR 服务与客户端

### 4.1 模型侧只交付一个有起点的目标

建议入口 `openpi/examples/spar_tasktol/serve_real.py`。对外沿用同样的二进制 WebSocket。首版在服务所在主机内通过适配器复用 [V6 异步 vLLM](../analysis/2026-12-24_spar_panda16_v6_tol800/runner/code/inference/serve_async.py) 的 `/action`、`/close` 与历史缓存。客户端无需安装 vLLM、SPAR、MuJoCo 或处理模型文本。

- 从 [相机缓存](../../franka_control/src/devices/camera_cache.py) 取原生 640×480 主、腕 RGB，按真机训练约定分别缩到 512×384。绕开 `get_observation()` 的 224 补边，禁止反向放大。网络每轮只上传当前两张图。
- 客户端发送 `turn_index`、`anchor_id`、全精度名义 `p0,R0`、实测 `p,R`、全开度和上一条已接受夹爪命令。服务按 [panda_state.py](../analysis/2026-12-24_spar_panda16_v6_tol800/runner/code/panda_state.py) 构造 `ee_cm, width_cm, closed_cmd, nominal_cm, nominal_R6, ee_minus_nominal_rotvec_rad`。R6 按前两列依次展开，误差为 `Log(R R0ᵀ)`。真机 [state8](../../franka_control/src/control/franka_env.py) 双指为正负半宽，全开度取 `abs(s[6])+abs(s[7])`。例如 ±0.03 m 对应 6 cm。
- 服务严格校验唯一的动作对象、键名、数值类型、有限性和范围。沿用 [V6 路点解码](../analysis/2026-12-24_spar_panda16_v6_tol800/runner/code/waypoint.py)。`p1 = p0 + Δxyz_cm / 100`。对固定轴 RPY 做 `R1 = Rz(yaw1) Ry(pitch1) Rx(roll1)`，其中 `rpy1 = matrix_to_rpy(R0) + Δrpy`。零转角严格复制 R0。计算使用未舍入的快照，避免反复积分量化状态。夹爪 width 正开、负关、零保持上个命令。
- 响应携带 `turn_index, anchor_id, waypoint_id` 和 `waypoint = {position_m[3], rotation_matrix[3,3], gripper_event, rotation_tolerance_rad[6]}`，无 `actions`。客户端复核起点、旋转矩阵、位移、相对转角、目标及路径的工作空间和任务约束，再决定接收。只使用目标值，不接受远端指定的关节轨迹、速度上限或控制时长。

### 4.2 客户端逐拍执行

添加独立 `WaypointExecutor`。网络线程只投递待验收目标。控制线程持有唯一的路点进度，在 [现有提交路径](../../franka_control/src/data_collection/key_control.py) 每拍最多提交一次。第一版选 IPOPT，即使关闭容差也保留明确的名义位姿与已接受姿态。

在 `ClosedLoopInference` 中保留连接、代次、归档和取消逻辑。将当前 `pop_action()` 的队列调度提取为 `ChunkExecutor`，与 `WaypointExecutor` 共用三个操作。前者可依据队列预取，后者在等待到位时即使队列为空也不发请求。

| 操作 | 责任 |
|---|---|
| `needs_observation(snapshot)` | 由执行器决定本拍是否发请求，保留单个在途请求限制 |
| `next_command(snapshot)` | 返回待提交的 Action7、容差和来源编号，或保持当前参考。此时不提交路点进度 |
| `on_submit(result)` | 依据规划器回执提交进度或转入失败。SPAR 任何一拍失败即中断路点，不沿用稠密队列的连续失败计数 |

在 [工作台](../../franka_control/src/static/teleop/app.js) 显示当前模式、路点编号、插值进度、跟踪误差、夹爪完成状态和等待原因。保留独立的暂停和人工接管入口。

| 状态 | 行为与推进条件 |
|---|---|
| 观测与等待 | 固化名义参考，采双图和实测状态，仅允许一条在途请求。等待时保持已接受参考，继续检查接管与心跳 |
| 验收 | 校验代次、时效、起点、目标、夹爪事件和规划预算。拒绝过大路点，禁止截短后当成原目标执行完成 |
| 移动 | 从当前路点按下式生成一拍增量，经本地限值与 IPOPT。仅在可行且成功提交时推进插值索引。夹爪事件在首个可行拍生效，后续保持 |
| 到位等待 | 保持末端目标，检查跟踪、速度、夹爪完成和反馈稳定性，超时转失败。没有新运动时不重复提交末拍增量 |
| 确认 | 到位后发送确认并取下一轮新观测。完成、接管、失败、超时均关闭本轮会话 |

设 `s(u)=3u²−2u³`，`aᵢ=s(i/N)−s((i−1)/N)`，`ω=Log(R1 R0ᵀ)`。每拍交给现有规划器

```text
[aᵢ (p1−p0), aᵢ ω, +1 闭合或 −1 张开]
```

现有规划器按基座系左乘旋转。按最大 `aᵢ` 和现场速度、加速度、关节及跟踪约束选 N。V6 仿真参考为有运动至少 3 拍、夹爪切换至少 10 拍、每拍范数至多 15 mm 和 π/40 rad。仅用这些数值做离线对齐，真机需按实际配置重新校准。每拍核对规划器名义位姿与预期插值点，防止 [逐分量限幅](../../franka_control/src/utils/control.py) 后仍推进原轨迹。

例如一个纯平移 6 cm、夹爪保持的路点，按 V6 仿真步长上限，三次插值需要 6 拍，各约 4.44、11.11、14.44、14.44、11.11、4.44 mm。若按 π0.5 每 5 拍换块，最后 4.44 mm 会丢失，且下一张图取自运动途中。路点执行器等第 6 拍提交且反馈稳定后才发下一次请求。

**到位要区分三个姿态。** 名义姿态决定下个增量原点。已接受姿态取 `action_planner.accepted_rotation`。实测姿态用于检查跟踪。容差开启后按已接受姿态检查转角，位置仍对名义目标。同步检查平移及角速度、`gripper_command_complete` 和开度稳定。夹持物体时不要求开度归零。仿真参考阈值为 3 mm、0.02 rad、30 mm/s、0.15 rad/s，最多附加 10 拍。真机要用静止噪声与跟踪数据设连续稳定窗口，超时后禁止自动发下一路点。

### 4.3 会话一致性

适配器按连接隔离历史，保存原始模型回合供下一轮使用。首轮带任务，后续仅在客户端确认上一 `waypoint_id` 已到位后，将上一轮生成结果作为 `prev_assistant_text` 交给内层服务。确认可并入下轮请求。保持 V6 完整历史，启动时核对词元与图像预算，超出上限则明确停止。历史压缩需新版本验证。

重复请求以会话、轮号、请求 ID 和输入摘要去重，同一目标只执行一次。V6 内层在生成前已更新会话，内层超时或格式失败时关闭会话并作废剩余状态，禁止盲重发。客户端暂停、复位、掉线、人工接管或任何路点拍不可行时，取消该代次，丢弃未执行目标，执行本地停控或保持流程。断线清理用连接关闭回调和超时回收兜底。新会话从新快照开始。

V6 动作结构没有任务成功标志。到位只说明这一段结束。首版由操作员结束回合，并设置最大时长、总拍数、轮数与连续空路点上限。超预算单列为中断，避免无限等待或把零增量误判为成功。

## 5. 阶段与训练数据

- **容差只处理一次。** 真机当前 `source=model` 关闭预测平滑，V6 仿真使用分阶段 EMA，α=0.25。新增显式配置，在本地每个有效控制拍更新一次，跨阶段重置，严格阶段优先。LaWAM 逐拍读边界，SPAR 在路点内保持同一原始边界。等待网络时冻结，不将 EMA 结果写入 TTC。首次验收先关容差。
- **隔离名义参考。** 现有 [clear_tolerance_offsets](../../franka_control/src/planning/ipopt/planner.py) 会把名义旋转重设到已接受旋转。SPAR 单子任务配置在阶段切换时只更新阶段和释放状态，保持名义积分连续。末次松爪后按 [V6 松爪修复](../experiment_records/2026-12-24_spar_panda16_v6_tol800/RELEASE_FIX.md) 保留 release，避免误切到新接近阶段。禁止在路点中途静默改变积分起点。
- **长任务另行放行。** 使用任务 ID 与已确认的夹爪事件确定子任务边界，不能仅靠提示词区分 19 项任务。1228 回放在衔接时保持偏移 0.3 s，目标总恢复窗口约 3 s。[离线恢复](../../franka_control/src/data_collection/panda_replay.py) 需要知道后续整段轨迹。在线版应单独保存原始名义路径和恢复后的实时参考，按可用角度预算逐拍恢复，避免重复补偿。若下一次抓取前未完成则停止。先验证单子任务，再单独验收三个长任务。
- **真机权重单独发布。** [LaWAM 双 Token TTC 验证](../experiment_records/2026-12-28_panda_lawam_dual_ttc/README.md) 覆盖小模型协议，[SPAR V6 第 600 步](../experiment_records/2026-12-24_spar_panda16_v6_tol800/README.md) 来自 Panda16 仿真。二者可作接口对照。正式闭环需有匹配真机观测、动作、容差和模板的权重与验收记录。
- **数据共源、监督分开。** 若采用 20% 替换，按原任务和回合配对成 304 名义 + 76 容差实录，避免把 76 条动作重复计入。LaWAM 用 10 Hz 原始名义动作和 1228 边界。SPAR 从原始双路视频和名义路径一次切分，保留末帧、夹爪事件和子任务边界，按决策时刻配对实测状态、实时参考、图像和对应容差。验证接续参考与目标差分能还原预期路径。长任务若改变参考定义，升级模板版本并同步训练与推理。

## 6. 部署与验收顺序

| 阶段 | 落地位置 | 通过条件 |
|---|---|---|
| 1. 协议 | `franka_control/src/client/openpi_protocol.py`、`data_collection/policy_inference.py`、工作台 | 原 π0.5 回归通过。10 mm 传入仍为 10 mm。拒绝错模式、错单位、错形状、过期包。SPAR 隐藏每轮步数和 TTC |
| 2. LaWAM | `examples/lawam_tasktol/serve_real.py` 与现有队列 | 同一真机样本经训练和服务预处理一致。d=0/2/3 无重播、漏拍或前缀篡改。覆盖迟到和拒绝提交 |
| 3. SPAR | `examples/spar_tasktol/`、客户端 `src/data_collection/waypoint_executor.py`、`key_control.py` | 用专家响应对照 V6。验证零增量、复合转角、±π、三种夹爪事件、容差偏转、末次松爪、慢夹爪、超时、重复包和半路接管 |
| 4. 联调 | 双服务分别预热，客户端无机器人模式及只观察模式 | 重放录制观测，核对每轮输入、输出、指令和失败原因。确认网络中断和模式切换不会落地旧动作 |
| 5. 真机 | 现场确认后逐项放行 | 低速空载短段、单任务无容差、模型容差、长任务依次验收。含接触的任务另核对场景和保护条件 |

LaWAM 优先用机器人同局域网 GPU，m2503 可作候选。SPAR 首选已有 vLLM 工作流的 A800。建议分别映射为客户端本机端口 8001、8002，保留 8000 给 π0.5。主机分配仅为候选，未登录、测时或占用 GPU。

记录从采图到可提交的 P50/P95/P99 和超期比例，分开报告网络、排队、模型、解码及规划。LaWAM 的 d=2 只有 200 ms 重叠预算，双路 224 原始 RGB 每次 301,056 字节，单上传就需要约 12 Mbit/s 才能在 200 ms 内传完。要为推理与抖动留余量。若 P99 加余量超预算，先改善链路或改同网部署，验证 d=3 后再选用。SPAR 同时报告每轮等待、运动和到位耗时，按历史长度分组。到位前禁止提前用旧图预测下一轮。

沿用本地 rollout 归档，补充版本、请求和观测编号、动作块索引或路点编号、插值进度、原始与生效容差、名义位姿、已接受位姿、实测位姿、夹爪回执、时延、拒绝及终止原因。实际训练、回放或测评开展后按仓库规则记录结果。
