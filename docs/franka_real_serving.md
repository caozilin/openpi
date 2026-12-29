# Franka 上的 LaWAM 和 SPAR 服务

两个服务供同一个 [franka_control 工作台](../../franka_control/docs/teleop_dashboard.md) 选择。只运行所选模型需要的进程。工作台的“测试连接”只读取握手，**不会加载另一套权重、推理或执行动作**。本次只做了[离线验证](../experiment_records/2026-12-28_franka_lawam_spar_serving/README.md)，没有发布真机权重或标定现场。

| 选择 | 工作台地址 | 服务端输出 | 何时推理 |
|---|---|---|---|
| π0.5 | `ws://127.0.0.1:8000` | 保留原服务 | 保留原配置 |
| [LaWAM](../examples/lawam_tasktol/serve_real.py) | `ws://127.0.0.1:8001` | 8×7 基座系增量，双 Token 版另有 8×6 边界 | 默认执行 5 拍。权重支持 TTC 时可预取 |
| [SPAR V6](../examples/spar_tasktol/serve_real.py) | `ws://127.0.0.1:8002` | 一个绝对名义 TCP 路点、夹爪事件和 6 向边界 | 逐拍规划并确认到位后重新拍照 |

[共用传输](../examples/franka/real_server.py) 只监听本机回环。远端 GPU 推理要通过现场批准的认证加密通道将相应 WebSocket 端口映射到控制机本地。8102 仅供服务机内部访问。连接独占单次会话。消息使用二进制 MessagePack 和 NumPy 数组。新模型握手必须匹配模式、单位、观测、频率和夹爪约定。新模式的动作比例为 1。未经声明的旧 π0.5 仍走原解析路径。

## LaWAM

在 LaWAM 训练环境中执行，建议 Python 3.11。保留原 LaWAM 依赖及 LAM、VLM 资源，确保安装 OpenCV、MessagePack、websockets 15 或更新版本。下例从 openpi 根目录开始，路径变量使用训练产物的绝对路径。底座 `CKPT` 位于原 run 的 `checkpoints/`，上一级需有 `config.yaml` 和 `dataset_statistics.json`。训练统计 `STATS` 为本次微调的 `q01`、`q99`，各 7 个数。不能把底座统计或另一批数据的统计混入。

```bash
export OPENPI_ROOT="$PWD"
export LAWAM_ROOT="$(realpath ../LaWAM)"
export ACTION7_ROOT="$OPENPI_ROOT/experiment_records/2026-12-24_panda_lawam_full_b84_25k"
export PYTHONPATH="$OPENPI_ROOT:$OPENPI_ROOT/packages/openpi-client/src:$LAWAM_ROOT:${PYTHONPATH:-}"
export CKPT
cd "$LAWAM_ROOT"
python -m examples.lawam_tasktol.serve_real --dual "$DUAL" --stats "$STATS" --port 8001
```

按实际文件选择一组权重参数。上述命令默认仅离线。真机发布另外加 `--release "$RELEASE_JSON"`。

| 权重 | 参数 | 说明 |
|---|---|---|
| Action7 | `--action7 "$ACTION7"` | 无预测容差，可用无容差或本地任务预设 |
| 冻结动作头的双 Token | `--dual "$DUAL" --action7 "$ACTION7"` | 目录中有 tolerance.pt，另给匹配父权重 |
| 联合训练双 Token | `--dual "$DUAL"` | 目录内同时有 action7.pt、tolerance.pt |

客户端按主、腕顺序把 RGB 图像等比补边至 224×224，服务端按训练约定缩放到 256×256。state7 保留实测位置、旋转向量和正半指宽。当前配方的 flow 关闭状态输入。服务反归一化前六维为 m 和 rad，夹爪输出正闭合、非正张开。配置 `execution_steps=5`、`ttc_delay_steps=2` 时首块执行 0–4，再请求下一块并执行旧块 5–6，随后从新块索引 2 开始。模型归一化前缀与物理输出分开验证。没有 TTC 声明时使用普通队列。拒绝的规划拍会使余块和对应的在途预测失效。

## SPAR

使用 [Panda V6 模板](../analysis/2026-12-24_spar_panda16_v6_tol800/runner/code/episode_format.py) 及[原版异步引擎](../analysis/2026-12-24_spar_panda16_v6_tol800/runner/code/inference/serve_async.py)。部署时一并保留 `analysis/2026-12-24_spar_panda16_v6_tol800/runner/code`。只支持 `panda16_spar_nominal_delta_v6_cubic_tol`。通用 SPAR 的实测相对动作、其他 prompt 版本不可直接替换。

先在原 SPAR vLLM GPU 环境启动[内部服务](../examples/spar_tasktol/backend.py)。从 openpi 根目录执行。合并权重目录 `SPAR_MODEL` 要包含 tokenizer、processor、模板、模型和原始 `merge_receipt.json`，该文件需声明 `prompt_schema` 和 `step`。

```bash
python -m examples.spar_tasktol.backend --model "$SPAR_MODEL" --port 8102 --max-num-seqs 1 --mm-uuids
```

另一个终端从 openpi 根目录启动网关，使用包含 NumPy、SciPy、MessagePack、websockets 15 及相邻 spar 包的 Python 环境。网关启动时读取引擎健康状态。后端更换权重后重启网关。

```bash
export PYTHONPATH="$PWD:$PWD/packages/openpi-client/src:$(realpath ../spar):${PYTHONPATH:-}"
python -m examples.spar_tasktol.serve_real --backend-port 8102 --port 8002
```

1. 主、腕各一幅 640×480 RGB 原图直接缩到 512×384。取实测状态、全开度、上次命令和未舍入的名义位姿。网络侧将状态舍入成 V6 输入。全开度取两个指端数值的绝对值之和。
2. 仅服务端解析模型文本。相对平移按 cm 加到名义原点，固定轴 RPY 增量按 SPAR 规则还原为绝对旋转矩阵。宽度正开、负关、零保持。服务用同一段生成内容延续已确认的历史，客户端只接收结构化目标。
3. [客户端路点执行器](../../franka_control/src/data_collection/waypoint_executor.py) 在 10 Hz 控制线程按三次曲线 `s(u)=3u²−2u³` 的相邻差值分配位移与左乘旋转向量 `Log(R1 R0ᵀ)`。有运动至少 3 拍，夹爪切换至少 10 拍。每拍受 15 mm、π/40 rad 和本地限速中更严的限制。按本地加速度配置检查相邻增量变化，包含起止静止拍。恢复偏置和 IPOPT 会改变实际参考，还需检查实测运动。每个可行回执只推进一拍。失败就终止本轮会话。
4. 末拍后等待实际反馈，不重复提交增量。平移误差低于 3 mm、转角低于 0.02 rad、线速度低于 30 mm/s、角速度低于 0.15 rad/s，要求连续 3 帧满足。速度来自相邻实测位姿差分。启用容差时对照 IPOPT 已接受姿态。另要求队列为空、夹爪命令完成、相邻开度变化低于 0.5 mm，张开时开度大于 75 mm。夹物时不要求宽度归零。
5. 新观测带上已到位的路点编号。上一请求原包重发仅回缓存。缺失确认、超时、断连、相机中断、接管或异常序号会停止推进。最多 70 轮、3000 次提交、600 秒，单段最多 300 拍，连续 6 个空路点触发中断。路点到位不代表任务完成，整项任务由操作员结束。

## 真机发布与控制机

发布清单在训练和验收流程中生成。以下命令只计算文件摘要，不认证数据来源、不修改任何权重和清单。LaWAM 示例使用联合权重，其他形态按上表换参。

```bash
python -m examples.franka.release_hashes lawam --base "$CKPT" --stats "$STATS" --dual "$DUAL"
python -m examples.franka.release_hashes spar --model "$SPAR_MODEL"
```

- LaWAM 的独立 JSON 包含 `domain="franka_real"`、非空 `dataset_id`、`observation="real224_rgb_state7"`、命令输出的 `sha256` 对象。对象覆盖底座、底座配置、动作权重、统计以及使用时的容差头。
- SPAR 的真实合并记录包含原有 schema 和整数 step、`domain="franka_real"`、非空 `dataset_id` 及 `real_sha256` 对象。摘要覆盖目录顶层的 safetensors、JSON、jinja、txt 和 model 文件，排除记录自身。老服务和历史模拟权重默认标为 offline。
- SHA-256 只能比对指定文件与清单是否一致。真实训练来源、相机顺序、基座与 TCP 定义、现场验收仍需单独确认。禁止把仿真权重改标后上机。
- 在 franka_control 原环境运行 `python scripts/teleop.py --planner-mode ipopt --no-browser`。进入工作台后在闭环推理侧栏选模型。真机需启用夹爪，先核实主摄与腕摄画面以及现场的 TCP 上下界，按基座坐标填写三个数，单位 m。没有默认现场工作空间。该框不覆盖工具外形、连杆或障碍物。继续使用原机器人保护配置和现场急停流程。
- 先用无机器人模式核对权重输出、时延和观测。工作台默认响应时限 LaWAM 0.5 s、SPAR 3 s，接口直接构造设置时默认均为 0.5 s。图像年龄须小于 0.2 s，双相机时差至多 0.1 s。SPAR 单段默认最多 0.08 m、1.6 rad，到位超时 2 s。这些是软件初值，尚未以现场数据校准。
- 初次验证关闭容差。模型容差顺序为 Rx−、Rx+、Ry−、Ry+、Rz−、Rz+，非负 rad。启用分阶段 EMA 时沿用 α=0.25。抓取、释放阶段严格。默认单子任务，末次松爪保持释放阶段。手动指定多子任务时，在阶段切换后保持偏置 3 个可行拍，随后按 27 拍目标和剩余角度预算逐步消除。执行器保存原名义参考，偏置恢复未完成时拒绝新抓取。长任务还需单独验收。
- 每轮输入、结构化响应、提交、到位检查及错误沿用 RolloutArchive。相较于[设计提案](franka_lawam_spar_serving_20261228_zh.md)，原队列继续保留在 ClosedLoopInference 内。SPAR 单独使用 WaypointExecutor。超出引擎上下文或截断生成会失败，不做历史裁剪。未部署远端进程、未验证真实 GPU 推理速度或真机跟踪。
