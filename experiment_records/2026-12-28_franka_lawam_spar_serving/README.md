# Franka 的 LaWAM 和 SPAR 服务与执行器

2026-12-28，**无机器人接口诊断已完成并通过本地审计**。真实权重、完整 GPU 运行、远端部署、硬件闭环及现场验收均未进行。未发机械臂或夹爪指令。见[启动与发布说明](../../docs/franka_real_serving.md)。

## 目的与范围

验证同一工作台能按权重和动作语义选择 LaWAM 块执行或 SPAR 名义路点执行，同时保留 π0.5 行为。工作树基于 openpi `5b445825`、franka_control `c5247ee`、LaWAM `3e8df57`、spar `5739060`、franka_mujoco `8e944cdb`。使用项目的 LaWAM 双 Token TTC 和 Panda16 SPAR V6 模板。执行源文件包括本地未提交修改，见 [code.sha256](code.sha256)。

测试使用合成观测、固定几何与故障样例，LaWAM 小型 DiT 测试采用原夹具种子 12 和替代视觉编码。LaWAM 原有数据测试读取 1221 数据。SPAR 复用 V6 原版状态、解码、插值与异步 HTTP 入口，processor 和生成器为替身。真实 IPOPT 求解器的测试用模拟的关节反馈及执行出口，控制拍由测试调用，未测实时性。无任务抽样、无新训练，无评测 seed 集合，不统计机器人成功率。

| 最终测试组 | 通过 / 收集 | 范围 |
|---|---|---|
| [客户端](client.txt) | 286 / 286 | 策略调度、工作台、IPOPT、姿态容差、回合记录、相机、控制约束及新路点测试 |
| [LaWAM 与 TTC](lawam.txt) | 36 / 36 | CPU 小型模型，动作和容差双流，延迟 0、2、3 的前缀保持，原 TTC broker |
| [回环联调](loopback.txt) | 16 / 16 | 实际 franka_control 源码、WebSocket、MessagePack、原 V6 HTTP 服务及会话历史、IPOPT、错误注入 |
| [静态检查](static.txt) 和 [CLI](cli.txt) | 通过 | 新服务文件 Ruff、客户端 Node 语法和 git diff、4 个命令帮助入口 |

共 338 个测试项，统计最后一次各组结果，不含调试重跑。LaWAM 日志 21 个上游 FutureWarning，回环日志 2 个依赖警告。最初隔离环境缺少可用的 cyipopt 和相邻参考目录，首组子集 6 失败、107 通过、1 跳过。采用现有本机 IPOPT 共享库和隔离 Python 依赖，补上相邻参考目录后完整重跑。未改机器人环境或冻结脚本。客户端组在隔离副本执行，11 个交付文件与实际仓库逐字节一致。回环组直接引用实际客户端。仅本机套接字通信，模型输出没有现场性能含义。

## 归档核对

[审计程序](audit.py) 读取 [4 个合成会话的清单](sources.json)。检查每轮观测、响应、事件顺序、提交和失败计数，并按文件计算 SHA-256。三个 `paused` 是测试主动结束。一个 `error` 是第二路点注入不可行，校验未再提交动作。四个记录均为测试治具运行，不能视为任务回合。

- Action7 模拟输出 10 mm，本机执行输入仍为 10 mm。双 Token 用 5+2 配置做两轮，提交 8 拍，旧块 5、6 对齐新块 0、1，第八拍来自新块索引 2。
- SPAR 纯平移 60 mm 按 V6 测试上限生成 6 拍。第 6 拍后仍需 3 个稳定反馈才进入下轮。IPOPT 小段 3 mm 含复合旋转，提交 3 拍后同样验证反馈门控。无容差对照名义姿态，有容差对照已接受姿态。真实加速度限值会影响拍数。
- 补测空路点、错误锚点、延迟过期、错模式、夹爪未完成、稳定窗口打断、掉线、末次松爪、下一子任务恢复、重复报文和缺少回执。V6 HTTP 回合的历史图像数量为 2、4，关闭重开恢复为 2。未完成真机相机同步、接触、长任务、硬件中断响应及 GPU 延迟验收。

## 本地绝对路径

- 原始结果根目录为 `/media/czl/sata/franka_my_code/openpi/analysis/2026-12-28_franka_lawam_spar_serving/raw-mixed/wire_full_2`。逐会话绝对路径及文件摘要见 `/media/czl/sata/franka_my_code/openpi/experiment_records/2026-12-28_franka_lawam_spar_serving/sources.json`。各目录内 `metadata.json` 是运行配置，`rounds/00000N/observation.json`、`observation.npz`、`response.json` 为逐轮请求和响应，`events.jsonl`、`summary.json` 为逐拍审计和汇总。没有实机轨迹或视频，待真机验收时生成。
- 统计、测试日志、静态证据和运行清单位于 `/media/czl/sata/franka_my_code/openpi/experiment_records/2026-12-28_franka_lawam_spar_serving/` 的 `client.txt`、`lawam.txt`、`loopback.txt`、`static.txt`、`cli.txt`、`code.sha256`、`audit.py`、`commands.txt`。
- 配置和治具位于 `/media/czl/sata/franka_my_code/openpi/examples/franka/test_real_serving.py`、`/media/czl/sata/franka_my_code/openpi/examples/lawam_tasktol/test_serve_real.py` 和 `/media/czl/sata/franka_my_code/franka_control/tests/test_waypoint_executor.py`。
- 原配方和对照位于 `/media/czl/sata/franka_my_code/openpi/experiment_records/2026-12-24_panda_lawam_full_b84_25k/`、`/media/czl/sata/franka_my_code/openpi/analysis/2026-12-24_spar_panda16_v6_tol800/runner/code/`、`/media/czl/sata/franka_my_code/franka_mujoco/datasets/panda_16x50_mix20_phase_end_fps_20261221/`。
- 临时环境和早期诊断原始日志位于 `/tmp/franka-serving-O1W4Cm/`，包括 `baseline.log`、`after2.log`、`after3.log`、`clientfinal.log`、`lawamfinal.log`、`wire_full_2.log`。该目录可能按系统策略过期，最终测试日志已在本记录保留。没有远端产物。
