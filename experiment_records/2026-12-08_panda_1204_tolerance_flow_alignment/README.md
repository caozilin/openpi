# Panda 1204 容差感知流对齐

2026-12-08（北京时间）。本机 960 条 LeRobot 转换完成并通过导出审计；真实数据三条轨迹子集完成 80＋16 批次预检，动作张量为 `[80, 16, 32]`，名义配对行与容差行的文本匹配，逐样本动作倍率都是 1。7 项专项测试与 RTC、Pi0 回归通过（专项测试覆盖 1/4/8 个 CPU 逻辑设备、梯度与实际 JIT 优化器单次更新）。未启动训练，无模型结果、评测回合或成功率。

## 数据与协议

- 100% 名义源：16 任务 × seed 0–49 的 800 条成功轨迹，共 142,290 帧。额外保留旧 1204 筛选结果的每任务 10 条容差回放，共 160 条、28,686 帧；是名义轨迹数的 20%，不是用回放替换名义轨迹。合并共 960 条、170,976 帧。
- 读取冻结入选清单，按任务和 seed 绑定同源轨迹 SHA，并校验配对帧号、视频帧号、子任务、逐帧名义动作。两路视频、轨迹及原有标签以同盘硬链接复用，未修改源数据。无原名义标签时按全名义基线口径绑定同源回放标签。首版原始任务清单的名义源摘要 `episode_count` 仍为 50，实际以 `episodes` 的 60 条条目和 `raw_audit.json` 为准；未改写在转换中的原始集。
- 配置 `pi05_panda_1204_tolerance_flow_alignment`：π0.5 bf16、H16、NoState、预训练 32 维头、容差 token、全量 SigLIP、PaliGemma / 动作专家 LoRA。沿用 1204 的 TTC 课程、优化器、裁剪阈值 1、学习率、seed 42。全局 batch 80，FSDP=1，15k 步，每 3k 步存盘。四卡每卡 16＋4 对，八卡每卡 8＋2 对。
- 80 条名义观测都只做一次前向；16 条容差观测复用对应名义前向的加噪动作、逐 token 时间和 TTC 后缀掩码，不另做名义前向。动作组和容差组分别对 7 维和 6 维取 MSE，权重 1 和 0.5，两支相同。旧混合组对容差轨迹动作的 4× 不启用。
- 每条样本先对其 TTC 有效后缀取均值，FM 再按 80 条名义等权平均，一致性按 16 对独立等权平均；这与旧 TTC 基线按全批有效 token 归约不同。名义预测作 `stop_gradient` 锚点。一致性 λ 在完成步 2000 为 0、3000 达到 1；只做一次联合裁剪、优化器更新。SwanLab 日志步复用同一前向，分别计算乘 λ、裁剪前的两项梯度范数。
- 导出审计用 800 条名义数据生成 H16 归一化统计，再发布绑定转换日志的配对索引。未发布索引的数据不能进入分层训练。暂无实际多 GPU 内存或吞吐结论。

## 来源与运行证据

- 名义源：`/media/czl/sata/franka_my_code/franka_mujoco/datasets/panda_16x50_nominal_20261204`；容差回放源：`/media/czl/sata/franka_my_code/franka_mujoco/datasets/panda_16x50_tolerance_trajectories_nominal_actions_20261204`。
- 入选清单：`/media/czl/sata/franka_my_code/openpi/experiment_records/2026-12-05_panda_1204_mix20_ttc_training/selection-1204.json`。
- 合并原件及双摄：`/media/czl/sata/franka_my_code/openpi/data/panda_1204_tolerance_flow_alignment/raw`；配额与源绑定回执：`/media/czl/sata/franka_my_code/openpi/data/panda_1204_tolerance_flow_alignment/raw/raw_audit.json`。
- LeRobot 数据根：`/media/czl/sata/franka_my_code/openpi/data/lerobot/caozilin/panda_1204_tolerance_flow_alignment`；转换日志：`/media/czl/sata/franka_my_code/openpi/data/panda_1204_tolerance_flow_alignment/convert.log`。
- 审计日志：`/media/czl/sata/franka_my_code/openpi/data/panda_1204_tolerance_flow_alignment/audit.log`；审计回执：`/media/czl/sata/franka_my_code/openpi/data/lerobot/caozilin/panda_1204_tolerance_flow_alignment/meta/flow_alignment.json`；归一化：`/media/czl/sata/franka_my_code/openpi/data/panda_1204_tolerance_flow_alignment/normalization/caozilin/panda_1204_tolerance_flow_alignment/norm_stats.json`。
- 真实批次日志：`/media/czl/sata/franka_my_code/openpi/data/panda_1204_tolerance_flow_alignment/preflight.log`；专项测试日志：`/media/czl/sata/franka_my_code/openpi/data/panda_1204_tolerance_flow_alignment/test-new.log`。实际训练检查点和 SwanLab 曲线待生成。
- 准备入口：`/media/czl/sata/franka_my_code/openpi/examples/franka_mujoco/prepare_tolerance_flow_alignment.py`（`stage`、`audit` 子命令）。训练入口：`/media/czl/sata/franka_my_code/openpi/scripts/train.py`，传入上面的配置名；非默认数据或缓存路径用 `--data.lerobot-dataset-root`、`--data.assets.assets-dir`、`--data.hf-datasets-cache-dir` 指定。嵌入图像导出与 Hugging Face Arrow 缓存分别占空间，本机未预建全量缓存。
