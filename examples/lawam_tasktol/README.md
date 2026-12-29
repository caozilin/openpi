# LaWAM 双 Token 容差预测

[架构图 SVG](architecture.svg) · [PDF](architecture.pdf) · [本地诊断](../../experiment_records/2026-12-26_panda_lawam_dual_tokens/README.md)

![原版 Action7 和双 Token 版](architecture.png)

## 读图

以 Panda 1221 双视角 Action7 为基线。保留主视角、腕部图像、语言指令、世界模型和动作头。只在 Action DiT 的序列中加入同一段时间对应的 8 个容差 token。VLM 的动作查询数、动作通道定义和控制频率保持不变。每次预测未来 0.8 秒，10 Hz 共 8 步。图中执行前 5 步沿用原测评设置，执行长度由客户端决定。

| 位置 | 原版 | 双 Token |
|---|---|---|
| 动作输入 | 原动作编码器，内部宽度 32，7 个有效通道 | 复用原权重，容差不会写入其余通道 |
| 有效序列 | A₁…A₈ | A₁…A₈，T₁…T₈ |
| 自注意力 | 动作间双向可见 | 每层 A 可读全部 A，T 可读全部 A 和 T。存在前缀时，前缀也不能读 T |
| 交叉注意力 | 当前视觉、预测未来视觉、VLM | 两组 token 共用原条件和同一组 DiT 参数 |
| 输出 | 原动作头 | 原动作头 + 独立容差头，分别积分 |
| 控制接口 | `actions[8,7]` | 再返回 `rotation_tolerance[8,6]`，单位 rad |

- [dual_flow.py](dual_flow.py) 对 A 和 T 独立采样高斯噪声。两路共用流时间 τ 和控制步位置 i/10 秒。以 X 代表任一路，训练输入为 (1−τ)·噪声 + τ·X，速度目标为 X−噪声。分别在 8×7 和 8×6 上计算均方误差。推理沿用原配置的欧拉步数与 CFG，隔离新增的随机采样，避免消耗下一次重规划的动作随机数。原版按 50×32 抽取动作初始噪声，这里只让有效的前 8 步参与注意力。
- T 的编码器为 6 → D → D，解码器为 D → D → 6，各含一个 SiLU。D 取原模型隐藏宽度，D=1024 时合计新增 2,112,518 个参数。不复制 DiT。T₃ 可结合整段动作判断第 3 步所在阶段，A₃ 无法读取任何 T。
- [panda.py](panda.py) 复用原 67% 名义、33% 容差的窗口采样器。该比例针对采样，数据清单是 640 条名义和 160 条容差轨迹。两种来源均按同一窗口起点读动作与容差。校验轨迹 SHA、标签格式和帧数，沿用 APP ZXY、EXEC XYZ 约定。抓取和释放阶段监督为零。六个量按 Rx−、Rx+、Ry−、Ry+、Rz−、Rz+ 排列，均为非负幅值。区间 [0,π/6] 独立映射到 [−1,1]。缺失或越界即报错。
- [policy.py](policy.py) 保留 Action7 的 q01/q99 统计和未缩放夹爪。容差输出限幅并还原为弧度。控制器负责 EMA 和 IK。模型不增加阶段判定开关，零标签也不保证预测恰为零。

## 两种训练模式

| 参数 | 可更新参数 | 训练目标 |
|---|---|---|
| `--scope tolerance`（默认） | 仅新编码器和解码器。原模型保持 eval 模式 | λ·L_T，额外记录 L_A 作为对照 |
| `--scope joint` | 原全参配方允许训练的层以及新模块 | L_A + λ·L_T + 原视觉预测损失与蒸馏损失（沿用原权重） |

λ 由 `--tol-weight` 设置，默认 1。分块掩码限制单次前向的信息方向。联合训练时，容差损失仍能改变共享参数，动作也可能变化。即使冻结，容差改变 IK 解之后，下一次观测也可能不同。最终闭环需要独立评估。

## 本地复现

从 openpi 仓库根目录运行。CPU 测试沿用相邻 LaWAM 仓库中的 DiT，依赖 PyTorch、diffusers、pytest、PyAV、OpenCV 以及相邻的 franka_mujoco。视觉编码用替身。若未指定 DATA 或缺少 tasktol，相关测试会跳过。

```bash
export LAWAM_ROOT="$(realpath ../LaWAM)"
export DATA="$(realpath ../franka_mujoco/datasets/panda_16x50_mix20_phase_end_fps_20261221)"
export PYTHONPATH="$(realpath ../franka_mujoco):${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B -m examples.lawam_tasktol.panda "$DATA"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -B -m pytest -q -ra examples/lawam_tasktol
.venv/bin/python -B -m examples.lawam_tasktol.test_policy
/usr/bin/python3 examples/lawam_tasktol/draw_architecture.py
```

最后一行重新生成 SVG、PNG 和 PDF，需要 PyGObject、librsvg、Cairo 和 Noto Sans SC。

## 正式权重和训练入口

使用原 LaWAM 环境和相同的 LAM、VLM 资源。以 Python 3.11 为例。将 OPENPI_ROOT、LAWAM_ROOT、DATA、CKPT、ACTION7、OUT 设为当前主机上的绝对路径。历史路径见诊断记录。OUT 必须是新目录。CKPT 指官方底座文件，先用它初始化模型与缓冲区，ACTION7 指已有 Panda 微调参数文件。完整依赖还包括原实验目录中的 model.py、panda_data.py、sampler.py、franka_mujoco_dataset.py、action7_lora.py、episodes.json、stats.json 和 config.json。可通过 ACTION7_ROOT 指向同一配方的独立副本。

```bash
export ACTION7_ROOT="$OPENPI_ROOT/experiment_records/2026-12-24_panda_lawam_full_b84_25k"
export PYTHONPATH="$OPENPI_ROOT:$LAWAM_ROOT:${PYTHONPATH:-}"
export DATA CKPT
cd "$LAWAM_ROOT"
python -m examples.lawam_tasktol.verify --action7 "$ACTION7" --index 0 --start 0
python -m examples.lawam_tasktol.train --action7 "$ACTION7" --output "$OUT" \
  --scope tolerance --batch 1 --steps 2 --save-every 2 --lr 1e-4
python -m examples.lawam_tasktol.verify --action7 "$ACTION7" --checkpoint "$OUT/step_00002"
```

以上是单卡连通性检查示例，学习率和 batch 未经实机调优。第一次验证用随机初始化的 T 头，仅检查动作一致性。第二次附带单窗口容差 MAE。核对归一化动作时，原头对双流的绝对和相对容差均为 1e−4，单独改变 T 噪声的绝对容差为 1e−6。联合权重的验证以同一份更新后动作参数做对照。该检查不能替代与初始 25k 的性能对比。

单机多卡时，在独立运行目录用 `python -m torch.distributed.run --standalone --nproc-per-node=7 --module examples.lawam_tasktol.train` 替换训练命令前缀。每卡 batch 由 `--batch` 指定。冻结模式使用 DDP，联合模式使用 FSDP。训练入口记录 config.json 与 metrics.jsonl，保存 SHA 清单和推理权重。冻结模式回读时检查父权重 SHA，联合模式另存 action7.pt。此入口不包含优化器断点续训、SwanLab 或自动闭环编排。

## 接到 MuJoCo 策略端

```python
from examples.lawam_tasktol.policy import load_policy, predict
from examples.lawam_tasktol.verify import window

policy = load_policy(checkpoint_dir, action7=parent_file)
example, _, _ = window(0, 0)  # 离线示例。闭环时改用客户端当帧双视角与指令。
result = predict(policy, example)
assert result["actions"].shape == (8, 7)
assert result["rotation_tolerance"].shape == (8, 6)
```

训练后将整个 result 字典交给 TaskTol 的策略解析入口。若复用旧 Action7 worker，只传 `result["actions"]` 会丢弃容差。不要把随机初始化或仅跑两步的 T 头用作正式控制模型。

## π0.5 同协议 TTC（可选）

训练入口追加 `--scope joint --ttc` 即可在双 Token 模型中联合学习训练时延迟补偿。默认关闭 TTC。只用 `--scope tolerance` 时动作和共享层冻结，动作分支无法学到这种补偿。训练读取仍为 Panda 1221 的 H8 窗口。1228 真机 LeRobot 的数据读取及归一化需另行适配。

- 每个原始窗口采样一个控制步延迟 d。LaWAM 的多次扩散重复和动作、容差两组 token 共用 d。在前 20% 训练进度中 d=0，从 20% 到 60% 线性过渡，之后 d 为 0、1、2、3 的概率分别为 10%、5%、80%、5%。指标写入 metrics.jsonl 的 ttc/alpha、ttc/delay_mean 和各延迟比例。
- 锁定前 d 行归一化动作和容差。LaWAM 的干净端是 τ=1，使用最后一个时间桶。其余行沿用原 Beta 时间，两组独立噪声。两项流损失只按有效后缀计算，分布式时按全局有效步数归一化。动作内部空余 25 维在锁定行填零，容差使用独立分支。已有的 A→T 单向注意力保持不变。
- 启用 TTC 且已进入非零延迟课程的检查点才声明 TTC v1。未训练 TTC 的旧检查点仍可普通推理。归一化前缀取自上个块未截断、未反归一化的输出，禁止将控制器 EMA 后的容差或最终关节目标反馈为前缀。
- 客户端直接复用 `openpi_client.ttc_action_chunk_broker.TTCActionChunkBroker`。策略输入沿用 LaWAM 原生的双相机样本，须安装 openpi-client 或将 packages/openpi-client/src 加入 PYTHONPATH。

```python
from openpi_client.ttc_action_chunk_broker import TTCActionChunkBroker

broker = TTCActionChunkBroker(policy, replan_steps=5, delay_steps=2)
try:
    broker.reset()  # 每个 episode 都重置
    for obs in observations:  # 每个控制步的当前 LaWAM 样本
        command = broker.infer(obs)
        assert command["actions"].shape == (7,)
        assert command["rotation_tolerance"].shape == (6,)
finally:
    broker.close()
```

首个请求没有前缀。第 5 步请求使用旧块下标 5、6 的两组输出作前缀。等待期间继续执行它们，从第 7 步采用新块下标 2。H8 配合每 5 步重规划最多可容纳 3 步延迟。推理超出预算会等待。该客户端逐步返回动作，不能再套一层取块队列。实际运行需按目标设备的端到端延迟选 d。

[CPU 验证与数值对照](../../experiment_records/2026-12-28_panda_lawam_dual_ttc/README.md)
