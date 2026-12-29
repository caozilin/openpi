# 本地实验文件与 Git 快照

桌面端可能把未跟踪文件加入临时 Git 索引。视频、权重和逐回合轨迹一旦进入候选列表，建立快照就可能读写几十 GB。仓库根目录的 [忽略规则](../.gitignore) 对本仓库内的 Git 枚举生效，已有文件保留在原路径。

## 新实验的存放位置

- 大批逐回合输出放在 `analysis/<实验>/results/<批次>/jobs/`，模型放在 `analysis/<实验>/weights/` 或 `checkpoints/`。同名路径下新生成的视频和轨迹会随目录一起排除。
- 脚本、配置和小型清单放在上述输出目录外。实验总结、来源及校验信息存入 `experiment_records/<实验>/`。
- 使用新布局时，可在生成数据前用预期文件名测试。以下前两项应显示命中的规则，最后两项应显示 `::`。

```bash
git check-ignore -vn -- \
  analysis/new_run/results/batch/jobs/task/seed/episode/main_rgb.mp4 \
  analysis/new_run/weights/step_600.pt \
  analysis/new_run/runner/script.py \
  experiment_records/new_run/README.md
```

## 适用范围

规则覆盖本仓库中匹配的未跟踪文件。可用 `git ls-files -- <路径>` 检查已跟踪的内容，用 `git ls-files --others --exclude-standard -- <目录>` 查看未跟踪候选。新增大文件类型可按具体输出目录补规则。单独克隆的仓库需要包含对应的规则。其他程序直接遍历文件、显式强制添加、历史 Git 对象占用的空间都不受此配置影响。
