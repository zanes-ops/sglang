# Live Update 连续开发基准

[实测报告](报告.md) · [Excel 工作簿](开发迭代对照.xlsx) · [运行说明与改动清单](bench/README.md) · [历史抽样复核](acceptance/README-history.md)

本分支把本次开发试点、官方插件对照、历史抽样分开记录。它们各自回答一个问题。

| 问题 | 需要查看的内容 |
|---|---|
| 完成三次修改并撤销最后一次要等多久 | [两轮配对结果](summary/paired/paired.csv)、[逐步计时](summary/paired/steps.csv) |
| 结果是否与同状态冷启动一致 | [正序的请求核对](summary/forward/matched_prefix.csv)、[逆序的请求核对](summary/reverse/matched_prefix.csv) |
| GPU 确实跑了新 Kernel 吗 | [正序双秩记录](summary/forward/kernel.csv)、[逆序双秩记录](summary/reverse/kernel.csv) |
| 同一顶层前向修改与官方插件有何区别 | [逐轮数据](summary/plugin/detail.csv)、[核验源码](acceptance/compare_plugin.py) |
| 旧的 36 条轨迹为何没有识别出 Model Forward | [80 步的抽样分布](acceptance/history/forward80.csv)、[15 步条件对照](acceptance/history/graph15.csv) |
| 失败和重测如何处理 | [全部尝试](acceptance/attempts.csv)、[失败证据摘录](acceptance/exclusions.json) |

## 无需 GPU 复核这次实测

请在本分支的 `benchmark/live_update` 目录运行，使用 Python 3.12 和 Git。脚本从 Git 历史重建并校验发布包，再用 Python 标准库检查 SHA-256、版本、角色、请求、冷启一致性和 GPU 实际线程块，随后从原始数据重建统计。运行时需要约 150 MB 临时空间。

```bash
python3 -B verify.py
```

可用 `--output 一个新的空目录` 保存重算结果。两轮脱敏的设备和请求证据位于 `evidence/forward/results/3899510` 及 `evidence/reverse/results/3899490`，插件对照在 `evidence/plugin/results/3899455`。为避免复制，不同目录使用同一份由 `python3 -B prepare.py` 生成的 `release/both.tgz`。核验脚本会把它放入所需的临时目录。历史条件对照另需 msgspec，见 [单独的命令](acceptance/README-history.md)。

## 在双卡上重跑

先按 [运行说明](bench/README.md) 设置模型、SGLang 镜像、离线依赖、Slurm 账户和分区。模型、镜像和依赖不随仓库分发。可以在本目录运行 `python3 -B prepare.py` 并将 RELEASE 指向生成的 release/both.tgz。每次给 stage.py 一个新的空目录。先按 `cold warm live both` 顺序运行，再用独立目录按 `both live warm cold` 反向运行。每轮使用一对 GPU，单轮内部禁止跨节点拼接。拒绝、回退和失败尝试应保留。

插件对照使用发布版包含的上游插件。该插件目录在基础版本和发布版本之间无差异。包内保存构建得到的 wheel、候选函数和采集脚本。需要相同的环境变量。从本目录执行，Q_PLUGIN 设为共享盘的新目录。

```bash
python3 -B prepare.py --plugin-dir "$Q_PLUGIN"
(cd "$Q_PLUGIN" && sha256sum --check --quiet SHA256SUMS)
job=$(sbatch --parsable --chdir=/tmp -A "$SLURM_ACCOUNT" -p "$SLURM_PARTITION" \
  -N1 -n1 --gpus-per-node=2 -c16 --mem=144G --time=20 \
  --output="$Q_PLUGIN/slurm-%j.out" --error="$Q_PLUGIN/slurm-%j.err" \
  "$Q_PLUGIN/gpu.sh" "$Q_PLUGIN" plugin live oracle)
echo "$job"
```

在作业结束后核对候选版本和恢复版本。

```bash
python3 -B acceptance/compare_plugin.py "$Q_PLUGIN/results/${job%%;*}" "$Q_PLUGIN/report"
```

## 复现边界

- 被测版本是分支历史中的 `3d80e49b30d2`。与线上主干解耦。请用 Git 克隆，保留该提交或显式取回。原始归档使用 Git 2.43.0 生成，压缩字节不一致时工具会中止。
- [历史兼容入口](bench/README.md#历史兼容) 需要单独的 36 条历史源对象归档 inputs.zip。它与 acceptance/inputs 下的抽样复核子集用途不同。未安装该大归档不影响本包所有实测结果的离线复算。
- 单机、可信开发服务、无其他请求竞争。测试关闭端口外部访问，仅在临时目录内处理源码。完整性清单用于发现文件变化，不能替代对代码来源的信任判断。

## 公开数据与原始采集的区别

- 设备 ID 已做匿名化。公开跟踪文件只保留 GPU kernel 事件的名称、执行时长、网格与线程块等核验字段，已移除主机名、路径和运行时环境信息。[跟踪索引](evidence/trace-index.csv) 同时记录原始文件与公开文件的摘要。判分使用公开文件重新验证，计时、请求输出和每张卡的实际线程块未改动。
- 采集时用的两组脚本快照保存在 `evidence/trial-inputs.zip` 和 `evidence/plugin-inputs.zip`。两轮主试点的输入清单相同。插件脚本只移除了私有目录默认值。离线核对时同时确认其余输入与原清单一致。可读的[插件候选](plugin/candidate.py)与[对照逻辑](plugin/pair.py)单独列出。
- 历史抽样的源码按 PR 存放在 `acceptance/inputs/cases/`，每份保留回放所需的 Git 对象与提交身份。使用全量发布包执行离线分析以免缺文件影响规划器判断。
- 主试点和插件成绩的原始作业均完成。历史 36 条逐版服务重跑另需完整输入档案，不影响本分支内 146 步记录和 15 项条件判断的复核。
