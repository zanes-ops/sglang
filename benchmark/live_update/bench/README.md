# Live Update 连续开发基准

在同一对设备上，开发者完成一次代码改动后，多久能拿到**目标版本产生的有效测试结果**？这个基准记录每次提交、重启、拒绝、回退和撤销，并用每个目标版本的独立冷启动结果核对请求。

[试点清单](data/pilot/spec.json) · [实际输入](data/pilot/workload.json) · [历史轨迹](data/history/tracks.csv) · [逐步兼容性](data/history/states.csv) · [离线检查](data/cpu_check.json)

## 验收记录

- [正序试点 3899510](results/3899510/report.md) 依次实测逐版冷启、权重缓存暖重启、Live Update、联用。各版本的参考结果均取自本作业第一条路线。
- [逆序试点 3899490](results/3899490/report.md) 依次实测联用、Live Update、权重缓存暖重启、逐版冷启。各版本的参考结果均取自本作业最后一条路线。
- 每份报告的 `features.csv` 提供平均分重算、分隔符抑制与普通 token 的原始分数。每条打分请求有 8 个生成位置和 16 个分隔符分数。对生成结果只做这些数值约束与同状态回归，未评价回答文风或完整性。
- [失败与负例](data/tests/failed_attempts.json)保留三次先行尝试。3899213 在服务启动前因日志参数重名退出。3899281 的 48-token 输入不能命中 64-token 缓存页，按未命中保留。3899295 的权重缓存路线在写入证据时遭遇磁盘配额错误，标准输出保留了 128.05404 秒的失败成本。该作业只提供[部分记录](results/3899295/report.md)，不用于跨路线加速结论。
- [离线测试日志](data/tests/unittest.txt)记录主循环、异常终态、缺少秩、混合内核配置和缺失版本等测试。另有 [试点清单复现](data/tests/staging.json)与[历史打包复核](data/tests/history-checks.json)。这类测试不产生真机性能数据。

## 固定版本

- 上游基线为 `0302d6a3b91c551682d2db21ed98b19d098bff95`。五个 PR 与独立的 #62134 在本地验证分支 `ready-lu-both` 合并，提交为 `3d80e49b30d2a4352a0763614b1fc68e310d2dc9`。无需远程仓库存在该分支。
- 最小运行输入是离线 `both.tgz`。SHA-256 为 `40f238ea31a2126fee18296e6485151e01e6d31d80c0262ec45efe75e8ffbc41`。本地复核已比对 [8,431 个源码对象](data/release.json)，含 7 个符号链接。
- 试点所有路线使用同一个合并版源码包。冷启动的服务关闭 Live Update 和 Weight Cache，因此它衡量两项功能关闭时的全新服务成本。它不衡量上游基线到合并版的版本变化。

## 运行一次

先在上级目录运行 `python3 -B prepare.py` 生成固定源码包。再切到本目录使用 Python 3.12。清单生成和评分只用标准库。运行节点需要 Slurm、Pyxis/Enroot，以及共享盘上可读的 SGLang 镜像、离线依赖目录和 Qwen3-0.6B 检查点。依赖目录应包含配套的 `unpack.py` 及其使用的 wheel。容器内使用 `/opt/sglang/bin/python` 和 Python 3.12。保存结果的目录需对作业可写。

```bash
export RELEASE="$(cd .. && pwd)/release/both.tgz"
export BENCH_IMAGE=/shared/images/sglang-nightly-dev-20261119-6b374a55.sqsh
export BENCH_DEPS=/shared/offline/deps
export BENCH_MODEL=/shared/models/Qwen3-0.6B
export Q=/shared/experiments/agent-trial-01

python3 -B verify_release.py --published "$RELEASE"
python3 -B stage.py --published "$RELEASE" --output "$Q"
job=$(sbatch --parsable --chdir=/tmp -A "$SLURM_ACCOUNT" -p "$SLURM_PARTITION" \
  -N1 -n1 --gpus-per-node=2 -c16 --mem=144G --time=55 \
  --output="$Q/slurm-%j.out" --error="$Q/slurm-%j.err" \
  "$Q/gpu.sh" "$Q" cold warm live both)
printf '%s\n' "$job"
```

把示例路径、账户和分区换成本地资源。也可传完整发布目录给 `--published`。打包只写新目录，提交作业由调用者显式执行。脚本校验输入摘要，在临时目录内改代码，四条路线使用独立目录和独立的应用编译缓存。每条路线内连续运行，保留已编译产物。模型和输入包以只读方式挂载。共享操作系统页缓存、机器负载及固定路线顺序可能影响单次结果。

运行完成后，用实际的 Slurm 作业号评分。作业提前退出也运行此命令以记录未完成步骤。结果不完整时，命令写出可用记录并返回非零退出码。

```bash
python3 -B score.py "$Q/results/${job%%;*}" --output "$Q/report"
```

评分读取 `spec.json`、设备清单、逐步事件和双秩原始 profiler 文件。保留整个批次目录可重新核对输入。输出为 `report.md`、`lanes.csv`、`steps.csv` 和 `summary.json`。单条路线调试仍须有同作业的 `cold` 参照，例如提交时只指定 `cold live`，评分时加 `--require cold live`。未运行的路线在总表保留空项。禁止合并不同作业的冷启和实验路线。

### 从 Git 包独立复核合并树

请使用从指定提交重建的源码包。这里的 [S1](data/pilot/S1.patch) 至 [S4](data/pilot/S4.patch) 便于阅读。原始补丁的空白行、摘要和测量脚本由公开归档 `../evidence/trial-inputs.zip` 保留。

## 新 Agent 试点

这是为该发行版实际编写的一段连续开发任务。历史上游 PR 轨迹单独列出，两个集合不合并计数。试点针对本地固定分词器、无推测解码、全词表输出的 Qwen3 文本服务。以下补丁在评测临时副本中应用，不变更已发布 PR。

| 版本 | 开发意图 | 独立验收 |
|---|---|---|
| S0 | 建立未改动服务 | 检查完整生成、普通请求无评分字段、分隔符原始分数正常、重复请求复用缓存 |
| [S1](data/pilot/S1.patch) | 为不同长度的候选补全返回平均输出 logprob | 从每个生成 token 的分数用高精度求和重算均值，检查请求开关和生成不变 |
| [S2](data/pilot/S2.patch) | 纯文本服务禁止两个 Qwen3 思维分隔符出现在生成结果中 | 逐位置核对两个分数与普通 token 198，核对移除概率质量后的重新归一化，保留 S1 功能 |
| [S3](data/pilot/S3.patch) | 为低批量贪心选择试用 256 线程的 argmax 启动配置 | 必须在两个 TP 秩上实际捕获目标内核，所有匹配调用的 block 都是 256，生成结果及分数与 S2 一致 |
| [S4](data/pilot/S4.patch) | 撤销内核试验，保留前两项功能 | 确认 block 恢复 512，回到 S2 的目标源码和输出。热更新还要核对撤销事务和源码摘要 |

S2 的 Qwen3 分隔符 ID 来自本地 `tokenizer_config.json`，依次为 151667 和 151668。只调整这两列的可选性，正常生成不强制选择任何预设答案。对应的业务约束是禁止输出控制分隔符，不保证模型不生成普通文本形式的分析。选择普通 token 的重归一化验收对比相同前缀下的概率质量，容差为 2e-5。选中 token、指定 token 的分数与同版本冷启动对照时，绝对误差阈值为 1e-6。空值和非有限分数无法证明屏蔽成功。

每个版本先显式清理前缀缓存，再发送 3 个带分数的请求及 1 个普通请求。英文手册问题为 232 个 token，完整重复一次并要求实际缓存命中增长，接着测试不同的中文输入。每次生成 8 个 token，温度 0，种子 42751。S2–S4 在正常请求完成后另做一次带 profiler 的普通生成。真实业务测试时间和 profiler 核验时间分开记录。两个 TP 秩缺一、记录缺失、同秩混有错误启动形状、冷启参考缺失或响应不一致，都不能通过。

### 路线和计时

| 路线 | 请求策略 | 计费 |
|---|---|---|
| cold | 每版完全重建独立进程，关闭两项功能 | 每个目标版的独立参考，含停止旧进程 |
| warm | 开启 Live Update 控制接口及内嵌权重服务，每步显式要求 restart | 实际换进程、权重服务重建和回退全部计入 |
| live | Live Update 开启，权重缓存关闭 | 尝试原地提交，按真实 PID 识别回退 |
| both | Live Update 和内嵌权重缓存同时开启 | 与 live 同样提交，检查权重服务 PID 是否留存 |

- S0 单列启动至就绪、启动至首次测试、启动至完成核验三个值。S1–S3 是三个真实改动。S4 单列撤销成本。累计开发等待将三个改动和一次撤销各计一次，不含 S0。
- `apply_s` 从提交或停止旧服务开始至可请求。每步 `test_s` 已包含 `apply_s`、缓存清理和四个业务请求。`verified_s` 进一步包含本地证据采集、适用的内核记录和在线检查。三者是累计时间，不能相加。跨路线离线评分和容器准备不计入。总等待另计 S0、额外核验与拒绝检查。
- 只有事务、实际进程复用、执行证据和参考输出均满足要求才计入原进程命中。即便一次重启后通过测试，也要单列回退。缺少有效版本时不发放整条链的加速比，失败和缺测仍保留。按同一条链的绝对节省秒数和冷启耗时除以实验耗时报告。
- 热更新在 S3 后提交相同内容，并尝试准备有语法错误的改动。检查服务摘要、更新次数与撤销槽保持不变，再撤销 S3。这两个预期拒绝不是成功改动。它们验证提交前拒绝及撤销槽，不能替代提交中断后的自动恢复验证。

## 历史兼容

历史适配使用独立归档 `inputs.zip`，SHA-256 为 `e5e79bb2f6b94ff1f063e8767d1859f48faaca9da145c8078083227b9a143b0c`。此文件体积较大，单独提供。下列操作不提交作业。

```bash
python3 -B history.py inventory --archive "$HISTORY" --published "$RELEASE" --output history-review
python3 -B history.py extract --archive "$HISTORY" --pr 55910 --step 4 --output original-55910-4
python3 -B history.py stage --archive "$HISTORY" --source release --published "$RELEASE" --pr 49563 --output "$Q_RELEASE"
python3 -B history.py stage --archive "$HISTORY" --source archived-dual --pr 55910 --output "$Q_ARCHIVE"
```

历史打包后，按同样的 `gpu.sh` 命令运行，独立指定作业时间，使用 `history_score.py RESULTS --output DEST` 判分。完整历史可能比试点更长。校验清单见 [原分母](data/history/inventory.json)、[205 个状态](data/history/states.csv) 和 [历史适配差异](data/history/archived_replay.csv)。

- `native` 恢复原始历史 Python 包。36 个父版本与 169 次提交共 205 个状态，其中 146 个修改了推理包，共 432 个文件变更。另外 23 个提交仍留在轨迹中，不计入有效修改。
- `release` 要求改动在已发布源码上逐字节匹配旧文件或命中唯一的完整三行上下文。已合入的轨迹允许先按反序还原，并要求正向重放后精确恢复原树。在这项保守规则下，49563、55095、53054 这三条轨迹共 10 步可以完整生成。其余 33 个首冲突和后续 103 步留在分母里。源码可移植性不代表能启动、能触发或能热更新。
- `archived-dual` 对 36 条历史轨迹保留旧版适配层，适合复查原始请求与接口。该模式明确记录旧适配版本，结果不能标为合并版 3d80e49b 的实测。历史包中的测试辅助文件不作为推理代码改动。
- 默认只核对源文件和普通业务回归。函数名出现在监测记录中、普通生成成功或没有源码变化，都不会被自动认定为触发。提供 `--checks checks.json` 才能针对指定步骤做行为判断。该 JSON 以归档原始步骤号为键，值包含 `purpose`、非流式 `/generate` 的 `request`、响应字段路径数组 `path`、`expected` 和可选的 `previous`。同一请求在每版都要执行，目标前后值必须不同，且与冷启动一致。无断言的步骤仍保留为未验证。

## 离线测试

```bash
python3 -B -m unittest discover -s tests -v
python3 -B cpu_check.py --published "$RELEASE" --model "$BENCH_MODEL"
```

第一条命令另需 `requests`、`psutil`。它使用离线夹具检验主循环、失败计费、冷启数据损坏、未命中、混合线程块、缺秩和缺版本等情况。第二条另需 CPU PyTorch 与 msgspec。它用实际源码函数体测试评分、分隔符和未改动的分支，并在给定阶段记录的前提下调用真实规划器。夹具不计入任何真机速度或覆盖率。

## 原始状态与同状态评分

长提示试验中发现，独立冷启动自身在未命中与命中 192 个 token 的两次相同请求上也可能生成不同的换行。为区分缓存状态影响与改写影响，分析始终将每条请求与**同作业、同源码版本、同输入次序、同缓存状态**的独立冷启动配对。既不按答案挑选对照，也不放宽分数容差。

- `cross_prefix.csv` 单列同一服务内首次与重复请求的差异，记录首个不同位置、两侧 token ID 和此前共有生成前缀的分数差。两种状态的输出不同是一条告警。没有实际命中仍然失败。
- `matched_prefix.csv` 逐条对照三条实验路线和冷启。每条路线有 15 个打分请求、5 个普通请求和 3 个 profiler 请求。每轮最多 69 个配对，首次只比首次，复用只比复用。内核和事务还有额外门槛，不能仅凭此表认定热更。
- `kernel.csv` 逐秩保留目标内核、线程块、调用次数和原始 trace 文件摘要。以 argmax 主内核为准，固定 256 线程的 finalize 内核不算。`controls.csv` 列出两次预期拒绝的实际结果。
- `raw_complete` 要求 start 与 end 各一次且位于首尾，五个 begin 与 step 依次成对，结束状态完整。`raw_failed` 是原始 end 的失败标记，`raw_pass` 要求原始完成且没有失败。原采集器曾把跨状态输出不同记为问题，`reclassified_steps` 单列能从原始记录证实的此类步骤。只有这些告警可以解释原始 failed=true。
- `aligned_valid` 同时要求终态有效、版本和 PID 连贯、每一步行为和内核证据通过、拒绝检查和撤销满足预期。缺失最后一个 end、失败原因不明或错误记录中还有其他问题，都不报告整条路线加速。程序会保留失败步骤花费的时间。

将一个完整作业打包供独立复核时，可选择运行下方命令。包中不重复分发模型和发布版源码。解包后将匹配的 `both.tgz` 放在根目录，先核对 `CHECKSUMS.txt` 和 `SHA256SUMS`，再用本基准的评分器处理解包后的 `results/JOB` 目录。

```bash
python3 -B archive_run.py "$Q/results/${job%%;*}" --output "$SHARED_RESULTS/job-${job%%;*}.zip"
```
