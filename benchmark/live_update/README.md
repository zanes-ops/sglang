# SGLang Live Update Benchmark v1

用同一条开发轨迹比较四种运行方式，测量**从提交修改到拿到有效测试结果的累计等待时间**。本分支包含五个 Live Update PR 合并后的[实测版本](https://github.com/zanes-ops/sglang/commit/3d80e49b30d2a4352a0763614b1fc68e310d2dc9)和 [PR 评审顺序](release/评审清单.md)。

[完整报告](报告.md) · [Excel 对照表](开发迭代对照.xlsx) · [复现方法](REPRODUCE.md) · [运行脚本](bench/) · [19 个外部候选](selection/swe-serve.csv) · [输入清单](selection/fixture-sources.csv)

## 实测结果

Qwen3-0.6B，B200 双卡，TP2。两轮采用相反顺序。每轮从相同的服务版本出发，增加输出评分、修改前向逻辑、调整 CUDA Kernel，最后撤销 Kernel 修改。

| 路线 | 三次修改和一次撤销 | 迭代加速 | 含首次启动及核验 |
|---|---:|---:|---:|
| 逐版冷启动 | 242.77 s | 1.00× | 361.19 s |
| Weight Cache 暖重启 | 138.24 s | 1.76× | 263.87 s |
| Live Update | 19.42 s | 12.50× | 139.26 s |
| Live Update + Weight Cache | 19.33 s | 12.56× | 148.60 s |

- 对照同版本、同前缀缓存状态的独立冷启动，138 组请求的 1,104 个生成位置全部匹配。两个 GPU 共核验 384 次 Argmax 主内核调用。
- 每次只改顶层 forward、保留 Decode 图的[专项对照](summary/plugin/summary.csv)中，官方插件的提交中位数为 0.86 s，Live Update 为 1.88 s。
- 加速比只适用于本次连续开发试点。历史轨迹移植、外部题库、离线条件判断与双卡实测分别报告。当前没有发布版 GLM-5.2 八卡成绩。

## 快速复核

```bash
git clone --single-branch --branch benchmark https://github.com/zanes-ops/sglang.git
cd sglang/benchmark/live_update
python3 -B verify.py
```

复核已有结果只需要 Python 3.12、Git 和本地临时空间。请保留分支历史。要重新启动 GPU 试验或生成其他用例，请看[运行手册](REPRODUCE.md)。

## 1. 以后按什么评

| 用途 | 固定集合 | 判据与当前证据 |
|---|---|---|
| 主结果 | 本地 Agent 试点，三次修改再撤销 | 四条路线，两轮顺序相反。首次启动、之后迭代、全程核验分列。已完成 GPU 验证。 |
| 正确性回归 | [CCX 原始十步](https://github.com/zanes-ops/sglang/tree/e541c6ff902f7a3e372113cd9c7d914810b719f3/benchmark/live_update/cold_start_equivalence) 的修订版 | 用输出变化证明发生替换，校验恢复和拒绝。该版本完成输入检查，整套 GPU 回归待执行。 |
| 较长的开发任务 | D1–D10，含诊断、采样修复、Triton、CUDA、撤销、解码 | 保留失败和回退，和主试点分开统计。已在当前版生成源码序列，以往实测属于历史版本。 |
| 外部代表性 | [SWE-Serve](https://github.com/NVIDIA/swe-serve) 中 [表 10](https://arxiv.org/html/2609.26777v1) 的 19 项服务任务 | 锁定 ID、task.toml 文件标识、原任务链接和运行状态。未运行官方评测。 |
| 更新边界 | [RSInfer 分类](selection/rsinfer.md)，12 项代码、7 项配置、1 项换权 | 三类单列。原生接口可用时保留最快可用接口。当前版生成了 12 项代码输入，未重跑 20 项。 |
| 覆盖面及移植 | [36 条轨迹、146 步和 15 项纯图条件回放](acceptance/README-history.md) | 分别报告移植成功、运行命中和结果一致性。原轨迹仅 3 条可完整直接移植。15 项只有给定录图证据的规划器验证。 |
| 同功能对照 | [官方前向插件](summary/plugin/summary.csv) | 只测顶层前向切换与撤销。已完成 GPU 对照，插件在该项更快。 |

## 2. 计分规则

1. 每个任务从首次可用版本出发。只给实际需要启动推理服务的测试计时。保存所有待测差异，包括失败尝试、临时日志、拒绝、回退和撤销。独立算子、阅读代码、Agent 思考和排队时间分开。
2. 同一轮用相同源码、模型、输入和设备依次比较逐版冷启、Weight Cache 暖重启、单独 Live Update、两者联用。基线关闭两项功能。每轮更换顺序，保持路线内缓存、隔离路线间缓存。元数据及依赖见各轮证据。
3. 主指标是提交测试到业务结果返回的累计墙钟时间，包含停服、重启、重录和必要回退。另列加上首次启动的等待，以及加上核验的总成本。按配对总耗时计算加速，禁止平均各步加速倍数。
4. 逐个目标版本独立冷启动。同提示、同缓存状态比较完整 token、文本和返回的分数。当前试点分数绝对误差阈值为 1e-6。未命中、缺少证据、拒绝均不算热更新成功。不同缓存状态发生的分叉单独披露。正确回退算功能通过，仍计作一次重启。
5. 冷启动目标分歧、缺失某一版本、进程只换了一部分或失去关键证据时，标注失败或未验证，不给完整路线加速。保留初次记录与重跑，禁止跨作业补齐。生产改动、撤销、拒绝三项分开计数。
6. 结果按任务和配置发布。四路线主试点曾测得单独 Live Update 迭代等待加速 12.50 倍，含首次启动和全部核验为 2.59 倍。两轮使用相同开发任务。该数字不能用于估计所有 Agent 的开发时间、整体命中率或外部套件成绩。

## 3. 选题与运行频率

- 日常开发可以只跑与修改有关的服务测试及受影响路径。汇报新版速度时再按固定输入完整跑配对。
- 对替换、提交、回滚或缓存机制的改动，加跑 CCX 正确性回归。S0 是起点。S1–S9 有 7 次提交和 2 次撤销，S10 验证合法但不兼容的签名，额外 syntax 验证语法错误。它们分别检查错误类别、源码摘要、服务可用性和撤销记录。每次从实际返回值和进程身份核对动作，不从耗时猜测。
- 扩充代表性优先试混合分块图回放、GLM-V 重复惩罚、评分接口的 token 与 embedding 混合输入。用同一条 Agent 的实际编辑和测试顺序进行四路线回放。先记录启动条件及命中断言，不能按规划器放行结果挑题。缺硬件、版本不符和回退仍留在清单里。采用本地移植时明确写出差异，评分与官方 Harbor 考核分开。
- 选题库包括 [当前版本服务测试索引](selection/service-test-index.csv)、[ISO-Bench](https://huggingface.co/datasets/ISO-Bench/ISO-Bench/blob/main/README.md) 和 [RSInfer 真实开发记录](https://github.com/open-agent-infra/RSInfer/blob/502a47ae650de0e687385711d2a744b38a0fd1c8/doc/rsi/2026-11-16-ds1017-hot-apply-time-saved.md)。366 个文件、475 个直接调用位置由 test/registered 静态扫描得到。不能将调用点折算为实际启动次数。独立 kernel 性能题单列。
- GLM-5.2 八卡验证扩展到权重加载和多次 Worker 重启的场景，另列与小模型的差异。此包没有该发布版的八卡实测。
- 增补任务可单列。改变旧题、计时范围、参考状态或通过条件时保留前一版，重新跑对应对照。

## 4. 本地核查

使用 Python 3.12，在本分支的 `benchmark/live_update` 目录运行。

```bash
python3 -B verify.py
python3 -B prepare.py
python3 -B selection/check_inputs.py
```

第一条重算两轮双卡试点和官方插件对照。第二条从 Git 还原被测源码，第三条检查 CCX、D1–D10 和 RSInfer 代码题的固定输入、Python 语法及源摘要，校验 SWE-Serve 的清单。它不会编译 CUDA、启动服务或运行外部评分。CCX 的 S10 使用已修订的合法签名，另构造一个语法错误。

[历史 CCX](selection/ccx.csv) 和 [历史 RSInfer 代码题](selection/rsa.csv) 是较早的 5ecf21a 复测记录。[更早四组汇总](selection/archive-totals.csv) 使用旧 PR8、PR9 等不同版本。保留它们用于追溯，不合并到当前结果。独立历史 36 条原始输入归档的校验方式见 [运行手册](bench/README.md#历史兼容)。
