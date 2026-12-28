# 本轮试点 · Qwen3 双卡连续开发

作业 3899295。本轮实际执行顺序为 逐版冷启 → 权重缓存暖重启。结果只覆盖以下试点，历史 36 条轨迹另列。

发布版 `3d80e49b30d2`。四条路线使用相同的本地 Qwen3-0.6B 模型和两张卡。每条路线从独立的空应用编译缓存起步，路线内连续运行。

每次操作从提交或停止旧服务开始计时，直到三次打分请求和一次普通生成完成。三个改动与一次撤销合计为开发等待。全程额外验证包括各版本读取已安装源码、核对进程、抓取内核记录和验证请求的开销，含首次启动后的核验。拒绝检查单列。计时单位为秒。

| 路线 | 首启至首测 | 三次改动 | 撤销 | 开发等待 | 全程额外验证 | 拒绝检查 | 含首启和验证的总等待 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 逐版冷启 | 118.00 | 184.73 | 60.14 | 244.88 | 0.83 | 0.00 | 363.71 |
| 权重缓存暖重启 | — | — | — | — | — | 0.00 | — |
| Live Update | — | — | — | — | — | 0.00 | — |
| Live Update 与权重缓存 | — | — | — | — | — | 0.00 | — |

## 本轮试点的运行终态

原始完成表示事件从 start 到 end 完整、有序，每个 begin 都有唯一对应的 step。原始失败保留运行器的 failed 标志。仅当两次实际请求的缓存状态不同且输出确有分歧时，跨状态告警可以解释该标志。缺少终态、控制失败或其他异常均不得计算整条路线的加速。

| 路线 | 原始完成 | 原始失败 | 原始通过 | 已证实跨状态告警 | 同状态验收通过 | 终态异常 |
|---|---|---|---|---:|---|---|
| 逐版冷启 | 是 | 是 | 否 | 5 | 是 | — |
| 权重缓存暖重启 | 否 | — | 否 | 0 | 否 | missing, repeated or unordered begin/step / failure event / missing, malformed or misplaced end |
| Live Update | 否 | — | 否 | 0 | 否 | missing, repeated or unordered begin/step / missing or duplicate start / missing, malformed or misplaced end |
| Live Update 与权重缓存 | 否 | — | 否 | 0 | 否 | missing, repeated or unordered begin/step / missing or duplicate start / missing, malformed or misplaced end |

## 有效测试与节省时间

| 路线 | 三步有效 | 原进程命中 | 降级整服重启 | 降级重建工作进程 | 开发节省秒数 | 含首启和验证节省秒数 | 开发加速比 | 全程加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 逐版冷启 | 3/3 | — | 0 | 0 | 0.00 | 0.00 | 1.00 | 1.00 |
| 权重缓存暖重启 | 0/3 | — | 0 | 0 | — | — | — | — |
| Live Update | 0/3 | 0 | 0 | 0 | — | — | — | — |
| Live Update 与权重缓存 | 0/3 | 0 | 0 | 0 | — | — | — | — |

加速比用同作业逐版冷启时间除以对应路线的时间。开发口径包括三次改动和一次撤销，全程口径还包括首启、额外核验和拒绝检查。

冷启每一步都用独立进程，关闭两项功能，提供该版请求的对照结果。冷启自身只作参考。统计逐位 token、文本、缓存状态、生成分数与指定 token 分数，绝对误差阈值 1e-6。首启与修改都使用同一模型和批次参数。

首次使用和复用都验证候选评分。屏蔽推理分隔符后，按被移除的概率质量独立核对正常 token 的重新归一化，误差阈值 2e-5。内核步骤和撤销必须在两个 TP 秩的实际记录中看到预期的线程块大小。无变化、语法错误、跳过和未验证情况不计入有效命中。计时只代表本次顺序试验。

## 每步证据

评分、分隔符与普通 token 数值见 [分数明细](features.csv)。逐秩核对记录见 [内核启动明细](kernel.csv)。相同源码、错误源码和撤销槽的检查见 [拒绝明细](controls.csv)。

| 路线 | 步骤 | 实际动作 | 图动作 | 原进程命中 | 通过 | 累计开发等待 | 说明 |
|---|---|---|---|---|---|---:|---|
| 逐版冷启 | S0 | startup | — | — | 通过 | 0.00 |  |
| 逐版冷启 | S1 | cold_restart | — | — | 通过 | 60.41 |  |
| 逐版冷启 | S2 | cold_restart | — | — | 通过 | 120.67 |  |
| 逐版冷启 | S3 | cold_restart | — | — | 通过 | 184.73 |  |
| 逐版冷启 | S4 | cold_restart | — | — | 通过 | 244.88 |  |
| 权重缓存暖重启 | S0 | missing | — | — | 未通过 | — | [Errno 122] Disk quota exceeded |
| 权重缓存暖重启 | S1 | missing | — | — | 未通过 | — | not run or incomplete |
| 权重缓存暖重启 | S2 | missing | — | — | 未通过 | — | not run or incomplete |
| 权重缓存暖重启 | S3 | missing | — | — | 未通过 | — | not run or incomplete |
| 权重缓存暖重启 | S4 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update | S0 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update | S1 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update | S2 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update | S3 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update | S4 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update 与权重缓存 | S0 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update 与权重缓存 | S1 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update 与权重缓存 | S2 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update 与权重缓存 | S3 | missing | — | — | 未通过 | — | not run or incomplete |
| Live Update 与权重缓存 | S4 | missing | — | — | 未通过 | — | not run or incomplete |

原始计时包括实际回退成本。任一步无法验证时，不给出整条路线的加速比。未完成或失败尝试的耗时见 [步骤记录](steps.csv) 和 [汇总表](lanes.csv)。如果写入证据文件时发生错误，另从该作业标准输出提取失败记录。绝不据此补记成功。

## 两种前缀对照

同一服务里，首次请求与缓存命中请求的模型输入状态不同。这里单列其输出变化。初版作业 3899295 将这种变化报为错误，复核时保留原始状态并单列已确认的告警。后续两次完整作业在采集时直接保留了告警。保留全部请求，不放宽分数阈值。没有实际命中或调用顺序不一致仍然失败。

| 路线 | 首次与复用的命中数 | 跨状态 token 变化次数 | 首次分歧位置和 token ID |
|---|---|---:|---|
| 逐版冷启 | 0 / 192 | 5/5 | 第 6 位，1447 → 510 |
| 权重缓存暖重启 | — | 0/0 | — |
| Live Update | — | 0/0 | — |
| Live Update 与权重缓存 | — | 0/0 | — |

独立冷启动按同版本、同请求顺序、同缓存命中数量逐条配对。首次只与首次比，重复只与重复比。普通请求和 profiler 请求核对文本和 token，打分请求还核对生成分数、指定列和平均值。

| 路线 | 首次通过 | 重复通过 | 新输入通过 | 普通生成通过 | profiler 请求通过 | 最大分数误差 |
|---|---:|---:|---:|---:|---:|---:|
| 权重缓存暖重启 | 0/5 | 0/5 | 0/5 | 0/5 | 0/3 | — |
| Live Update | 0/5 | 0/5 | 0/5 | 0/5 | 0/3 | — |
| Live Update 与权重缓存 | 0/5 | 0/5 | 0/5 | 0/5 | 0/3 | — |

可复查 [跨状态差异](cross_prefix.csv) 与 [同状态逐请求结果](matched_prefix.csv)。
