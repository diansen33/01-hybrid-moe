# M4-P0 MTP-off Reference 稳定性报告

**版本：** 2026-12-08\
**范围：** Qwen3.6-35B-A3B，BI-V150 × 16，平面 EP16，全 forward mode FP32 attention TP / MoE 归约 overlay，
`mem-fraction-static=0.6`，贪心 24 token，原 Prompt IDs 与到达序列。\
**对象：** `zh_qa` spaced 请求 1/5 的零基索引 6；`code_review` 索引 9 只记录、不扩查。\
**本轮未改动：** Runtime、Kernel、LM Head、Controller、归约代码；只读日志与既有探针 dump。

## 1. 证据来源

| 批次 | 时间 | probe | pair | 负载 | 臂 |
| --- | --- | --- | --- | --- | --- |
| `qwen35-m4-p0-20261208-193829-gate` | 19:38 | 0 | 1 | spaced + burst | fixed0 / fixed2 / fixed4 / adaptive |
| `qwen35-m4-p0b-20261208-195430-gate` | 19:54 | 0 | 0 | spaced + burst | 同上 |
| `qwen35-m4-p0b-zhqa-20261208-214920` | 21:49 | 1 | 0 | spaced | fixed0 / fixed4 |
| `qwen35-m4-p0b-zhqa-both-20261208-215656` | 21:56 | 1 | 0 | spaced + burst | fixed0 / fixed4 |
| `qwen35-m4-p0-gate-repro-20261208-220424-gate` | 22:04 | 0 | 0 | spaced + burst | 四臂 |
| `qwen35-m4-p0c-ids-20261208-230440` | 23:04 | 1（`M4_TRACE_SCOPE=norm`） | 0 | spaced | fixed0 × 3 |

所有批次在同一实例、同一 boot ID、同一 overlay 上完成。探针批的数值证据为
`<arm>/numeric/m4-numerics-spaced-{1,5}/` 下的 `*.decode`（全部 boundary + `m4_logits:out`）、
`*.logits`（整流批词表）与 `*-v5.logits`（Verify 目标请求 5 个节点）。

## 2. 跨批次 Token 对照（零基索引 6）

| 批次 | probe | 臂 | spaced req1 | spaced req5 | burst req1 | burst req5 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 193829 | 0 | fixed0 | 12 | 6027 | 6027 | 6027 |
| 193829 | 0 | fixed2 / fixed4 / adaptive | 6027 | 6027 | 6027 | 6027 |
| 195430 | 0 | fixed0 | 12 | 12 | 6027 | 6027 |
| 195430 | 0 | fixed2 / fixed4 / adaptive | 6027 | 6027 | 6027 | 6027 |
| 220424 | 0 | fixed0 | 12 | 12 | 6027 | 6027 |
| 220424 | 0 | fixed2 / fixed4 / adaptive | 6027 | 6027 | 6027 | 6027 |
| 214920 | 1 | fixed0 / fixed4 | 6027 | 6027 | — | — |
| 215656 | 1 | fixed0 / fixed4 | 6027 | 6027 | 6027 | 6027 |

- **修正：** 先前 `记录.md` 记的 195430 `fixed0` req5 为 6027，实际原始 SSE 为 **12**。该批两条 spaced `zh_qa` 都是 12。
- `fixed0` 只在 spaced 负载的索引 6 出现 12；burst 三次全为 6027。
- 三个 MTP 臂在全部批次、两种负载、两个请求上恒为 6027。
- 级联范围固定：索引 6、7、8 不同，索引 9 起重新一致（`3709, 96365, 98298` 尾部相同），24 token 全部完成。

## 3. 采样前 logits 对照（prefix 6，position 49）

| 采集 | 模式 | 实际行数 | 目标行 | `logits[12]` | `logits[6027]` | Top-1 | Top-2 | Margin |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| 214920 + 215656 spaced-1 | Decode | 4 | 1 | 24.875 | 25.0 | 6027 | 12 | 1 ULP |
| 214920 + 215656 spaced-5 | Decode | 7 | 4 | 24.625 | 25.0 | 6027 | 12 | 3 ULP |
| 214920 + 215656 spaced-1 | Verify w5 | 未记录 | node0 | 24.875 | 25.0 | 6027 | 12 | 1 ULP |
| 214920 + 215656 spaced-5 | Verify w5 | 未记录 | node0 | 24.875 | 25.0 | 6027 | 12 | 1 ULP |
| p0c rep1/rep3 spaced-1 | Decode | 3 | 1 | 24.875 | 25.125 | 6027 | 12 | 2 ULP |
| p0c rep1/rep3 spaced-5 | Decode | 3 | 1 | 24.75 | 25.0 | 6027 | 12 | 2 ULP |
| p0c rep2 spaced-5 | Decode | 3 | 1 | 24.625 | 24.625 | 12 与 6027 并列 | — | 0 ULP |

- `|x| ∈ [16,32)` 时 BF16 ULP = `2^-3` = 0.125，因此上表 24.875 与 25.0 相差 1 ULP，24.625 与 25.0 相差 3 ULP。
- 两个候选在 prefix 6 的 Top-2 就是 `{6027, 12}`，没有第三名插入；除 p0c `rep2` 的精确并列外，Top-1 在图示组成的每一份记录里都是 6027。
- Verify dump 只保存目标请求 `start:start+5` 的节点，未落整批行数，故 Verify 的实际行数一栏缺失。

## 4. 同 Shape 重复性（结论：逐位可复现）

214920 与 215656 是两次独立服务启动，spaced 负载的逐批组成相同（`spaced-0..3` 与 `spaced-1..7`）。
对两个目标请求的全部 12 个 Decode 步（prefix 1–6 × 2 个请求）比较：

| 对象 | 结果 |
| --- | --- |
| LM Head 输入（`model.norm:out`，BF16） | 12/12 步逐位相同，`ndiff=0`，`max_abs=0` |
| `m4_logits:out` 目标行 | 12/12 步相同 |
| prefix 6 Decode 词表 dump（248320） | 全向量相同 |
| 最终输出 24 token | 相同（6027 路径） |

结论：给定完全相同的批组成与行序，MTP-off Decode 是确定性的。跨批次的可重复差异不能归因于 kernel 非确定性或状态残留。

## 5. 不同 Shape 的差异（同一 Prompt、同一 6 token 公共前缀）

4 行批（`spaced-0..3`，目标行 1）对 7 行批（`spaced-1..7`，目标行 4）：

| 指标 | 4 行 | 7 行 |
| --- | ---: | ---: |
| 首个不同 boundary | `layers.4.post_attention_layernorm:in`，549/2048，max 2.4e-4 | — |
| 不同 boundary 数（共 1454） | 1237 | — |
| LM Head 输入 `model.norm:out` | 基准 | 1865/2048 不同，max 0.2900390625 |
| 目标行 logits（248320） | 基准 | 219599 项不同，max 0.265625 |
| `logits[12]` | 24.875 | 24.625 |
| `logits[6027]` | 25.0 | 25.0 |
| 首个不同 boundary（prefix 1–6） | `layers.3.post_attention_layernorm:in`（p1）/ `layers.4.linear_attn.out_proj:in`（p2–p5）/ `layers.4.post_attention_layernorm:in`（p6） | — |
| 专家 ID 变化（`mlp.topk:out[ids]`） | — | l13 3/8、l19 3/8、l23 3/8、l30 3/8、l20 2/8、l25 2/8、l33 2/8、l14 2/8 |
| 路由 logits 变化（`mlp.gate:out`） | — | l4：5/256，max 0.03125 |

差异不是单点舍入：上游 1 ULP 级扰动进入 router 后，在近并列的专家位上改变了 top-8 选择，
使 MoE 分支从该层起走不同专家组合，最终在 LM Head 输出上形成 1–2 ULP 的整体位移。
这解释了为何同一 token 位置在不同批组成下 margin 会从 1 ULP 变到 3 ULP。

## 6. Decode 与 Verify 的差异

- `fixed4` 的 Verify 宽度固定 5，目标节点 0 的 `logits[12]=24.875`、`logits[6027]=25.0`、Top-1 为 6027，
  与 4 行 Decode 逐值相同；4 请求批与 7 请求批的 Verify 记录都给出同一组数值。
- 因此在本采样到的组成下，Decode 与 Verify 一致；MTP 臂与 Decode 的差异只出现在 Decode 取到 12 的那些运行。
- Verify 的 `committed == accepted_drafts + 1`、KV/GDN 提交与请求归属在探针批与 220424 结构检查中均通过。

## 7. 探针开启与关闭的差异

| probe | spaced 结果 | 次数 |
| --- | --- | --- |
| 0 | 12 / 12 / 12（req1），12 / 6027 / 12（req5） | 195430、220424、193829 |
| 1 | 6027（两个请求） | 214920、215656 |

相关性存在，但不能归因为探针改变算术：探针只加 forward hook 与落盘。
真正变化的是批组成——探针批在 prefix 6 上是 4 行与 7 行，且每一份组成内的两次运行逐位相同（第 4 节）。

### 7.1 p0c 补采：12 侧组成已拿到，且是精确并列

`logs/qwen35-m4-p0c-ids-20261208-230440`，`fixed0` 单臂、权威 spaced 负载、`M4_NUMERIC_PROBE=1` +
`M4_TRACE_SCOPE=norm`（只落 LM Head 输入与 logits），3 次独立服务启动（`rep1` 23:04:40、`rep2` 23:07:54、
`rep3` 23:11:09，每次约 3 分钟后正常退出）。

| rep | spaced req1 输出[6] | spaced req5 输出[6] | spaced-5 prefix6 实际行数 | `spaced-5` `logits[12]` / `logits[6027]` |
| --- | ---: | ---: | --- | --- |
| rep1 | 6027 | 6027 | 3（目标行 1） | 24.75 / 25.0 |
| **rep2** | 6027 | **12** | 3（目标行 1） | **24.625 / 24.625** |
| rep3 | 6027 | 6027 | 3（目标行 1） | 24.75 / 25.0 |

对 rep2 的 prefix 6 做全词表最大值检查（248320 维）：

- `rep1` / `rep3`：词表最大值 25.0，命中的 ID 集合为 `{6027}`，`12` 为 24.75（**2 ULP**）。
- `rep2`：词表最大值 24.625，命中的 ID 集合为 **`{12, 6027}`**，两者数值完全相等（**0 ULP**）。
- 两侧第三名远在 19.5 以下（20 ULP 之外），不存在第三方插入。

因此 rep2 的 `12` 不是「6027 被压到下面」，而是**两个候选在 BF16 上落成精确相等**，
最终取哪个由 argmax/采样在等值上的取值顺序决定。这解释了为什么同一配置可以通过/不通过严格门：
是否翻转取决于该步的批组成能否把 2–3 ULP 的间距压到 0。

同 rep 内组成与数值的关系（`spaced-5`，prefix 1–6）：

| 对象 | rep1 | rep2 | rep3 |
| --- | --- | --- | --- |
| 行数序列（p1→p6） | 3,3,3,2,3,3 | 3,3,**2**,2,3,3 | 3,3,3,2,3,3 |
| LM Head 输入摘要（p6） | `1e55a4da…` | `68320c1a…` | `1e55a4da…` |
| `spaced-1` 六步摘要 | 三 rep 完全一致 | 同左 | 同左 |

`spaced-1` 三 rep 逐位相同（`cfe15947…`，6027 领先 2 ULP），`spaced-5` 只有 rep2 在 prefix 3 的批行数从 3 变 2，
此后每一前缀都产生不同摘要，并在 prefix 6 收敛到并列。**同组成 → 逐位相同；组成变 → 0–3 ULP 位移**，
两者同时成立，没有第三类行为。

**结论（补上第 7 节原缺口）：** 12 侧组成已采到数值快照，且它不是「另一种数值」，而是同一位置在 2 ULP 内塌缩成精确并列。
歧义的性质是「等值候选的顺序不唯一」，而非「参考实现对同一输入给出不同答案」。

## 8. 结论

1. MTP-off Decode 在本例中**不是绝对参考**：同一 Prompt、同一 6 token 公共前缀、同一位置，在合法批组成下会产生不同 Top-1（12 与 6027 都被观察到）。
2. 同组成下逐位可复现，跨组成有 0–3 ULP 位移，并在专家近并列处改变路由；不存在 kernel 非确定性证据。
3. `zh_qa` 索引 6 的两候选在 p0c `rep2` 中达到**精确并列**（`logits[12] == logits[6027] == 24.625`，词表最大值只有这两个），
   因此该位置的取值由等值顺序决定，而不是由某次计算的正确性决定。级联仅到索引 8，索引 9 起自动收敛，适合作为「有证据的歧义位置」单独报告。
4. `code_review` 索引 9（9417→1141，级联到输出末尾且不收敛）只在 195430 的 `fixed2` 出现，193829 与 220424 未复现；保持严格，不并入歧义。
5. 仍缺：LM Head kernel 名（`lm_head` 位于 `LogitsProcessor` 内，不在 `runner.model` 的模块树中，本轮钩子未覆盖）；
   以及「使其塌缩到 0 ULP 的那个前缀 3 批组成」为何在该次启动中变成 2 行——这属于调度侧到达时序，不影响本判定。

## 9. 定位关闭

`zh_qa` 索引 6 的数值定位到此关闭，后续性能批不再为它单独取证。关闭时固定的事实：

| 项 | 冻结内容 |
| --- | --- |
| Prompt | `zh_qa` 请求 1 与 5 的原 Prompt IDs，共同前缀 `[95772, 96533, 96112, 101755, 9616, 82139]` |
| 位置 | spaced 负载、零基索引 6、prefix 6、position 49 |
| 候选集合 | `{12, 6027}`，MTP-off 自身实际观察到的两个 Top-1；集合外任何取值仍判失败 |
| 数值边界 | `rep1`/`rep3` 为 2 ULP（`24.75` vs `25.0`），`rep2` 为 0 ULP 精确并列；`|x|∈[16,32)` 时 ULP=0.125 |
| 级联 | 索引 6、7、8 可不同，索引 9 起必须重新一致；超出该范围的分歧按严格不一致计 |

**不宣称逐位一致。** 本轮只证明「同一批组成逐位可复现」，以及「不同组成之间存在 0–3 ULP 位移并可改变该位置的 Top-1」。
不同执行形状（4 行、7 行、2–3 行 Decode、Verify 宽度 5）给出的 `logits[12]` 覆盖 `24.625 / 24.75 / 24.875` 三个值，
`logits[6027]` 在旧批为 `25.0`、在 p0c `rep2` 为 `24.625`；跨形状的 LM Head 输入与整词表 logits 都不同。
因此本报告不支持「所有形状数值相同」，只支持「同形状可复现 + 该位置候选集合不唯一」。

**未变项。** 全 forward mode FP32 attention TP / MoE 归约 overlay、`mem-fraction-static=0.6`、平面 EP16、Adaptive 候选 `[2,4]`、
Runtime / Kernel / LM Head / Controller 均未改动；`install_sglang_online_experts.py --check` 在开跑前复验为全部 UNCHANGED。
