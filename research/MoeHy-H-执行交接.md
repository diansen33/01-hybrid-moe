# MoeHy H · 执行端交接

远端已部署，尚未启动。使用挂载原网盘的 16 卡 BI-V150 环境。直接运行以下命令一次。

```bash
cd /private/aiinfra/level2/hybrid-moe || exit 1
kit=logs/moehy-h-kit-1228
log=$(mktemp logs/h-launch-XXXXXXXX)
nohup flock -n -E 73 logs/ep16-device.lock bash "$kit/launch_h.sh" >"$log" 2>&1 </dev/null &
echo "PID=$! launch=$log"
```

查看 `cat "$log"` 的 H output 路径，在同一个终端执行下方命令。锁冲突退出码 73，若没有输出目录先查锁和启动日志。禁止并行占卡。

```bash
d=$(awk '/^H output /{print $3}' "$log")
test -n "$d" && tail -n 12 "$d/driver.log"
```

默认约 45–65 分钟，反序后约 75–95 分钟。含 24 槽两序、TP4 首编译和四副本时预留 2–3 小时。4 小时硬上限。执行端负责监控。各窗口用不同 cache_salt，真实请求、贪心、自然 EOS、BF16、同步 eager、Fixed-4、最少在途。原生 SGLang 负责准入，不用安装新推理框架。

## 驱动自动顺序

1. **H1** 检查设备进程、服务与通信端口。双 TP8/EP8 每端物理 24、显存比例 0.55，KV 65536、Mamba 256。Mixed 校准 41–120 按 0.70 预热。用原生 set_internal_state 切换 pp_max_micro_batch_size。原 mixed-test-400.jsonl 以 0.630 做 20→22，两端至少一端实际 Decode 超 20 且候选占优才反序。
2. **H3** 若 22 两序都占优、达标仍低于 90%、总 tok/s 不降且每端均触及 22 并出现排队，追加 22→24，按相同条件反序。若当前候选两序均占优且均通过，追加一次 0.665 长窗。未确认的档位不继续扩大。
3. **H2 独立筛选** H1 无收益或不确定仍继续。复用已排空的双副本端口 31080 单独测 TP8 的 20 槽，再关双副本启动单 TP4/EP4 的 10 槽。TP4 首次尝试静态比例 0.75、KV 32768、Mamba 128。两端各用相同 Mixed 校准前 40 条，以 2 req/s 压满，预热一次再计一次。短测只筛选总 tok/s，含排空，不能当服务容量。
4. **H4** 两窗无计分编译、实际峰值分别达到 20/10，且 TP4 总 tok/s 超过单 TP8 一半，才启动四副本。预热后以 0.630 跑原 400 条，与 H1 首次双 20 比较。两布局均为 40 个逻辑槽，总 KV 131072、Mamba 512。物理上限和显存比例不同，报告实际分配。单次筛选不决定换基线。

**占优规则** 两臂均可判定，候选达标请求/s 严格增加，联合达标率与达标 tok/s 不降，首包 P95 和超过 3 秒间隔的请求数不增加，且不从通过退到失败。主门沿用 TTFT≤3 秒、平均 TPOT≤500 ms，至少 90% 达标，队列未触发增长判据，无失败和计分编译。指标互有得失时保留两点，交回负责人判断。计分污染不自动补跑。

## 回交

出现启动失败、显存不足、异常响应、控制接口拒绝或设备冲突，停止并保留完整堆栈和服务日志，不改预算重试。每段退出检查 driver.log 和 launch.log。正常结束以 H completed、锁释放及设备无残留为准。

```bash
ixsmi
flock -n logs/ep16-device.lock echo free
test -n "$d" && tar -czf "$d.tar.gz" "$d" "$log"
```

回收整包至本机 remote_pull_日期，按批次终态写入记录.md。逐窗交付 admission.json、summary.json、capacity.json、clock.json、requests.jsonl、计分清单及服务日志，报告 201–300 条拥塞段和整窗差异。按真实峰值、超 20/22 轮数、排空、编译、长停顿和两种达标吞吐解释触发情况。未经确认不扩到新数据或动态调度。

本机 [启动包](moehy-h-kit-1228.tar.gz) 含九个入口和依赖文件。若迁移到另一份完整环境，在项目根目录新建 logs/moehy-h-kit-1228 并将包解到其中。仍需原 serving-corex500、模型、datasets/eval/manifests、可写 Triton 缓存以及 logs/moehy-f-budget-1226 下的 policy 及其软链和 steps.json。
