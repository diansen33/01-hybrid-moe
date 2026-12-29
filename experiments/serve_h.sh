set -e
out=$1
replicas=$2
tp=$3
steps=4
physical=24
mem=0.55
if ((tp==4)); then physical=10; mem=0.75; fi
root=$PWD
source serving-corex500/activate.sh
export PYTHONPATH="$PWD/logs/moehy-f-budget-1226/policy:$root/serving-corex500/flagos-gems-5.4:$root/serving-corex500/flagos-sglang-deps:$root/experiments:$PYTHONPATH"
export SGLANG_FL_FLAGOS_BLACKLIST=broadcast_tensors SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
export HYBRID_MOE_KEEP_BF16=1 HYBRID_MOE_SGLANG_EP_TRITON=1 HYBRID_MOE_OOT_FALLBACK_IN_TREE=0 HYBRID_MOE_SGLANG_MOE_BACKEND=triton
export HYBRID_MOE_MTP_SYNC_SCHEDULER=1 HYBRID_MOE_SGLANG_EP_BUFFER_OPS=1 HYBRID_MOE_MTP_MEM_FRACTION=$mem
export M4_PAIR_VERIFY=0 M4_PACKED_CONTINUOUS=0
pids=()
trap 'kill -TERM "${pids[@]}" 2>/dev/null || :; wait' EXIT
set -x
for ((i=0;i<replicas;i++));do
 cores=$((tp*7/2))
 cpus=$((cores*i))-$((cores*(i+1)-1)),$((56+cores*i))-$((55+cores*(i+1)))
 CUDA_VISIBLE_DEVICES=$(seq -s, $((i*tp)) $(((i+1)*tp-1))) taskset -c "$cpus" bash serving-corex500/launch-qwen35.sh --tp-size $tp --ep-size $tp --port $((31080+i)) --nccl-port $((32080+i*100)) --max-running-requests "$physical" --max-total-tokens $((8192*tp)) --max-mamba-cache-size $((32*tp)) --speculative-algorithm NEXTN --speculative-adaptive --speculative-adaptive-config logs/moehy-f-budget-1226/steps.json --speculative-eagle-topk 1 --speculative-num-steps "$steps" --speculative-num-draft-tokens $((steps+1)) --skip-server-warmup --warmups moehy_prefill --mamba-radix-cache-strategy extra_buffer --mamba-track-interval 64 > "$out/server$i.log" 2>&1 &
 pids+=($!)
 echo $! >> "$out/pids"
done
wait -n
