#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Run from the built checkout. Stage snapshots outside it, with one cache per arm.
set -euo pipefail
mode=${1:-check}
case "$mode" in check|probe|route|ab|matrix|all) ;; *) echo 'Modes: check probe route ab matrix all' >&2; exit 2;; esac
kit=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$kit/../../.." && pwd -P)
cd "$repo"
py=${QSA_PYTHON:-$repo/.venv/bin/python}
[[ "$py" == /* && -x "$py" ]] || { echo 'Set QSA_PYTHON to the absolute .venv/bin/python path.' >&2; exit 2; }
run=(uv run --offline --no-project --python "$py" "$py")
base=6f7845a96382dea2f148166876b7a2de4cc1e91b
head=b298184d533eb4e31ecf1f3f6fe5461f961ba26a
if [[ -n "${QSA_OUTPUT_ROOT:-}" ]]; then
    mkdir -p "$QSA_OUTPUT_ROOT"
    export TMPDIR
    TMPDIR=$(cd "$QSA_OUTPUT_ROOT" && pwd -P)
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/qsa-h20.XXXXXXXX")
echo "Run directory: $out"
joint=ea452a9a3f7bcddbd49a77ecd5e83dbe15abd257
"${run[@]}" "$kit/prepare.py" "$out" "$mode"
[[ "$mode" != check ]] || exit 0
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the assigned four GPUs}"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] || exit 2
if [[ $mode != probe ]]; then
    : "${MODEL:?Set MODEL to the local Qwen4-35B-A3B-FP8 directory}"
    export MODEL
    MODEL=$(cd "$MODEL" && pwd -P)
    [[ -e "$MODEL/config.json" ]] || exit 2
    [[ -z "${VLLM_API_KEY:-}" ]] || { echo "Use a separate offline environment without an inherited API key"; exit 2; }
    sha256sum "$MODEL/config.json" "$MODEL/model.safetensors.index.json" >"$out/model.sha256"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_SERVER_DEV_MODE=0 VLLM_HOST_IP=127.0.0.1 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
export QSA_OUT_DIR="$out" QSA_MARKERS="$out/markers" PYTHONDONTWRITEBYTECODE=1
mkdir "$QSA_MARKERS"
nvidia-smi topo -m > "$out/topology.txt"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,uuid,driver_version,power.limit --format=csv > "$out/devices.csv"
export PYTHONPATH="$out/joint:$kit${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}"
cd "$out/joint"
"${run[@]}" "$kit/device_check.py" | tee "$out/environment.log"
if [[ $mode == probe || $mode == all ]]; then
    timeout -k 20 600 "${run[@]}" "$kit/fixed_cd.py" 2>&1 | tee "$out/fixed_cd.log"
    for pair in cd ad; do
        QSA_COMPARE="$pair" timeout -k 20 600 "${run[@]}" "$kit/scored.py" 2>&1 | tee "$out/scored_$pair.log"
    done
    [[ $mode != probe ]] || exit 0
fi
stop() {
    if [[ -n "${server:-}" ]]; then
        kill -TERM -- "-$server" 2>/dev/null || true
        for _ in {1..45};do
            kill -0 -- "-$server" 2>/dev/null || break
            sleep 1
        done
        if kill -0 -- "-$server" 2>/dev/null; then
            echo "Server group $server still active. Further runs cancelled." >&2
            trap - EXIT
            if [[ -n "${sampler:-}" ]];then kill "$sampler" 2>/dev/null || true;fi
            exit 3
        fi
        wait "$server" 2>/dev/null || true
        server=
    fi
    if [[ -n "${sampler:-}" ]];then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
        sampler=
    fi
}
trap 'stop' EXIT
trap 'exit 130' TERM INT
case "$mode" in
    route) boots=(diagnostic) ;;
    ab) boots=(p3 j3 j4 p4) ;;
    matrix) boots=(u3 p3 j3 j4 p4 u4) ;;
    all) boots=(diagnostic u3 p3 j3 j4 p4 u4) ;;
esac
graph='{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8192,16384],"max_cudagraph_capture_size":16384}'
for boot in "${boots[@]}"; do
    source_sha="$head"
    attention='{"indexer_kv_dtype":"bf16","qsa_prefill_indexer_sharding":true,"qsa_prefill_token_sharding":true}'
    case "$boot" in
        diagnostic) arm="diagnostic" ;;
        u*) arm="main"; source_sha=$base; attention='{"indexer_kv_dtype":"bf16"}' ;;
        j*) arm="joint"; source_sha=$joint ;;
        p*) arm="pr" ;;
    esac
    cd "$out/$arm"
    export PYTHONPATH="$PWD:$kit${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}"
    export XDG_CACHE_HOME="$out/cache-$arm" TRITON_CACHE_DIR="$out/cache-$arm/triton"
    export TORCHINDUCTOR_CACHE_DIR="$out/cache-$arm/inductor" CUDA_CACHE_PATH="$out/cache-$arm/cuda"
    echo "Starting $boot ($arm) $(date -Is)" | tee -a "$out/runs.log"
    "${run[@]}" "$kit/device_check.py" | tee "$out/$boot.log"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu,clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits -l 3 >"$out/$boot-gpus.csv" &
    sampler=$!
    setsid "${run[@]}" -c 'from vllm.entrypoints.cli.main import main; main()' serve "$MODEL" \
        --served-model-name qwen4-qsa --host 127.0.0.1 --port 18061 \
        --tensor-parallel-size 4 --distributed-executor-backend mp \
        --dtype bfloat16 --kv-cache-dtype auto --trust-remote-code \
        --language-model-only --enable-prefix-caching --enable-chunked-prefill \
        --attention-config "$attention" --max-model-len 132096 \
        --max-num-batched-tokens 16384 --max-num-seqs 4 --gpu-memory-utilization 0.78 \
        --disable-flashinfer-autotune --enable-prompt-tokens-details \
        --generation-config vllm --compilation-config "$graph" \
        >"$out/$boot-server.log" 2>&1 &
    server=$!
    ready=0
    for _ in {1..450}; do
        kill -0 "$server" 2>/dev/null || break
        if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:18061/health >/dev/null 2>&1; then
            ready=1;break
        fi
        sleep 2
    done
    if [[ "$ready" != 1 ]]; then tail -35 "$out/$boot-server.log";exit 1;fi
    if [[ $boot == diagnostic ]]; then
        touch "$out/ready"
    else
        timeout -k 20 1500 "${run[@]}" "$kit/bench_main_ab.py" --arm "$arm" --run "$boot" --source "$source_sha" --output "$out/$boot.json" |tee -a "$out/$boot.log"
        timeout -k 20 300 "${run[@]}" "$kit/eval_stacked.py" "$out/$boot-eval.json" |tee -a "$out/$boot.log"
    fi
    timeout -k 20 300 "${run[@]}" "$kit/quality.py" "$out/$boot-quality.json" |tee -a "$out/$boot.log"
    stop
    for kind in PIECEWISE FULL; do
        if ! grep -Eq "Capturing CUDA graphs \($kind\):[[:space:]]*100%" "$out/$boot-server.log"; then
            echo "Inspect $boot-server.log to confirm $kind graph capture" >&2
        fi
    done
    if [[ "$boot" == diagnostic ]]; then
        for rank in 0 1 2 3; do
            for path in directed local_gate_direct_layout; do
                [[ "$QSA_MARKERS/$path-$rank" -nt "$out/ready" ]] || { echo "Path missing: $path rank $rank"; exit 4; }
            done
        done
        echo "TP4 route and natural retrieval confirmed after readiness"
    fi
    echo 0 > "$out/$boot.exit"
    echo "End $boot $(date -Is)" |tee -a "$out/runs.log"
done
cd "$out"
if [[ $mode != route ]]; then
    "${run[@]}" "$kit/analyze.py" |tee comparison.log
fi
echo "Results: $out"
