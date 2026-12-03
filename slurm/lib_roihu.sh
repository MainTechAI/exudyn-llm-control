# Helpers for the Roihu job scripts. Source after env_roihu.sh.
# Python steps run directly in the batch step (not via srun): recent Slurm versions do not pass
# --cpus-per-task on to srun steps, and the Exudyn grading needs all the cores.

# start_vllm MODEL [ADAPTER_DIR]
# Serves MODEL (optionally with a LoRA adapter) on this node. Sets VLLM_URL and VLLM_MODEL (the name to request).
start_vllm() {
    local model=$1 adapter=$2
    VLLM_PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))   # per-job port: several jobs can share a node
    VLLM_URL=http://127.0.0.1:$VLLM_PORT/v1
    VLLM_MODEL=$model
    # VLLM_MAX_LEN: context length (prompt + answer); raise it for reasoning models with long thinking
    local args=(--host 127.0.0.1 --port "$VLLM_PORT" --max-model-len "${VLLM_MAX_LEN:-8192}"
                --gpu-memory-utilization 0.85 --seed 0)
    if [ -n "$adapter" ]; then
        [ -d "$adapter" ] || { echo "adapter not found: $adapter" >&2; return 1; }
        args+=(--enable-lora --max-lora-rank 64 --lora-modules "grpo=$adapter")
        VLLM_MODEL=grpo
    fi
    VLLM_LOG=logs/vllm-${SLURM_JOB_ID:-local}-$(date +%s).log
    # setsid: the server and its engine child processes get their own process group, so stop_vllm can
    # stop all of them. Killing only the main process leaves the engine holding the GPU memory.
    if command -v vllm >/dev/null; then
        setsid vllm serve "$model" "${args[@]}" > "$VLLM_LOG" 2>&1 &
    else
        setsid python3 -m vllm.entrypoints.openai.api_server --model "$model" "${args[@]}" > "$VLLM_LOG" 2>&1 &
    fi
    VLLM_PID=$!   # also the process group id (setsid does not fork here: a background job is no group leader)
    local i
    for i in $(seq 1 90); do
        if curl -sf "$VLLM_URL/models" >/dev/null 2>&1; then
            echo "vLLM serving $VLLM_MODEL after $((i * 10)) s (log: $VLLM_LOG)"
            return 0
        fi
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "vLLM exited during start-up; last lines of $VLLM_LOG:" >&2
            tail -n 30 "$VLLM_LOG" >&2
            return 1
        fi
        sleep 10
    done
    echo "vLLM did not start within 15 min, see $VLLM_LOG" >&2
    return 1
}

# Stops the server and all its processes, then waits until the GPU memory is actually released
# (the next step, e.g. training with its own vLLM, needs it).
stop_vllm() {
    [ -n "$VLLM_PID" ] || return 0
    kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null
    local i used
    for i in $(seq 1 60); do
        kill -0 -- "-$VLLM_PID" 2>/dev/null || break   # whole group gone
        sleep 2
    done
    kill -KILL -- "-$VLLM_PID" 2>/dev/null || true      # anything left after 2 min
    wait "$VLLM_PID" 2>/dev/null || true
    for i in $(seq 1 60); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1)
        [ -z "$used" ] || [ "$used" -lt 2048 ] && break
        sleep 2
    done
    echo "vLLM stopped; GPU memory in use: ${used:-?} MiB"
    VLLM_PID=
}

# run_eval NAME MODEL [ADAPTER_DIR]
# Benchmark with the same settings everywhere, so runs are comparable. Generation uses a vLLM server
# (EVAL_BACKEND=vllm, default) or plain transformers (EVAL_BACKEND=hf, slower fallback).
# Settings: EVAL_SPLIT (all), EVAL_SAMPLES (8), EVAL_MAX_TOKENS (2048), EVAL_EXTRA (more eval.py flags),
# EVAL_HELDOUT (20 generated instances per family that training never sees, split 'train_heldout'; 0 = off),
# EVAL_TURNS (1; >1 = multi-turn with simulation feedback, needs the vllm backend; use VLLM_MAX_LEN=16384),
# EVAL_FEEDBACK_EPISODES (1 test episode per feedback).
run_eval() {
    local name=$1 model=$2 adapter=$3
    local common=(--split "${EVAL_SPLIT:-all}" --samples "${EVAL_SAMPLES:-8}" --max-tokens "${EVAL_MAX_TOKENS:-2048}"
                  --heldout-generated "${EVAL_HELDOUT:-20}"
                  --turns "${EVAL_TURNS:-1}" --feedback-episodes "${EVAL_FEEDBACK_EPISODES:-1}"
                  --temperature 0.7 --sandbox subprocess --workers "$WORKERS" --name "$name")
    if [ "${EVAL_BACKEND:-vllm}" = "hf" ]; then
        python3 scripts/eval.py --backend hf --model "$model" ${adapter:+--adapter "$adapter"} "${common[@]}" $EVAL_EXTRA
    else
        start_vllm "$model" "$adapter"
        python3 scripts/eval.py --backend openai --base-url "$VLLM_URL" --model "$VLLM_MODEL" --concurrency 64 \
            ${adapter:+--adapter "$adapter"} "${common[@]}" $EVAL_EXTRA
        stop_vllm
    fi
    python3 scripts/report.py "runs/$name.jsonl" --out "runs/$name.md"
}

print_job_header() {
    local pv
    pv=$(python3 -c "from exuctrl.prompts import PROMPT_VERSION as v; print(v)")
    # CPU count from the process affinity, not nproc: nproc honours OMP_NUM_THREADS, which CSC's module sets to 1
    local cores
    cores=$(python3 -c "import os; print(len(os.sched_getaffinity(0)))")
    echo "job ${SLURM_JOB_ID:-local} | $* | prompt v$pv | commit $(git rev-parse --short HEAD) | $cores cores | $(uname -m)"
}
