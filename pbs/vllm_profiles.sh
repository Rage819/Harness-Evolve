# Executor model profiles for vLLM, sourced by pbs/vllm_eval.pbs and pbs/vllm_mtp_bench.pbs.
#   set_profile <name>  sets MODEL_DIR, SERVED (must match the config's llm.model), CHECKS (scripts/vllm_smoke.py),
#                       MODEL_ARGS (array) and TP (GPUs the server needs: tensor parallelism).
# All Qwen profiles pin the TRITON_ATTN backend (FlashInfer would need a JIT toolchain the nodes lack) and cap
# --max-num-seqs at 16: each sequence needs one linear-attention state block, and with MTP only 218 fit.
M=${M:-/home/users/astar/cfar/yux/data/harness-evolve/models}
QWEN_ARGS=(--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --language-model-only
           --attention-backend TRITON_ATTN --kv-cache-dtype bfloat16 --max-num-seqs 16)

set_profile() {
  TP=1; MAXLEN_DEFAULT=131072; GPU_UTIL_DEFAULT=0.90; READY_MIN_DEFAULT=20; SMOKE_MAX_TOKENS=2048
  case "$1" in
    gpt-oss-20b)  # MXFP4 (Marlin MoE), harmony tool calls; the Responses API is smoke-tested as well
      MODEL_DIR=$M/gpt-oss-20b; SERVED=gpt-oss-20b; CHECKS=responses,chat,speed
      MODEL_ARGS=(--enable-auto-tool-choice --tool-call-parser openai --attention-backend TRITON_ATTN) ;;
    qwen38-27b-int4)  # RedHatAI W4A16 (Marlin), XML tool calls, <think> reasoning; vision tower not loaded.
      # The checkpoint asks for an FP8 KV cache, which Triton attention cannot do on the A100 (needs SM89+).
      MODEL_DIR=$M/Qwen3.8-27B-INT4; SERVED=qwen3.8-27b-int4; CHECKS=chat,budget,speed
      MODEL_ARGS=("${QWEN_ARGS[@]}") ;;
    qwen38-27b-int4-mtp)  # the same, plus speculative decoding with the checkpoint's own MTP head (0.85 GB)
      MODEL_DIR=$M/Qwen3.8-27B-INT4; SERVED=qwen3.8-27b-int4; CHECKS=chat,budget,speed
      MODEL_ARGS=("${QWEN_ARGS[@]}" --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}') ;;
    # Qwen3.8-27B on two GPUs (docs/qwen38_executor_selection_prereg.md): 4 KV heads, so tensor parallelism is
    # 1, 2 or 4. One served name for the three, so a config does not depend on the weights chosen.
    qwen38-27b-int4-tp2)
      MODEL_DIR=$M/Qwen3.8-27B-INT4; SERVED=qwen3.8-27b; CHECKS=chat,budget,speed; TP=2
      MODEL_ARGS=("${QWEN_ARGS[@]}" --tensor-parallel-size 2) ;;
    qwen38-27b-int4-tp2-mtp2)
      MODEL_DIR=$M/Qwen3.8-27B-INT4; SERVED=qwen3.8-27b; CHECKS=chat,budget,speed; TP=2
      MODEL_ARGS=("${QWEN_ARGS[@]}" --tensor-parallel-size 2
                  --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}') ;;
    qwen38-27b-fp8-tp2)  # official FP8 weights; the A100 has no FP8 units, vLLM runs them with Marlin
      MODEL_DIR=$M/Qwen3.8-27B-FP8; SERVED=qwen3.8-27b; CHECKS=chat,budget,speed; TP=2
      MODEL_ARGS=("${QWEN_ARGS[@]}" --tensor-parallel-size 2) ;;
    # τ³-Banking line (2026-11-12, user's choice): official BF16 weights (Qwen/Qwen3.8-27B rev 3756181), TP=2 on
    # 2 x A100 40GB. ~27 GB of weights per card; 16 full-attention layers x 2 KV heads per card x 256 x 2 B x 2
    # = 32 KB KV per token per card, so ~7 GB left at util 0.92 holds roughly 200k tokens. Untested.
    qwen38-27b-bf16-tp2)
      MODEL_DIR=$M/Qwen3.8-27B; SERVED=qwen3.8-27b; CHECKS=chat,budget,speed; TP=2
      MODEL_ARGS=("${QWEN_ARGS[@]}" --tensor-parallel-size 2)
      MAXLEN_DEFAULT=262144; GPU_UTIL_DEFAULT=0.92; READY_MIN_DEFAULT=30 ;;  # native 262K (Qwen3.8 max_position_embeddings); NexAU limit 230K + 16K output fits
    # The same weights on ONE H200 141 GB (orion, 2026-11-24, to fit single-GPU backfill slots): ~54 GB of weights,
    # 16 full-attention layers x 4 KV heads x 256 x 2 B x 2 = 64 KB KV per token, so ~65 GB of KV at util 0.92 holds
    # roughly 1M tokens. Same weights and served name as tp2; tensor parallelism differs (record as a deviation).
    qwen38-27b-bf16-tp1)
      MODEL_DIR=$M/Qwen3.8-27B; SERVED=qwen3.8-27b; CHECKS=chat,budget,speed; TP=1
      MODEL_ARGS=("${QWEN_ARGS[@]}")
      MAXLEN_DEFAULT=262144; GPU_UTIL_DEFAULT=0.92; READY_MIN_DEFAULT=30 ;;
    # The same weights on four GPUs (g3 queue, 2026-11-18): ~13.5 GB weights and 1 KV head per card, so ~20 GB of
    # KV per card holds over 1M tokens: many long branch sessions in flight without prefix-cache thrashing.
    qwen38-27b-bf16-tp4)
      MODEL_DIR=$M/Qwen3.8-27B; SERVED=qwen3.8-27b; CHECKS=chat,budget,speed; TP=4
      MODEL_ARGS=("${QWEN_ARGS[@]}" --tensor-parallel-size 4)
      MAXLEN_DEFAULT=262144; GPU_UTIL_DEFAULT=0.92; READY_MIN_DEFAULT=30 ;;
    qwen36-35b-a3b-awq)  # QuantTrio AWQ: 4-bit experts (Marlin MoE), BF16 attention/shared experts; same tool format
      MODEL_DIR=$M/Qwen3.6-35B-A3B-AWQ; SERVED=qwen3.6-35b-a3b-awq; CHECKS=chat,budget,speed
      MODEL_ARGS=("${QWEN_ARGS[@]}") ;;
    qwen36-35b-a3b-awq-mtp)  # the same, plus the checkpoint's MTP head drafting NSPEC tokens per step (default 2)
      MODEL_DIR=$M/Qwen3.6-35B-A3B-AWQ; SERVED=qwen3.6-35b-a3b-awq; CHECKS=chat,budget,speed
      MODEL_ARGS=("${QWEN_ARGS[@]}" --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${NSPEC:-2}}") ;;
    # MiniMax M2.7 on four GPUs (docs/minimax_stage0_bench_prereg.md): cyankiwi AWQ W4A16 (group 32, Marlin),
    # 130.5 GB, so tensor parallelism 4 on 4 x A100 40GB. The model card's vLLM recipe: minimax_m2 tool parser and
    # the append-think reasoning parser, which keeps <think>...</think> in the reply text so the thinking goes
    # back with the history. transformers 5.19 knows minimax_m2, so no --trust-remote-code (the repo's own
    # Python is never run). No thinking_token_budget: this parser does not support it. The KV cache only holds
    # about 65-80k tokens, so the job sets --max-model-len -1 (auto-fit) and derives NexAU's limit from it.
    minimax-m27-awq-tp4)
      MODEL_DIR=$M/MiniMax-M2.7-AWQ-4bit; SERVED=minimax-m2.7-awq; CHECKS=chat,thinkclose,speed,speed2,prefill; TP=4
      MODEL_ARGS=(--tensor-parallel-size 4 --enable-auto-tool-choice --tool-call-parser minimax_m2
                  --reasoning-parser minimax_m2_append_think --attention-backend TRITON_ATTN
                  --kv-cache-dtype auto --max-num-seqs 8)
      MAXLEN_DEFAULT=-1; GPU_UTIL_DEFAULT=0.92; READY_MIN_DEFAULT=45; SMOKE_MAX_TOKENS=8192 ;;
    # Stage 1 (docs/minimax_stage1_h0_gate_prereg.md): the same, but with the minimax_m2 reasoning parser, which
    # returns the thinking in the reasoning field. vLLM 0.32's minimax_m2 tool parser drops the closing </think>
    # from the reply text whenever a reply has a tool call (streamed or not), so with append-think the history
    # loses the boundary. NexAU stores the reasoning field and sends it back as reasoning_content, which vLLM
    # passes to the chat template, and the template renders it as <think>...</think> for the current turn.
    minimax-m27-awq-tp4-r)
      MODEL_DIR=$M/MiniMax-M2.7-AWQ-4bit; SERVED=minimax-m2.7-awq; CHECKS=chat,reasonsplit,speed; TP=4
      MODEL_ARGS=(--tensor-parallel-size 4 --enable-auto-tool-choice --tool-call-parser minimax_m2
                  --reasoning-parser minimax_m2 --attention-backend TRITON_ATTN
                  --kv-cache-dtype auto --max-num-seqs 8)
      MAXLEN_DEFAULT=-1; GPU_UTIL_DEFAULT=0.92; READY_MIN_DEFAULT=45; SMOKE_MAX_TOKENS=8192 ;;
    *) echo "unknown PROFILE=$1"; return 1 ;;
  esac
}

# the job must hold at least TP GPUs (request them with qsub -l select=1:ngpus=<n>)
check_gpus() {
  local n; n=$(nvidia-smi -L 2>/dev/null | wc -l)
  [ "$n" -ge "$1" ] || { echo "profile needs $1 GPUs, the job has $n: not starting"; return 1; }
}
