# Wan native reference

[Wan RFC #1352, row 03(a)](https://github.com/RL-Align/RL-Kernel/issues/1352) measures
log-probability drift between vLLM-Omni rollout and Diffusers training. Row 03(b)
sets the accuracy limits.

## Results

The [single-H100 measurements](wan-native-reference-h100.json) include software
versions, input and runner digests, and step-zero comparisons. They predate the
CLI refactor and stricter capture checks.

All three error columns report maximum absolute log-probability differences.
**Eager** and **Compiled** compare the trainer with each rollout on that
rollout’s sampled actions. The **Fixed actions** column compares both engine
modes on identical eager transitions. Within-process repeat drift was zero.

| Fixture | Eager | Compiled | Fixed actions | Denoise (ms) | Train (ms) | Extra peak GiB (denoise / train) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wan13-short` | 6.314e-4 | 1.102e-3 | 1.130e-3 | 204.91 | 1,655.96 | 0.251 / 2.829 |
| `wan13-long` | 1.188e-3 | 1.542e-3 | 1.789e-3 | 1,496.72 | 8,025.60 | 0.866 / 9.867 |
| `wan5-recipe` | 1.000e-4 | 1.451e-4 | 1.391e-4 | 107.82 | 766.36 | 0.128 / 10.559 |

At step 0 on `wan13-short`, two cold compilations (B and C) first diverged
at block 0. With the pre-FFN reduction block fixed at 512, setting the
pre-cross-attention LayerNorm `R0_BLOCK` to 512 reproduced B's velocity digest
and 256 reproduced C's. Reusing B's cache reproduced B. The separate timing
run had a different digest. On `wan13-long`, all three cache probes matched.

## Reproduction

Use the [VeRL-Omni CUDA environment](https://github.com/verl-project/verl-omni/blob/c5e99261b882/docs/start/install.md)
at `c5e99261b882` with vLLM-Omni `6039984e397d`, vLLM 0.33.0 and Diffusers 0.43.0.
For source exports, set `VERL_OMNI_REVISION` and `VLLM_OMNI_REVISION` to their
commit IDs. Place the complete [row 01 snapshots](../../rl_engine/models/wan/checkpoint.json)
in `wan2.1-t2v-1.3b/` and `wan2.2-ti2v-5b/` under `WAN_WEIGHTS_ROOT`, including VAE files.

From the RL-Kernel root, set both paths and fetch the pinned
[MAGI-2 capture harness by daii-0818](https://github.com/RL-Align/RL-Kernel/pull/1309).

```bash
export VERL_OMNI=/path/to/verl-omni
export WAN_WEIGHTS_ROOT=/path/to/wan
helpers=$(mktemp -d)
magi=830b0a162e891890bf921a68bd20dc8b60911262
curl -fsSL -H 'Accept: application/vnd.github.raw+json' \
    "https://api.github.com/repos/RL-Align/RL-Kernel/contents/rl_engine/models/magi2/reference_capture.py?ref=$magi" \
    -o "$helpers/magi_reference_capture.py"
export PYTHONPATH="$helpers:$VERL_OMNI/tools/consistency_checking:${PYTHONPATH:-}"
for fixture in wan13-short wan13-long wan5-recipe; do
    python -m tools.validation.models.wan_native_reference "$fixture" \
        --root "$WAN_WEIGHTS_ROOT" --out artifacts/wan-native
done
```

## Measurement protocol

- Run ten steps twice per mode with the same BF16 weights, UMT5 features and
  reset RNG state. Keep the scheduler timestep on rollout and the trainer's
  integer cast. Score the same action on both sides only inside the SDE window.
- Use V1 step 1, prompt 0, rollout 0 and noise level 1.2. The window covers
  steps `[0, 9)` on 1.3B and two consecutive steps in `[0, 5)` on 5B.
  Capture 17 eager boundaries and check SDPA and rotary dispatch outside timing.
- Alternate compiled denoising and eager training on one GPU for three rounds.
  Each arm runs five warm-ups and 20 synchronized wall-clock samples per round.
  Report medians for one CFG pair at the first SDE step and peak memory above
  the warm baseline. Compare profiles in the same job using ratios of medians.
- Train with single-rank FSDP1, BF16 compute, gradient checkpointing and
  DanceGRPO loss with fixed advantage +1. Use rank-16 LoRA with FP32 masters
  on 1.3B and all weights on 5B. Exclude rewards, optimizer steps and adapter sync.

Each fixture writes `inputs.safetensors`, `rope.safetensors` and `report.json`.
For cross-process checks, use separate output directories and verify source,
weight and input digests before comparing per-step tensor digests.
