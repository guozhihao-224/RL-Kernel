# Wan native reference

[Wan RFC #1352, row 03(a)](https://github.com/RL-Align/RL-Kernel/issues/1352)
measures native drift before strict binding. Row 03(b) sets accuracy limits separately.

## Single-H100 results

The [measurement summary](wan-native-reference-h100.json) records the original
runner digest, software revisions, input and report hashes, and step-zero controls.
These runs predate the CLI refactor and the stricter rotary fallback check.
Each case ran on one H100 80 GB. The long case was restarted in full after a
disconnect. No timing samples were combined across jobs.

The first two columns show the largest absolute log-probability difference
between each rollout and its trainer. The third compares the two engine modes
on identical eager actions. The maximum within-process repeat difference was
zero for all three fixtures.

| Fixture | Eager | Compiled | Fixed actions | Denoise (ms) | Train (ms) | Extra peak GiB (denoise / train) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wan13-short` | 6.314e-4 | 1.102e-3 | 1.130e-3 | 204.91 | 1,655.96 | 0.251 / 2.829 |
| `wan13-long` | 1.188e-3 | 1.542e-3 | 1.789e-3 | 1,496.72 | 8,025.60 | 0.866 / 9.867 |
| `wan5-recipe` | 1.000e-4 | 1.451e-4 | 1.391e-4 | 107.82 | 766.36 | 0.128 / 10.559 |

In separate step-zero probes on the same GPU, two cold caches (B and C)
produced different compiled outputs at block 0 on `wan13-short`. Reusing B's
cache reproduced B. Holding the pre-FFN reduction block at 512 and changing
the pre-cross-attention LayerNorm `R0_BLOCK` from 512 to 256 reproduced the B
and C velocity digests respectively. This explains that pair only. The separate
timing job had a different digest. The long case matched across all three probes.

## Reproduce on one CUDA GPU

Use the [VeRL-Omni CUDA environment](https://github.com/verl-project/verl-omni/blob/c5e99261b882/docs/start/install.md)
at `c5e99261b882` with vLLM-Omni `6039984e397d`, vLLM 0.33.0 and Diffusers 0.43.0.
Set `VERL_OMNI` to that checkout. The report reads Git or direct-install metadata.
For exported sources set `VERL_OMNI_REVISION` and `VLLM_OMNI_REVISION` to the actual
commit IDs used to create the archives.

Place the complete [row 01 snapshots](../../rl_engine/models/wan/checkpoint.json)
under `$WAN_WEIGHTS_ROOT/wan2.1-t2v-1.3b` and `$WAN_WEIGHTS_ROOT/wan2.2-ti2v-5b`.
Row 01 checks every file, including the VAE files, even though there is no video
decoding. Both DiTs use the same verified BF16 weights and recorded UMT5 features.

From RL-Kernel, export the [MAGI-2 capture harness by daii-0818](https://github.com/RL-Align/RL-Kernel/pull/1309)
and make VeRL-Omni's log-probability checker importable.

```bash
git fetch origin test-magi2
helpers=$(mktemp -d)
git show 830b0a162e891890bf921a68bd20dc8b60911262:rl_engine/models/magi2/reference_capture.py > "$helpers/magi_reference_capture.py"
export PYTHONPATH="$helpers:$VERL_OMNI/tools/consistency_checking:${PYTHONPATH:-}"
export WAN_WEIGHTS_ROOT=/path/to/wan
for case in wan13-short wan13-long wan5-recipe; do
    python -m tools.validation.models.wan_native_reference "$case" \
        --root "$WAN_WEIGHTS_ROOT" --out artifacts/wan-native
done
```

## Numerical comparison

* Use the first prompt and first rollout of V1 training step 1. The [Wan adapter](https://github.com/verl-project/verl-omni/blob/c5e99261b882/verl_omni/pipelines/wan22_dance_grpo/vllm_omni_rollout_adapter.py#L517-L528)
  derives the initial latent seed from unpadded prompt IDs and the training step.
  The separate [request seed](https://github.com/verl-project/verl-omni/blob/c5e99261b882/verl_omni/agent_loop/utils.py#L56-L61)
  controls the window and SDE noise. Use noise level 1.2 and steps [0, 9) on
  1.3B, and two consecutive steps from [0, 5) on 5B.
* Run each base model twice in one process with identical RNG state. Keep the
  original timestep on rollout and the trainer adapter's integer cast. Score the
  same sampled action on both sides, only in stochastic steps. The two rollout
  modes can diverge. `fixed_action_compile_delta` rescores the eager transitions
  with the same scheduler to isolate the effect of compiling the engine.
  Check each run against the planned step count and scheduler order. Require one
  score per sample from each side exactly on the SDE window.
* Keep profiler and capture hooks outside timing. On a positive branch at the
  first noninitial SDE step, record SDPA execution, compiled regions and actual
  engine rotary launches. Require two observed rotary kernels per block or two
  calls to the native implementation. Reject mixed or unobservable paths,
  including an inlined fallback without call evidence. The H100 runs above
  recorded 60 rotary kernels per engine probe. The eager comparison covers 17
  boundaries across conditioning, projections and the middle block. Each tap
  must fire once. With the same input and RNG states, the hooked and plain
  forwards must agree on output bytes, shape, dtype and final RNG states.

## Timing protocol

On the same GPU and job, alternate compiled denoising and eager training for
three rounds. Each arm has five warm-ups and 20 synchronized wall-clock samples
per round. Compare the same step across profiles using the ratio of medians.

* Denoise one CFG pair at the first SDE step, resetting the sequential scheduler
  and noise state for each repetition.
* Train one CFG pair with single-rank FSDP1, BF16 forward parameters and gradient
  checkpointing. Use fresh rank-16 LoRA on attention and FFN with FP32 masters
  for 1.3B, and all parameters for 5B. Backpropagate the upstream DanceGRPO loss
  with the pre-update actor score and fixed advantage +1, then clear gradients.
  The measurement excludes reward computation, optimizer updates and adapter sync.
* Report peak CUDA allocations with both models resident and the incremental
  peak above each arm's warm baseline.

Keep `inputs.safetensors`, `rope.safetensors` and raw `report.json` files outside Git.
Check the SHA-256 of `wan-row03a-h100-evidence.zip` against `evidence_zip_sha256`
and each extracted `<fixture>/report.json` against its `report_sha256` in the summary.
For cross-process comparisons use separate output directories, check the source,
input and weight digests, and compare per-step tensor digests. A zero maximum
absolute error alone does not establish byte equality. The checker's
`numerical_mismatch` records native drift at zero tolerance.
