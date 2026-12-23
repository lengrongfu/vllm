# DeepGEMM MegaMoE fault-tolerant scale-down

This integration supports the existing vLLM fault-tolerance API with the
`deep_gemm_mega_moe` backend on an NVLink-connected SM90 or SM100-family node.
SM100-family FT supports MXFP4 routed experts. It needs a DeepGEMM build
containing the
[recoverable entry barrier](https://github.com/lengrongfu/DeepGEMM/commit/495b5729814695526703ed3b2b97482f8614205f).
This integration targets the DeepGEMM 2.8.1 layout used by the H200 and GB300
test images (base commit `44cba7d28066182852005c59052f035ebc18e211`). To reproduce the
test with that installed package, copy the package to an isolated directory
and apply the DeepGEMM commit to the copy:

```bash
git -C "$DEEPGEMM_REPO" show --format= 495b5729814695526703ed3b2b97482f8614205f |
    patch -p2 -d "$DEEPGEMM_PACKAGE"
# For SM100-family GPUs, also apply:
git -C "$DEEPGEMM_REPO" show --format= b3ea276e8903f19c4cb0256f60b6d908cdc1f2c4 |
    patch -p2 -d "$DEEPGEMM_PACKAGE"
```

`DEEPGEMM_PACKAGE` is the directory containing `mega/` and `include/`. Add
its parent to `PYTHONPATH` when launching vLLM. The CUDA kernel is JIT compiled.
This integration was validated with the patched 2.8.1 package; the repository's
newer vendored DeepGEMM revision requires a compatible port of the entry barrier.

Launch with DP+EP, TP=PP=PCP=1, eager execution, static EPLB and a checkpoint
available to each surviving worker. Do not hide peer GPUs using per-rank
`CUDA_VISIBLE_DEVICES`; use `--device-ids` to select the local GPU while
keeping the full device topology visible. Example settings for GLM-5.3-Flash
(288 experts) with four GPUs and capacity to lose one rank:

```text
--data-parallel-size 4 --data-parallel-size-local 1
--enable-expert-parallel --moe-backend deep_gemm_mega_moe
--enable-fault-tolerance --enable-eplb
--eplb-config '{"num_redundant_experts":96,"rebalance":false}'
--enforce-eager --cpu-distributed-timeout-seconds 5
--all2all-timeout-seconds 10
```

On SM100-family GPUs, omitting `--enforce-eager` is also supported when
the resolved compilation mode and CUDA graph mode are both NONE and
encoder graph capture is disabled. For the tested Kimi model, use
`--compilation-config '{"mode":0,"cudagraph_mode":"NONE"}'`. The GB300
scale-down test in this configuration recovered identical token logprobs
for eleven concurrent completion batches.

Use `--data-parallel-rank`, `--device-ids` and a distinct HTTP port on each
external-LB server. The backend automatically selects `passthrough` all2all.
Send the standard `scale_down` instruction with `removed_dp_ranks` on all
surviving servers. `run_scale_down_test.py` runs a baseline completion, kills
the specified rank-1 worker, pauses survivors if needed, calls the recovery
API and compares the recovered completions. Pass `--automatic` to submit
traffic and wait for automatic fault detection without sending `pause`.
For a deterministic entry-timeout test, additionally place `fault_injection/`
on `PYTHONPATH`, set `VLLM_MEGA_MOE_TEST_GATE_DIR` to an empty test directory
before launching the servers, and pass that directory as `--entry-gate`.
The gate holds only the victim immediately after DP synchronization so the
surviving ranks encounter the missing peer at the MegaMoE kernel entry.

The workspace timeout is recoverable when a peer stops before entering a
launch. A failed workspace is discarded for subsequent inference. EPLB
retains its original physical slots; the active MegaMoE group uses dense
rank IDs and a device-side routing remap. Expert weights are reloaded from
the checkpoint directly into their kernel layout. Recovery reloads only the
newly assigned per-expert checkpoint weights, balances successful donor
assignments across survivors, and uses the recovery timeout for the final
vote even if the normal Gloo timeout is shorter. Spare surviving slots must
cover every logical expert.

On the four-H200 GLM-5.3-Flash test, direct SIGKILL of rank 1 without a pause
or test gate caused all three survivors to report `[0, 1, 0, 0]` and become
unhealthy within 12.085 seconds. The scale-down completed in a further
14.088 seconds. The first recovered concurrent completion batch finished
27.836 seconds after the fault, with identical generated tokens and token
logprobs to the baseline. The three expert-reload unit tests also passed.

On four GB300 (SM103) GPUs, both SiTU and SwiGLU FP8/FP4 kernels returned
recoverably on a missing entry peer, with bit-exact outputs after EP4-to-EP3
recovery. A four-layer Kimi-K3.1 checkpoint retaining all 896 logical experts
was also served with 304 redundant experts and a 15-second entry timeout.
Direct SIGKILL of rank 1 caused all survivors to become unhealthy within
16.040 seconds. After scale-down the three surviving services generated
identical tokens and token logprobs over eleven concurrent completion batches.

Current limitations include failures inside dispatch, GEMM or combine,
late-entry races, physical GPU/NVLink failures, multi-node groups, SM100 expert
formats other than MXFP4, CUDA graph replay, dynamic EPLB and elastic scale-up. Old workspaces remain
referenced for the lifetime of the worker to avoid tearing down failed IPC
mappings in the recovery path.
