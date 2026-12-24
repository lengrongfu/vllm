# DeepGEMM MegaMoE fixed-slot fault recovery

Use the matching DeepGEMM extension, JIT headers and Python package with
`SymmBuffer.FT_FIXED_SLOTS_VERSION == 1`. Rebuild the extension and restart
workers before first capture. Fixed-slot recovery requires one Linux PID
namespace, pidfd support, NVML, and a dedicated GPU per worker in a single
NVLink domain. SM100-family MXFP4 supports recoverable peer waits at entry,
dispatch and combine/cleanup. On SM90 only entry timeout is recoverable.
A failure during SM90 computation may require restarting the entire group.

## Fail-stop contract

A timeout identifies a suspect. Stop admission, terminate the failed worker
and prevent its launcher from restarting it until the replacement round.
Before issuing scale-down, wait for the worker to exit and NVML to report
no compute process on that GPU. A stopped or unresponsive process may still
have queued GPU work. Each survivor verifies the registered PID and GPU,
checks the recovery manifest, and drains old work before a Gloo barrier.
If a check fails, keep the deployment out of service. Restart the group
after an uncertain or partially applied reconfiguration.

The device mask controls future accesses. It cannot revoke a peer mapping.
Do not use this protocol with persistent MPS servers, shared GPUs, broken
fabric mappings, GPU loss, or an unhealthy CUDA context. The usual async
output check rejects local faults. There is no atomic cross-rank delivery
of an in-flight request. Clients must discard partial failed responses.
Use a fresh request ID for every recovery round.

## Configuration

Launch with DP+EP, TP=PP=PCP=1, static EPLB and a checkpoint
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

On SM100-family GPUs, CUDA Graph recovery supports the standard decoder
with torch.compile disabled. For the tested Kimi model, omit
`--enforce-eager` and use
`--compilation-config '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE"}'`.
Encoder graph capture, speculative decoding, microbatching, and cuMem
graph pools are outside the graph recovery path.

## Fixed-slot recovery

With the new DeepGEMM API the launch capacity stays constant. A failed
worker remains an inactive physical slot. Workers agree on the surviving
set, drain the old work, reset counters, install a new device-side peer table
and reload any missing experts. The CPU DP group is recreated. Surviving
workers keep their CUDA graphs and the GPU addresses of weights, routing
maps, local communication buffers and peer tables.

For replacement on GB300, use external load balancing and a shared read-only
checkpoint. Set the maximum DP size to the original number of slots. The
tested four-slot deployment adds these options to the common settings above.

```text
--enable-elastic-ep --elastic-ep-max-dp-size 4
--eplb-config '{"num_redundant_experts":304,"rebalance":false,"use_async":false}'
```

The example redundancy here is for 896 logical experts, 300 slots per GPU.
The surviving 900 slots cover one lost GPU. Replacement uses CUDA fabric
handles, the cuda-python driver bindings, and PyTorch symmetric allocations
exportable as fabric handles on a common fabric. Peer mappings must support
remote loads, stores and atomics. This path does not implement cross-node
transport or a POSIX file-descriptor fallback.

Send the same recovery request ID and parameters to each surviving server
at `POST /v1/fault_tolerance/apply`. Wait for `healthy` after scale-down,
then send a fresh ID for scale-up. Example request bodies for slot 1 follow.

```json
{"instruction":"scale_down","params":{"removed_dp_ranks":[1]},"request_id":"down-1"}
```

```json
{"instruction":"scale_up","params":{"new_data_parallel_size":4},"request_id":"up-1"}
```

Once the survivors acknowledge the scale-up round, launch the replacement
with the original rank, device and server arguments and
`VLLM_ELASTIC_EP_SCALE_UP_LAUNCH=1`. The old server for that slot must
have exited. A failed store leader additionally requires `dp_master_ip`
and `dp_store_port` for scale-down. Monitor `/v1/fault_tolerance/status`
for the matching `last_ft_request_id`, `ft_state=completed` and healthy
status. Run a completion on every rank before declaring a test successful.

The replacement loads the checkpoint and warms and captures in isolation.
Survivors retain their reassigned experts. At commit all participants install
peer mappings and the staged expert placement before resuming. Incoming
requests can receive HTTP 503 during the switch. The API supports restoring
the original size only. Test surviving worker PIDs, graph identities, capture
counts and actual replay on either side of the switch. For comparisons use
the same Graph type, padded token count and local batch shape for
bitwise completion comparisons. Mixed prefill and decode can change
these choices and produce different token logprobs on healthy ranks.
The tested Kimi sparse MLA backends do not support batch invariance on
GB300 with FP8 KV cache. You can also explicitly disable graph capture
with `--compilation-config '{"mode":0,"cudagraph_mode":"NONE"}'`.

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

The device timeout uses nominal 2 GHz clock cycles and applies per wait.
Keep enough margin for the slowest rank during JIT compilation and warmup.
Fault injection must target only disposable workers in an isolated deployment.
