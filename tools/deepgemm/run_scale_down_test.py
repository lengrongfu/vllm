# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise a four-rank MegaMoE FT deployment through its HTTP API."""

import argparse
import concurrent.futures
import json
import os
import select
import signal
import time
import urllib.error
import urllib.request
from pathlib import Path


def request(port, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def status(port):
    return request(port, "/v1/fault_tolerance/status")["engines"][0]


def wait_for(ports, predicate, seconds, on_status=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            states = {port: status(port) for port in ports}
            if on_status is not None:
                on_status(states)
            if all(predicate(state) for state in states.values()):
                return states
            if any(state.get("ft_state") == "failed" for state in states.values()):
                raise RuntimeError(states)
        except (urllib.error.URLError, IndexError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for ports {ports}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-port", type=int, default=18800)
    parser.add_argument("--victim-worker-pid", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--entry-gate", type=Path)
    args = parser.parse_args()
    ports = list(range(args.base_port, args.base_port + 4))
    survivors = [ports[0], ports[2], ports[3]]
    events = []
    test_start = time.monotonic()

    def record(event, **fields):
        events.append(
            {
                "event": event,
                "elapsed_seconds": time.monotonic() - test_start,
                **fields,
            }
        )
        print(json.dumps(events[-1]), flush=True)
        args.output.write_text(json.dumps(events, indent=2))

    def complete(port):
        result = request(
            port,
            "/v1/completions",
            {
                "model": "glm",
                "prompt": "The capital of France is",
                "temperature": 0,
                "max_tokens": 12,
                "logprobs": 1,
                "return_token_ids": True,
            },
        )
        return result["choices"][0]

    def completions(targets):
        with concurrent.futures.ThreadPoolExecutor() as pool:
            return dict(zip(targets, pool.map(complete, targets)))

    def apply(port, instruction, params, request_id):
        return request(
            port,
            "/v1/fault_tolerance/apply",
            {"instruction": instruction, "params": params, "request_id": request_id},
        )

    record("healthy", states=wait_for(ports, lambda s: s["status"] == "healthy", 600))
    before = completions(ports)
    record("baseline", completions=before)

    pid = args.victim_worker_pid
    victim_fd = os.pidfd_open(pid)
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    if b"VLLM::Worker_DP1_EP1" not in cmdline:
        raise RuntimeError(f"PID {pid} is not the test deployment's rank-1 worker")

    def drive_fault(port):
        try:
            result = request(
                port,
                "/v1/completions",
                {
                    "model": "glm",
                    "prompt": "Explain why water boils.",
                    "temperature": 0,
                    "max_tokens": 8,
                },
            )
            return {"port": port, "result": result}
        except (urllib.error.URLError, TimeoutError) as error:
            return {"port": port, "error": str(error)}

    fault_pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(survivors))
    fault_requests = []
    if args.entry_gate is not None:
        if not args.automatic:
            parser.error("--entry-gate requires --automatic")
        marker = args.entry_gate / "entered"
        marker.unlink(missing_ok=True)
        (args.entry_gate / "arm").touch()
        fault_requests = [fault_pool.submit(drive_fault, port) for port in survivors]
        deadline = time.monotonic() + 60
        while not marker.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Victim did not reach the post-DP-sync gate")
            time.sleep(0.02)
        assert int(marker.read_text()) == pid
        record("victim_at_kernel_entry_gate", pid=pid)

    start = time.monotonic()
    try:
        signal.pidfd_send_signal(victim_fd, signal.SIGKILL)
        waiter = select.poll()
        waiter.register(victim_fd, select.POLLIN)
        if not waiter.poll(30000):
            raise TimeoutError("Worker did not exit after SIGKILL")
    finally:
        os.close(victim_fd)
    record("killed", pid=pid, rank=1)
    if args.automatic:
        if not fault_requests:
            fault_requests = [
                fault_pool.submit(drive_fault, port) for port in survivors
            ]
    else:
        for port in survivors:
            if status(port)["status"] == "healthy":
                apply(port, "pause", {}, f"mega-ft-pause-{time.time_ns()}")

    previous_states = {}

    def record_transitions(states):
        for port, state in states.items():
            if previous_states.get(port) != state:
                previous_states[port] = state
                record(
                    "status_transition",
                    port=port,
                    since_kill=time.monotonic() - start,
                    state=state,
                )

    unhealthy = wait_for(
        survivors,
        lambda s: s["status"] == "unhealthy",
        180,
        on_status=record_transitions,
    )
    record(
        "unhealthy",
        states=unhealthy,
        detection_seconds=time.monotonic() - start,
    )
    recovery_start = time.monotonic()
    recovery_id = f"mega-ft-{time.time_ns()}"
    with concurrent.futures.ThreadPoolExecutor() as pool:
        responses = list(
            pool.map(
                lambda port: apply(
                    port, "scale_down", {"removed_dp_ranks": [1]}, recovery_id
                ),
                survivors,
            )
        )
    record("scale_down_accepted", responses=responses)
    states = wait_for(
        survivors,
        lambda s: (
            s["status"] == "healthy"
            and s.get("last_ft_request_id") == recovery_id
            and s.get("ft_state") == "completed"
        ),
        900,
    )
    record(
        "recovered",
        seconds=time.monotonic() - start,
        recovery_seconds=time.monotonic() - recovery_start,
        states=states,
    )
    inference_start = time.monotonic()
    after = completions(survivors)
    record(
        "inference_after_scale_down",
        completions=after,
        inference_seconds=time.monotonic() - inference_start,
        total_seconds=time.monotonic() - start,
    )
    for future in fault_requests:
        record("fault_probe_request", **future.result(timeout=180))
    fault_pool.shutdown()
    for port in survivors:
        for field in ("text", "token_ids"):
            assert before[port][field] == after[port][field]
        assert (
            before[port]["logprobs"]["token_logprobs"]
            == after[port]["logprobs"]["token_logprobs"]
        )
    record("PASS", survivors=survivors)


if __name__ == "__main__":
    main()
