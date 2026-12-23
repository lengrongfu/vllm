# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional test-only gate after the victim's DP CPU synchronization."""

import builtins
import functools
import inspect
import os
import signal
import sys
from pathlib import Path

gate_dir = os.environ.get("VLLM_MEGA_MOE_TEST_GATE_DIR")
if gate_dir:
    gate = Path(gate_dir)
    module_name = "vllm.v1.worker.gpu.dp_utils"
    original_import = builtins.__import__

    def install_gate(module):
        original = module.sync_cudagraph_and_dp_padding
        signature = inspect.signature(original)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            if (
                bound.arguments["dp_rank"] == 1
                and result[1] is not None
                and (gate / "arm").exists()
            ):
                marker = gate / "entered.tmp"
                marker.write_text(str(os.getpid()))
                marker.replace(gate / "entered")
                while True:
                    signal.pause()
            return result

        module.sync_cudagraph_and_dp_padding = wrapped

    def import_hook(name, *args, **kwargs):
        result = original_import(name, *args, **kwargs)
        module = sys.modules.get(module_name)
        if (
            module is not None
            and hasattr(module, "sync_cudagraph_and_dp_padding")
            and not getattr(module, "_mega_moe_test_gate_installed", False)
        ):
            module._mega_moe_test_gate_installed = True
            install_gate(module)
        return result

    builtins.__import__ = import_hook
