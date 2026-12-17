#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hardware-only coverage of AICore fault reporting and bounded cleanup.

The AIC kernel either spins until the STARS watchdog fires or raises a trap.
Run each case in an isolated process. Simulators have no STARS watchdog and
would wedge on the spin kernel.
"""

import os
import time

import pytest
import torch
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig
from simpler.worker import Worker

from simpler_setup import TaskArgsBuilder, TensorArg
from simpler_setup.log_config import configure_logging
from simpler_setup.scene_test import _build_l2_ref_args, compile_chip_callable_spec

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = "tensormap_and_ringbuffer"
ORCH_SRC = os.path.join(HERE, "kernels/orchestration/aicore_op_timeout_orch.cpp")


def _fault_kernel(platform, fault, *, cache_only):
    source = os.path.join(HERE, f"kernels/aic/kernel_{fault}.cpp")
    spec = {
        "orchestration": {"source": ORCH_SRC, "function_name": "aicpu_orchestration_entry", "signature": []},
        "incores": [{"func_id": 0, "source": source, "core_type": "aic", "signature": []}],
    }
    return compile_chip_callable_spec(
        spec, platform, RUNTIME, ("aicore_op_timeout", fault, platform, RUNTIME), cache_only=cache_only
    )


def _prefetch(platform, *, cache_only):
    from examples.a2a3.tensormap_and_ringbuffer.prefetch_async_demo.test_prefetch_async_demo import (  # noqa: PLC0415
        TestPrefetchAsyncDemo,
    )

    return TestPrefetchAsyncDemo.compile_chip_callable(platform, cache_only=cache_only)


def _prepare_fault_kernels(platform):
    _fault_kernel(platform, "hang", cache_only=False)
    if platform == "a2a3":
        _fault_kernel(platform, "trap", cache_only=False)
        _prefetch(platform, cache_only=False)


def _check_prefetch(worker, handle):
    # The kernel skips the copy on a null workspace and waits for SDMA before copying.
    tensors = TaskArgsBuilder(
        TensorArg("src", torch.arange(128, dtype=torch.float32)),
        TensorArg("out", torch.full((128,), -1.0, dtype=torch.float32)),
    )
    args, _ = _build_l2_ref_args(tensors, [D.IN, D.OUT], worker)
    worker.run(handle, args, CallConfig())
    assert torch.equal(tensors.src, tensors.out)


def _exercise_aicore_fault(st_platform, st_device_ids, monkeypatch, tmp_path, *, fault, run_prefetch):
    configure_logging("error")
    monkeypatch.setenv("SIMPLER_SCHEDULER_TIMEOUT_MS", "2000")
    monkeypatch.setenv("SIMPLER_OP_EXECUTE_TIMEOUT_US", "3000000")
    monkeypatch.setenv("SIMPLER_STREAM_SYNC_TIMEOUT_MS", "6000")

    chip_callable = _fault_kernel(st_platform, fault, cache_only=True)
    prefetch = _prefetch(st_platform, cache_only=True) if run_prefetch else None
    worker = Worker(
        level=2,
        platform=st_platform,
        runtime=RUNTIME,
        device_id=int(st_device_ids[0]),
    )
    try:
        handle = worker.register(chip_callable)
        prefetch_handle = worker.register(prefetch) if run_prefetch else None
        worker.init()
    except BaseException as init_error:
        try:
            worker.close()
        except BaseException as close_error:
            raise init_error from close_error
        raise

    try:
        if run_prefetch:
            _check_prefetch(worker, prefetch_handle)
        config = CallConfig()
        # Keep device-backed DFX buffers alive through the injected failure.
        # Fatal cleanup must stop the host threads and forget those mappings
        # without unregistering/freeing buffers on the poisoned card.
        config.enable_chip_swimlane = 1
        config.output_prefix = str(tmp_path)

        t0 = time.monotonic()
        # The scheduler can classify a stalled task (-100). If the shared
        # status is unreadable, finalization reports an ACL stream timeout
        # (507046), AICPU exception (507018) or runtime error (507000).
        native_run_error = r"finalize_native_run failed with code (-100|507(046|018|000))\b"
        with pytest.raises(RuntimeError, match=native_run_error):
            worker.run(handle, None, config)
        elapsed = time.monotonic() - t0

        # CI-tight env keeps the timeout chain short; default local values are
        # intentionally larger for production workloads.
        # If this fires, the timeout chain is broken (or absent).
        assert elapsed < 10, f"run() took {elapsed:.1f}s — timeout chain did not fire"
    finally:
        close_t0 = time.monotonic()
        worker.close()
        close_elapsed = time.monotonic() - close_t0

    # Allow the slower A5 reset path, while catching the 150/300 s stalls of #1425.
    close_limit = 60 if st_platform == "a5" else 30
    assert close_elapsed < close_limit, (
        f"Worker.close() took {close_elapsed:.1f}s after {fault} with run_prefetch={run_prefetch}"
    )


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(["a5"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
@pytest.mark.timeout(180)
@pytest.mark.precompile(prepare=_prepare_fault_kernels)
def test_aicore_op_timeout_surfaces_as_runtime_error(st_platform, st_device_ids, monkeypatch, tmp_path):
    _exercise_aicore_fault(st_platform, st_device_ids, monkeypatch, tmp_path, fault="hang", run_prefetch=False)


@pytest.mark.sdma
@pytest.mark.sdma_fault
@pytest.mark.platforms(["a2a3"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(RUNTIME)
@pytest.mark.timeout(90)
@pytest.mark.precompile(prepare=_prepare_fault_kernels)
@pytest.mark.parametrize("run_prefetch", [False, True], ids=["workspace-only", "after-prefetch"])
@pytest.mark.parametrize("fault", ["hang", "trap"], ids=["timeout", "exception"])
def test_sdma_worker_aicore_fault_teardown_is_bounded(
    st_platform, st_device_ids, monkeypatch, tmp_path, fault, run_prefetch, capfd, drain_host_log
):
    """Bound cleanup for an idle SDMA workspace and after a completed transfer."""
    _exercise_aicore_fault(st_platform, st_device_ids, monkeypatch, tmp_path, fault=fault, run_prefetch=run_prefetch)
    # TMR publishes the post-reset probe through the Host log.
    log = drain_host_log(capfd)
    assert "DeviceRunner finalized after fatal device failure" in log, log
    assert log.count("established a usable device generation (probe confirmed)") == 1, log
