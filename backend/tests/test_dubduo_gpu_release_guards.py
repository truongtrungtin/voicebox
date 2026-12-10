"""The GPU release still runs after a failed sweep, and never alongside a model call (#378)."""

import asyncio
import logging
import threading
from dataclasses import replace

from backend import backends
from backend.services.dub import jobs
from backend.tests.dub_helpers import wait_job
from backend.tests.test_dubduo_gpu_lifecycle import device, generate  # noqa: F401 - fixture and helper
from backend.tests.test_dubduo_gpu_release import (  # noqa: F401 - fixtures
    MODEL_MIB,
    REAL_SWEEP,
    WORKSPACE_MIB,
    cuda,
    release_lines,
)
from backend.tests.test_dubduo_worker import client, create_script, profiles, script_body  # noqa: F401 - fixtures


class BrokenVoiceModel:
    """A loaded model whose unload fails after the job freed its tensors."""

    def __init__(self, device_memory):
        self.cuda = device_memory

    def is_loaded(self):
        return True

    def unload_model(self):
        self.cuda.events.append("unload_failed")
        raise RuntimeError("synthetic unload failure")


def test_a_failed_sweep_still_empties_the_allocator_cache_and_fails_the_job(
    client, script_body, device, cuda, monkeypatch, caplog  # noqa: F811 - pytest fixtures
):
    async def run_generate(ctx):
        cuda.take(MODEL_MIB)
        cuda.give_back(MODEL_MIB)

    monkeypatch.setitem(backends._tts_backends, "broken-voice", BrokenVoiceModel(cuda))
    monkeypatch.setattr(backends, "unload_all_loaded_models", REAL_SWEEP)
    monkeypatch.setitem(jobs._STAGES, "generate", replace(jobs._STAGES["generate"], fn=run_generate))
    caplog.set_level(logging.INFO, logger=jobs.__name__)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done"
    job = wait_job(client, generate(client, project), timeout=10)

    assert (job["status"], job["error_code"]) == ("failed", "GPU_UNAVAILABLE")
    assert cuda.events == ["unload_failed", "empty_cache"]
    assert cuda.reserved == 0
    [(_, numbers)] = release_lines(caplog)
    assert (numbers["models_unloaded"], numbers["reserved_before_mib"], numbers["reserved_after_mib"]) == (
        0,
        MODEL_MIB + WORKSPACE_MIB,
        0,
    )


def test_device_cleanup_waits_for_a_running_model_call_and_holds_new_ones():
    in_call, leave_call = threading.Event(), threading.Event()
    order = []

    class Model:
        async def generate(self):
            order.append("call")
            in_call.set()
            await asyncio.to_thread(leave_call.wait, 10)
            order.append("call done")

    model = backends._track_activity(Model())
    running = threading.Thread(target=lambda: asyncio.run(model.generate()))
    running.start()
    assert in_call.wait(10)

    held, release_cleanup = threading.Event(), threading.Event()

    def cleanup():
        order.append("cleanup")
        held.set()
        assert release_cleanup.wait(10)
        return "released"

    result = []
    cleaning = threading.Thread(target=lambda: result.append(backends.run_when_models_idle(cleanup, poll_seconds=0.01)))
    cleaning.start()
    assert not held.wait(0.2), "cleanup ran during a model call"
    leave_call.set()
    running.join(10)
    assert held.wait(10)

    in_call.clear()
    late = threading.Thread(target=lambda: asyncio.run(model.generate()))
    late.start()
    assert not in_call.wait(0.2), "a model call started during cleanup"
    release_cleanup.set()
    cleaning.join(10)
    late.join(10)

    assert result == ["released"]
    assert order == ["call", "call done", "cleanup", "call", "call done"]
