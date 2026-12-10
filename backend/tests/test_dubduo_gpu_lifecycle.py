"""Voicebox job lifecycle under DubDuo GPU admission, using a synthetic device."""

import asyncio
from dataclasses import replace
from functools import partial
from threading import Event

import pytest
from tools.training_studio_mvp import gpu_execution_v01 as gpu

from backend import backends
from backend.services.dub import jobs
from backend.tests.dub_helpers import wait_job
from backend.tests.test_dubduo_worker import client, create_script, profiles, script_body  # noqa: F401


@pytest.fixture
def device(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEBOX_DUBDUO_WORKER", "1")
    state = tmp_path / "gpu-state"
    state.mkdir(mode=0o700)
    free = [16384]
    probes = []
    tick = [0.0]

    def probe(query):
        assert query == "memory.free"
        probes.append(free[0])
        return str(free[0])

    def sleep(seconds):
        tick[0] += seconds

    monkeypatch.setattr(gpu, "state_directory", lambda: state)
    monkeypatch.setattr(gpu, "_probe", probe)
    monkeypatch.setattr(gpu, "admission", partial(gpu.admission, sleeper=sleep, monotonic=lambda: tick[0]))

    async def no_model(ctx):
        pass

    for name in ("fit", "autofit", "mix"):
        monkeypatch.setitem(jobs._STAGES, name, replace(jobs._STAGES[name], fn=no_model))
    return state, free, probes


def generate(api, project_id):
    response = api.post(f"/dub/projects/{project_id}/generate", json={"language": "vi"})
    assert response.status_code == 200, response.text
    return response.json()["id"]


@pytest.mark.parametrize("terminal", ["done", "failed", "cancelled"])
def test_voice_job_holds_the_window_gate_until_models_are_released(
    client, script_body, device, monkeypatch, terminal  # noqa: F811
):
    state, free, probes = device
    model_loaded, exit_generate = Event(), Event()
    unloading, finish_unload = Event(), Event()

    async def run_generate(ctx):
        free[0] -= 4096
        model_loaded.set()
        assert await asyncio.to_thread(exit_generate.wait, 10)
        ctx.check_cancel()
        if terminal == "failed":
            raise jobs.StageError("Synthetic stage failure", code="test_stage_failure")

    def unload():
        unloading.set()
        assert finish_unload.wait(10)
        free[0] += 4096
        return ["SyntheticModel"]

    monkeypatch.setitem(jobs._STAGES, "generate", replace(jobs._STAGES["generate"], fn=run_generate))
    monkeypatch.setattr(backends, "unload_all_loaded_models", unload)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done"
    assert probes == []
    job_id = generate(client, project)
    try:
        assert model_loaded.wait(10)
        if terminal == "cancelled":
            assert client.post(f"/dub/jobs/{job_id}/cancel").status_code == 200
        exit_generate.set()
        assert unloading.wait(10)
        assert client.get(f"/dub/jobs/{job_id}").json()["status"] == "running"
        assert probes == [16384]
        assert free[0] == 12288
        with pytest.raises(gpu.GPUFailure, match="GPU_WINDOW_GATE_BUSY"), gpu.window_gate(
            exclusive=True, directory=state, max_wait_seconds=0
        ):
            pytest.fail("The exclusive window overlapped a loaded Voicebox model")
    finally:
        exit_generate.set()
        finish_unload.set()
    assert wait_job(client, job_id, timeout=10)["status"] == terminal
    assert free[0] == 16384
    with gpu.window_gate(exclusive=True, directory=state, max_wait_seconds=0):
        pass


@pytest.mark.parametrize("unavailable", ["vram", "training_window"])
def test_gpu_contention_stops_before_voice_and_can_be_retried(
    client, script_body, device, monkeypatch, unavailable  # noqa: F811
):
    state, free, probes = device
    voice_calls = []

    async def run_generate(ctx):
        voice_calls.append(ctx.job_id)

    monkeypatch.setitem(jobs._STAGES, "generate", replace(jobs._STAGES["generate"], fn=run_generate))
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done"
    lease = gpu.lease_path(state)
    if unavailable == "training_window":
        lease.touch()
    else:
        free[0] = 0
    job_id = generate(client, project)
    blocked = wait_job(client, job_id, timeout=10)
    assert (blocked["status"], blocked["stage"], blocked["error_code"]) == (
        "failed", "clone", "GPU_VRAM_WAIT_EXHAUSTED"
    )
    assert voice_calls == []
    if unavailable == "training_window":
        assert probes == []
        lease.unlink()
    else:
        assert len(probes) > 1
        free[0] = 16384
    assert client.post(f"/dub/jobs/{job_id}/resume").status_code == 200
    assert wait_job(client, job_id, timeout=10)["status"] == "done"
    assert voice_calls == [job_id]


def test_cuda_oom_during_voice_load_stops_the_job(client, script_body, device, monkeypatch):  # noqa: F811
    class Model:
        device = "cpu"

        def _is_model_cached(self, size):
            return True

        def is_loaded(self):
            return False

    async def load(engine, size):
        raise RuntimeError("CUDA out of memory. Synthetic device detail")

    monkeypatch.setattr(backends, "get_tts_backend_for_engine", lambda engine: Model())
    monkeypatch.setattr(backends, "load_engine_model", load)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done"
    job = wait_job(client, generate(client, project), timeout=10)
    assert (job["status"], job["stage"], job["error_code"]) == ("failed", "generate", "GPU_CUDA_OOM")
    assert "Synthetic device detail" not in job["error"]
