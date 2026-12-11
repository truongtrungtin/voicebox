"""DubDuo #399: a relay LLM call never runs while OmniVoice holds the GPU.

In a DubDuo worker every translate and shorten request goes to DubDuo's relay, which answers
with an LLM on the same GPU. Live run 424d750b: OmniVoice was loaded for the generate job, an
autofit shorten request made the relay load its LLM, and OmniVoice's next allocation failed
(``GPU_CUDA_OOM``). The worker now lends the GPU: it unloads its models before the relay call,
and admits OmniVoice again (free VRAM, as at the job's start) before the next take. A GPU that
does not come back is an honest, stable wait code, never a CUDA OOM.

A synthetic device stands in for the GPU: OmniVoice and the LLM do not fit on it together.
"""

import json
from functools import partial

import pytest
from tools.training_studio_mvp import gpu_execution_v01 as gpu

from backend import backends
from backend.services import generation as generation_service
from backend.tests.dub_helpers import wait_job
from backend.tests.test_dub_translate import FakeLLM
from backend.tests.test_dub_voice import fake_tts  # noqa: F401
from backend.tests.test_dubduo_worker import client, create_script, profiles, script_body, vi_lines  # noqa: F401

TOTAL_MIB = 12288
DESKTOP_MIB = 700
SIZES = {"omnivoice": 5000, "llm": 8000}
SHORT = "Hẹn gặp lại."


class Device:
    """One GPU: what is resident, and every allocation that did not fit."""

    def __init__(self):
        self.resident: set[str] = set()
        self.ooms: list[str] = []
        self.llm_saw: list[set[str]] = []

    def free(self) -> int:
        return TOTAL_MIB - DESKTOP_MIB - sum(SIZES[name] for name in self.resident)


@pytest.fixture
def device(tmp_path, monkeypatch, fake_tts):  # noqa: F811
    monkeypatch.setenv("VOICEBOX_DUBDUO_WORKER", "1")
    state = tmp_path / "gpu-state"
    state.mkdir(mode=0o700)
    tick = [0.0]
    dev = Device()

    def probe(query):
        assert query == "memory.free"
        return str(max(dev.free(), 0))

    def sleep(seconds):
        tick[0] += seconds

    monkeypatch.setattr(gpu, "state_directory", lambda: state)
    monkeypatch.setattr(gpu, "_probe", probe)
    monkeypatch.setattr(gpu, "admission", partial(gpu.admission, sleeper=sleep, monotonic=lambda: tick[0]))

    voiced = generation_service.run_generation

    async def run_generation(**kwargs):
        # OmniVoice loads on first use; a take that cannot get its memory fails as the real
        # worker's run_generation records a CUDA OOM.
        if "omnivoice" not in dev.resident:
            dev.resident.add("omnivoice")
        if dev.free() < 0:
            dev.ooms.append(kwargs["text"])
            from backend.database import Generation, get_db

            db = next(get_db())
            try:
                gen = db.get(Generation, kwargs["generation_id"])
                gen.status, gen.error = "failed", generation_service.DUBDUO_GPU_OOM
                db.commit()
            finally:
                db.close()
            return
        await voiced(**kwargs)

    def unload_all(poll_seconds: float = 0.2) -> list[str]:
        unloaded = sorted(dev.resident & {"omnivoice"})
        dev.resident -= {"omnivoice"}
        return unloaded

    monkeypatch.setattr(generation_service, "run_generation", run_generation)
    monkeypatch.setattr(backends, "unload_all_loaded_models", unload_all)
    from backend.services.dub import voice

    monkeypatch.setattr(voice, "engine_ready", lambda engine, size: engine == "omnivoice")
    return dev


class RelayLLM(FakeLLM):
    """The relay: its LLM loads onto the device for the call. ``releases``: the relay unloads
    it before answering, as DubDuo's relay does; otherwise it stays resident."""

    def __init__(self, dev: Device, releases: bool = True):
        super().__init__()
        self.dev, self.releases = dev, releases
        self.script = [lambda payload: json.dumps({
            "translations": [{"id": row["id"], "text": SHORT} for row in payload["lines"]]
        })]

    async def generate(self, prompt, system=None, max_tokens=512, temperature=0.7, model_size=None, examples=None):
        self.dev.llm_saw.append(set(self.dev.resident))
        self.dev.resident.add("llm")
        try:
            return await super().generate(prompt, system, max_tokens, temperature, model_size, examples)
        finally:
            if self.releases:
                self.dev.resident.discard("llm")


def generate_job(api, project_id):
    response = api.post(f"/dub/projects/{project_id}/generate", json={"language": "vi"})
    assert response.status_code == 200, response.text
    return wait_job(api, response.json()["id"], timeout=30)


def test_an_autofit_relay_call_runs_with_omnivoice_released_and_the_job_finishes(
    client, script_body, device, monkeypatch  # noqa: F811
):
    llm = RelayLLM(device)
    monkeypatch.setattr(backends, "get_llm_backend", lambda: llm)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done", analysis

    job = generate_job(client, project)

    assert (job["status"], job["error_code"]) == ("done", None), job
    assert len(llm.prompts) == 1  # The one shorten request of the autofit round.
    assert device.llm_saw == [set()]  # Nothing of the worker's was on the GPU during the call.
    assert device.ooms == []
    assert vi_lines(client, project)[1]["translation"]["text"] == SHORT
    assert device.resident == set()  # The job's end still releases OmniVoice.


def test_a_gpu_that_does_not_come_back_after_the_relay_call_fails_with_a_wait_code(
    client, script_body, device, monkeypatch  # noqa: F811
):
    llm = RelayLLM(device, releases=False)
    monkeypatch.setattr(backends, "get_llm_backend", lambda: llm)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done", analysis

    job = generate_job(client, project)

    assert (job["status"], job["stage"], job["error_code"]) == ("failed", "autofit", "GPU_VRAM_WAIT_EXHAUSTED"), job
    assert device.llm_saw == [set()]
    assert device.ooms == []  # OmniVoice never loaded beside the LLM.


def test_the_relay_is_never_asked_while_omnivoice_could_not_be_released(
    client, script_body, device, monkeypatch  # noqa: F811
):
    llm = RelayLLM(device)
    monkeypatch.setattr(backends, "get_llm_backend", lambda: llm)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done", analysis

    def failed_sweep(poll_seconds: float = 0.2) -> list[str]:
        raise RuntimeError("synthetic unload failure")

    monkeypatch.setattr(backends, "unload_all_loaded_models", failed_sweep)
    job = generate_job(client, project)

    assert (job["status"], job["stage"], job["error_code"]) == ("failed", "autofit", "GPU_UNAVAILABLE"), job
    assert llm.prompts == []
    assert device.ooms == []


def test_a_resume_after_the_gpu_came_back_voices_the_shortened_line(
    client, script_body, device, monkeypatch  # noqa: F811
):
    llm = RelayLLM(device, releases=False)
    monkeypatch.setattr(backends, "get_llm_backend", lambda: llm)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done", analysis
    job = generate_job(client, project)
    assert (job["status"], job["error_code"]) == ("failed", "GPU_VRAM_WAIT_EXHAUSTED"), job
    # The failed wait left the line's take current: the mix never drops it as stale.
    assert vi_lines(client, project)[1]["translation"]["take_state"] == "ready"

    device.resident.discard("llm")  # The GPU is back.
    llm.releases = True
    assert client.post(f"/dub/jobs/{job['id']}/resume").status_code == 200
    resumed = wait_job(client, job["id"], timeout=30)

    assert (resumed["status"], resumed["error_code"]) == ("done", None), resumed
    draft = vi_lines(client, project)[1]["translation"]
    assert (draft["text"], draft["take_state"]) == (SHORT, "ready")
    assert device.ooms == []
