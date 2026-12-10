"""A DubDuo voice job gives the GPU back: every model unloaded, the allocator cache emptied (#378).

The device is synthetic: ``torch.cuda`` is replaced by a caching allocator
that keeps freed blocks reserved until ``empty_cache`` runs, as the real one does.
"""

import asyncio
import gc
import logging
import re
import weakref
from dataclasses import replace
from threading import Event

import pytest
import torch

from backend import backends
from backend.services.dub import jobs
from backend.tests.dub_helpers import wait_job
from backend.tests.test_dubduo_gpu_lifecycle import device, generate  # noqa: F401
from backend.tests.test_dubduo_worker import client, create_script, profiles, script_body  # noqa: F401

# Captured at import: the dub test client swaps in a fake sweep, and these tests need the real one.
REAL_SWEEP = backends.unload_all_loaded_models
MIB = 1024 * 1024
OTHER_PROCESSES_MIB = 2000
CONTEXT_MIB = 300
MODEL_MIB = 1650
WORKSPACE_MIB = 350


class SyntheticCuda:
    """A CUDA allocator in MiB: freed memory stays reserved until empty_cache."""

    total = 16384

    def __init__(self):
        self.allocated = 0
        self.reserved = 0
        self.peak = 0
        self.events = []

    def take(self, mib):
        self.allocated += mib
        self.reserved = max(self.reserved, self.allocated + WORKSPACE_MIB)
        self.peak = max(self.peak, self.reserved)

    def give_back(self, mib):
        self.allocated -= mib

    def install(self, monkeypatch):
        cuda = torch.cuda
        monkeypatch.setattr(cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(cuda, "synchronize", lambda *_: None)
        monkeypatch.setattr(cuda, "memory_allocated", lambda *_: self.allocated * MIB)
        monkeypatch.setattr(cuda, "memory_reserved", lambda *_: self.reserved * MIB)
        monkeypatch.setattr(cuda, "max_memory_reserved", lambda *_: self.peak * MIB)
        monkeypatch.setattr(cuda, "reset_peak_memory_stats", self._reset_peak)
        monkeypatch.setattr(cuda, "mem_get_info", self._mem_get_info)
        monkeypatch.setattr(cuda, "empty_cache", self._empty_cache)

    def _reset_peak(self, *_):
        self.peak = self.reserved

    def _mem_get_info(self, *_):
        used = OTHER_PROCESSES_MIB + CONTEXT_MIB + self.reserved
        return (self.total - used) * MIB, self.total * MIB

    def _empty_cache(self):
        self.events.append("empty_cache")
        self.reserved = self.allocated


class SyntheticVoiceModel:
    """A TTS backend the real sweep finds in the backend registry."""

    def __init__(self, cuda):
        self.cuda = cuda
        self.loaded = False

    def load(self):
        self.loaded = True
        self.cuda.take(MODEL_MIB)

    def is_loaded(self):
        return self.loaded

    def unload_model(self):
        self.cuda.events.append("unload")
        self.loaded = False
        self.cuda.give_back(MODEL_MIB)


@pytest.fixture
def cuda(monkeypatch):
    synthetic = SyntheticCuda()
    synthetic.install(monkeypatch)
    return synthetic


@pytest.fixture
def voice_model(cuda, monkeypatch):
    model = SyntheticVoiceModel(cuda)
    monkeypatch.setitem(backends._tts_backends, "synthetic-voice", model)
    monkeypatch.setattr(backends, "unload_all_loaded_models", REAL_SWEEP)
    return model


RELEASE_LINE = re.compile(r"dubduo_gpu_release job_id=(?P<job>\S+)(?P<numbers>( \w+=-?\d+)+)$")


def release_lines(caplog):
    lines = []
    for record in caplog.records:
        match = RELEASE_LINE.match(record.getMessage())
        if match:
            numbers = dict(item.split("=") for item in match["numbers"].split())
            lines.append((match["job"], {key: int(value) for key, value in numbers.items()}))
    return lines


@pytest.mark.parametrize("terminal", ["done", "failed", "cancelled"])
def test_a_voice_job_unloads_every_model_and_empties_the_allocator_cache(
    client, script_body, device, cuda, voice_model, monkeypatch, caplog, terminal  # noqa: F811
):
    loaded, leave_stage = Event(), Event()

    async def run_generate(ctx):
        voice_model.load()
        loaded.set()
        assert await asyncio.to_thread(leave_stage.wait, 10)
        ctx.check_cancel()
        if terminal == "failed":
            raise jobs.StageError("Synthetic stage failure", code="test_stage_failure")

    monkeypatch.setitem(jobs._STAGES, "generate", replace(jobs._STAGES["generate"], fn=run_generate))
    caplog.set_level(logging.INFO, logger=jobs.__name__)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done"
    job_id = generate(client, project)
    try:
        assert loaded.wait(10)
        if terminal == "cancelled":
            assert client.post(f"/dub/jobs/{job_id}/cancel").status_code == 200
    finally:
        leave_stage.set()
    assert wait_job(client, job_id, timeout=10)["status"] == terminal

    assert not voice_model.is_loaded()
    assert cuda.events == ["unload", "empty_cache"]
    assert (cuda.allocated, cuda.reserved) == (0, 0)
    assert release_lines(caplog) == [
        (
            job_id,
            {
                "models_unloaded": 1,
                "peak_reserved_mib": MODEL_MIB + WORKSPACE_MIB,
                "reserved_before_mib": MODEL_MIB + WORKSPACE_MIB,
                "reserved_after_mib": 0,
                "allocated_after_mib": 0,
                "device_used_before_mib": OTHER_PROCESSES_MIB + CONTEXT_MIB + MODEL_MIB + WORKSPACE_MIB,
                "device_used_after_mib": OTHER_PROCESSES_MIB + CONTEXT_MIB,
            },
        )
    ]


def test_a_job_whose_models_were_already_unloaded_still_empties_the_allocator_cache(
    client, script_body, device, cuda, voice_model, monkeypatch, caplog  # noqa: F811
):
    """Freed tensors (prompts, decoded audio) keep their blocks reserved even when no model is left to unload."""

    async def run_generate(ctx):
        cuda.take(MODEL_MIB)
        cuda.give_back(MODEL_MIB)

    monkeypatch.setitem(jobs._STAGES, "generate", replace(jobs._STAGES["generate"], fn=run_generate))
    caplog.set_level(logging.INFO, logger=jobs.__name__)
    project, analysis = create_script(client, script_body)
    assert analysis["status"] == "done"
    job_id = generate(client, project)
    assert wait_job(client, job_id, timeout=10)["status"] == "done"

    assert cuda.events == ["empty_cache"]
    assert cuda.reserved == 0
    [(logged_job, numbers)] = release_lines(caplog)
    assert logged_job == job_id
    assert (numbers["models_unloaded"], numbers["reserved_before_mib"], numbers["reserved_after_mib"]) == (
        0, MODEL_MIB + WORKSPACE_MIB, 0
    )


def test_omnivoice_unload_releases_the_codec_the_installed_transformers_caches():
    """transformers >= 5.3 ships the Higgs codec itself, with the same ``@lru_cache`` on an instance method.

    The worker then never imports the vendored copy, so clearing only the vendored
    cache leaves every loaded codec pinned on the device for the life of the process.
    """
    from backend.utils.transformers5_compat import install

    install()
    codec_module = pytest.importorskip("transformers.models.higgs_audio_v2_tokenizer.modeling_higgs_audio_v2_tokenizer")
    from backend.backends.omnivoice_backend import OmniVoiceBackend

    class Codec:
        pass

    codec = Codec()
    pinned = weakref.ref(codec)
    codec_module.HiggsAudioV2TokenizerPreTrainedModel._get_conv1d_layers(codec, torch.nn.Conv1d(1, 1, 1))
    del codec
    gc.collect()
    assert pinned() is not None, "the upstream cache no longer pins its instance; revisit the workaround"

    backend = OmniVoiceBackend()
    backend.model = object()
    backend._device = "cpu"
    backend.unload_model()
    gc.collect()

    assert pinned() is None
