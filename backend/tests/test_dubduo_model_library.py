"""DubDuo GH #391: DubDuo and Voicebox share one model library.

``DUBDUO_MODEL_ROOT`` names it. Its ``hub`` folder becomes this server's Hugging Face cache, so
a model either side downloads is there for both, and the DubDuo worker decides whether OmniVoice
is installed with the same rule DubDuo applies (``model_library_v1.installed``). These tests need
the DubDuo Backend checkout on ``PYTHONPATH``, as the worker does. No model is loaded.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
from huggingface_hub import constants

pytest.importorskip("tools.training_studio_mvp.model_library_v1")

from tools.training_studio_mvp import model_library_v1 as library  # noqa: E402
from tools.training_studio_mvp import tts_omnivoice_v1 as dubduo_omnivoice  # noqa: E402

from backend.backends import omnivoice_backend  # noqa: E402

FORK = Path(__file__).resolve().parents[2]


def _hub_file(hub: Path, repo: str, revision: str, name: str, data: bytes) -> Path:
    repo_dir = hub / ("models--" + repo.replace("/", "--"))
    blob = repo_dir / "blobs" / hashlib.sha256(data).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(data)
    link = repo_dir / "snapshots" / revision / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(blob, link.parent))
    return repo_dir / "snapshots" / revision


def _config_cache(env_overrides: dict) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items()
           if k not in ("DUBDUO_MODEL_ROOT", "VOICEBOX_MODELS_DIR", "HF_HUB_CACHE", "HF_HOME")}
    env.update(env_overrides)
    env["PYTHONPATH"] = os.pathsep.join([str(FORK), *sys.path])
    code = ("import os, backend.config; from huggingface_hub import constants; "
            "print(os.environ.get('HF_HUB_CACHE')); print(constants.HF_HUB_CACHE)")
    return subprocess.run([sys.executable, "-B", "-c", code], cwd=FORK, env=env,
                          capture_output=True, text=True, timeout=120, check=False)


def test_the_shared_model_root_is_the_hf_cache_of_this_server(tmp_path):
    root = tmp_path / "models"
    result = _config_cache({"DUBDUO_MODEL_ROOT": str(root),
                            "VOICEBOX_MODELS_DIR": str(tmp_path / "voicebox-only"),
                            "HF_HUB_CACHE": str(tmp_path / "elsewhere")})

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [str(root / "hub")] * 2


def test_without_a_shared_root_the_voicebox_setting_is_unchanged(tmp_path):
    result = _config_cache({"VOICEBOX_MODELS_DIR": str(tmp_path / "voicebox-only")})

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [str(tmp_path / "voicebox-only")] * 2


def test_a_shared_root_that_is_not_absolute_stops_the_server(tmp_path):
    result = _config_cache({"DUBDUO_MODEL_ROOT": "relative/models"})

    assert result.returncode != 0
    assert "MODEL_ROOT_INVALID" in result.stderr


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """The DubDuo worker with a shared root, as ``backend.config`` sets it up."""
    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setenv("VOICEBOX_DUBDUO_WORKER", "1")
    monkeypatch.setenv("DUBDUO_MODEL_ROOT", str(root))
    monkeypatch.setenv("HF_HUB_CACHE", str(root / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(root / "hub"))
    return root


def test_the_worker_loads_omnivoice_from_the_shared_root(shared):
    model = library.OMNIVOICE
    for name in model.files:
        snapshot = _hub_file(shared / "hub", model.repo_id, model.revision, name, name.encode())

    assert omnivoice_backend._dubduo_model_snapshot() == snapshot
    assert omnivoice_backend.OmniVoiceBackend()._is_model_cached() is True


@pytest.mark.parametrize("files", [(), ("model.safetensors",), ("audio_tokenizer/model.safetensors",),
                                   ("model.safetensors", "audio_tokenizer/model.safetensors")])
def test_both_pipelines_see_the_same_availability(shared, files):
    model = library.OMNIVOICE
    for name in files:
        _hub_file(shared / "hub", model.repo_id, model.revision, name, name.encode())

    voicebox = omnivoice_backend._dubduo_model_snapshot()
    dubduo = dubduo_omnivoice.installed()

    assert voicebox == dubduo
    assert (voicebox is not None) == (len(files) == 2)


def test_a_weight_outside_the_shared_root_is_not_available_to_either(shared, tmp_path):
    model = library.OMNIVOICE
    snapshot = _hub_file(shared / "hub", model.repo_id, model.revision, "audio_tokenizer/model.safetensors", b"t")
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"weights")
    (snapshot / "model.safetensors").symlink_to(outside)

    assert omnivoice_backend._dubduo_model_snapshot() is None
    assert dubduo_omnivoice.installed() is None


def test_both_pipelines_pin_the_same_omnivoice_revision():
    assert (omnivoice_backend.OMNIVOICE_HF_REPO, omnivoice_backend.DUBDUO_MODEL_REVISION) == (
        library.OMNIVOICE.repo_id, library.OMNIVOICE.revision)
