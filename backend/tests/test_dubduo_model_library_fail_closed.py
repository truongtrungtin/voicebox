"""DubDuo GH #391: the DubDuo worker never answers OmniVoice availability with a rule of its own.

Without the DubDuo checkout (its ``PYTHONPATH``) the worker cannot apply DubDuo's rule, so it says
"not installed" rather than guess. A complete snapshot in the HF cache is not enough.
"""

import hashlib
import os
import sys
from pathlib import Path

from huggingface_hub import constants

from backend.backends import omnivoice_backend


def _complete_snapshot(hub: Path) -> Path:
    repo_dir = hub / ("models--" + omnivoice_backend.OMNIVOICE_HF_REPO.replace("/", "--"))
    snapshot = repo_dir / "snapshots" / omnivoice_backend.DUBDUO_MODEL_REVISION
    for name in ("model.safetensors", "audio_tokenizer/model.safetensors"):
        blob = repo_dir / "blobs" / hashlib.sha256(name.encode()).hexdigest()
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(name.encode())
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(blob, link.parent))
    return snapshot


def test_without_the_dubduo_checkout_the_worker_reports_omnivoice_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEBOX_DUBDUO_WORKER", "1")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    _complete_snapshot(tmp_path / "hub")
    for name in ("tools", "tools.training_studio_mvp", "tools.training_studio_mvp.model_library_v1"):
        monkeypatch.setitem(sys.modules, name, None)  # as if the checkout were not on PYTHONPATH

    assert omnivoice_backend._dubduo_model_snapshot() is None
    assert omnivoice_backend.OmniVoiceBackend()._is_model_cached() is False
