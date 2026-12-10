"""The DubDuo script and line-edit contracts through Voicebox's dub API."""

import json

import numpy as np
import pytest

from backend.database import VoiceProfile
from backend.database import session as db_session
from backend.tests.dub_helpers import FakeSTT, make_client, make_video, wait_job, write_wav
from backend.tests.test_dub_translate import FakeLLM
from backend.tests.test_dub_voice import fake_tts  # noqa: F401


@pytest.fixture
def client(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch) as api:
        yield api


@pytest.fixture
def profiles(client):
    with db_session.SessionLocal() as db:
        voices = [VoiceProfile(name=name) for name in ("Speaker A", "Speaker B", "Line voice")]
        db.add_all(voices)
        db.flush()
        ids = [voice.id for voice in voices]
        db.commit()
    return ids


@pytest.fixture
def script_body(tmp_path, profiles):
    video = make_video(tmp_path / "script.mp4", seconds=6)
    t = np.arange(6 * 48000) / 48000
    vocals = write_wav(tmp_path / "vocals.wav", np.column_stack([0.15 * np.sin(t * 880 * np.pi)] * 2), 48000)
    background = write_wav(tmp_path / "background.wav", np.column_stack([0.08 * np.sin(t * 200 * np.pi)] * 2), 48000)
    return {
        "path": str(video), "consent": True, "source_language": "en", "target_languages": ["vi"],
        "script": {
            "speakers": [
                {"label": "A", "name": "Speaker A", "profile_id": profiles[0]},
                {"label": "B", "name": "Speaker B", "profile_id": profiles[1]},
            ],
            "lines": [
                {"start": 0.3, "end": 1.2, "speaker": "A", "text": "Good morning.",
                 "translation": "Chúc bạn có một buổi sáng thật vui vẻ và bình an.", "protected": True},
                {"start": 2.1, "end": 3.0, "speaker": "B", "text": "See you soon.",
                 "voice_profile_id": profiles[2], "translation": "Tôi hy vọng sẽ sớm được gặp lại bạn."},
            ],
            "stems": {"vocals": str(vocals), "background": str(background)},
        },
    }


def create_script(client, body):
    response = client.post("/dub/projects", json=body)
    assert response.status_code == 200, response.text
    created = response.json()
    return created["project"]["id"], wait_job(client, created["job"]["id"])


def vi_lines(client, project_id):
    return client.get(f"/dub/projects/{project_id}/lines", params={"lang": "vi"}).json()["lines"]


def test_script_uses_supplied_speakers_lines_and_stems(client, script_body, profiles):
    pid, job = create_script(client, script_body)
    assert job["status"] == "done", job
    speakers = client.get(f"/dub/projects/{pid}/speakers").json()["speakers"]
    assert [(s["label"], s["name"], s["profile_id"]) for s in speakers] == [
        ("A", "Speaker A", profiles[0]), ("B", "Speaker B", profiles[1])
    ]
    lines = vi_lines(client, pid)
    assert [(line["start"], line["end"], line["speaker_id"], line["source_text"], line["voice_profile_id"])
            for line in lines] == [
        (0.3, 1.2, speakers[0]["id"], "Good morning.", None),
        (2.1, 3.0, speakers[1]["id"], "See you soon.", profiles[2]),
    ]
    assert [line["translation"]["text"] for line in lines] == [
        "Chúc bạn có một buổi sáng thật vui vẻ và bình an.", "Tôi hy vọng sẽ sớm được gặp lại bạn."
    ]
    assert not FakeSTT.calls
    for stem, path in script_body["script"]["stems"].items():
        with open(path, "rb") as expected:
            assert client.get(f"/dub/projects/{pid}/media/{stem}").content == expected.read()


def test_autofit_preserves_protected_vietnamese_and_shortens_draft(
    client, script_body, monkeypatch, fake_tts  # noqa: F811
):
    from backend import backends
    from backend.services.dub import voice

    llm = FakeLLM()
    llm.script = [
        lambda payload: json.dumps({
            "translations": [{"id": row["id"], "text": "Hẹn gặp lại."} for row in payload["lines"]]
        })
    ]
    monkeypatch.setattr(backends, "get_llm_backend", lambda: llm)
    monkeypatch.setattr(voice, "engine_ready", lambda engine, size: engine == "omnivoice")

    pid, analysis = create_script(client, script_body)
    assert analysis["status"] == "done", analysis
    response = client.post(f"/dub/projects/{pid}/generate", json={"language": "vi"})
    assert response.status_code == 200, response.text
    job = wait_job(client, response.json()["id"])
    assert job["status"] == "done", job
    protected, draft = [line["translation"] for line in vi_lines(client, pid)]
    assert protected["text"] == "Chúc bạn có một buổi sáng thật vui vẻ và bình an."
    assert protected["fit_status"] == "overflow"
    assert draft["text"] == "Hẹn gặp lại."
    assert all(
        line["text"] != protected["text"]
        for prompt in llm.prompts
        for line in prompt["payload"]["lines"]
    )


def test_line_edit_changes_speaker_voice_and_take_state(client, script_body, profiles, monkeypatch, fake_tts):  # noqa: F811
    from backend.services.dub import voice

    monkeypatch.setattr(voice, "engine_ready", lambda engine, size: engine == "omnivoice")
    script_body["script"]["lines"][0]["translation"] = "Xin chào."
    script_body["script"]["lines"][1]["translation"] = "Tạm biệt."
    pid, analysis = create_script(client, script_body)
    assert analysis["status"] == "done", analysis
    response = client.post(f"/dub/projects/{pid}/generate", json={"language": "vi"})
    assert response.status_code == 200, response.text
    job = wait_job(client, response.json()["id"])
    assert job["status"] == "done", job
    line = vi_lines(client, pid)[0]
    assert line["translation"]["take_state"] == "ready"
    speaker = client.get(f"/dub/projects/{pid}/speakers").json()["speakers"][1]
    edit = {"id": line["id"], "speaker_id": speaker["id"], "voice_profile_id": profiles[2]}
    saved = client.patch(f"/dub/projects/{pid}/lines", json={"language": "vi", "edits": [edit]})
    assert saved.status_code == 200, saved.text
    updated = vi_lines(client, pid)[0]
    assert (updated["speaker_id"], updated["voice_profile_id"]) == (speaker["id"], profiles[2])
    assert updated["translation"]["take_state"] == "stale"
    edit = {"id": line["id"], "voice_profile_id": None}
    assert client.patch(f"/dub/projects/{pid}/lines", json={"language": "vi", "edits": [edit]}).status_code == 200
    assert vi_lines(client, pid)[0]["voice_profile_id"] is None


def test_worker_accepts_vi_and_advertises_only_english_and_vietnamese(monkeypatch):
    from backend.backends import get_tts_model_configs
    from backend.models import GenerationRequest, VoiceProfileCreate

    monkeypatch.setenv("VOICEBOX_DUBDUO_WORKER", "1")
    assert VoiceProfileCreate(name="Example", language="vi").language == "vi"
    assert GenerationRequest(profile_id="p1", text="Xin chào.", language="vi").language == "vi"
    assert {lang for config in get_tts_model_configs() for lang in config.languages} == {"en", "vi"}
    assert [config.languages for config in get_tts_model_configs() if config.engine == "omnivoice"] == [["en", "vi"]]


def test_script_rejects_an_unsupported_dub_language(client, script_body):
    script_body["target_languages"] = ["vie"]
    assert client.post("/dub/projects", json=script_body).status_code in (400, 422)


def test_transformers_five_offline_guard_restores_hub_state(monkeypatch):
    from huggingface_hub import constants
    from transformers.utils import hub

    from backend.utils.hf_offline_patch import force_offline_if_cached

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert not hub.is_offline_mode()
    with force_offline_if_cached(True, "example"):
        assert hub.is_offline_mode()
    assert not hub.is_offline_mode()
