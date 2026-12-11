"""DubDuo #372: a script project is created without starting anything, then started.

DubDuo pushes its glossary onto the worker project before any step can translate, so it creates
the project with ``start: false`` (nothing queued, ``job`` null), sets the glossary, then starts
the project's analyze job with ``POST /dub/projects/{id}/start`` (with ``auto_generate`` the
dub steps follow analysis, as they do when a project is created with it).
"""

from backend.tests.dub_helpers import wait_job
from backend.tests.test_dubduo_worker import client, profiles, script_body, vi_lines  # noqa: F401

DUB_STEPS = ["prepare", "script", "clone", "translate@vi", "generate@vi", "fit@vi", "autofit@vi", "mix@vi"]
GLOSSARY = [{"source": "Kamehameha", "target": "Kê-mê-ha-mê-ha", "keep": False, "language": "vi"}]


def create_unstarted(api, body):
    response = api.post("/dub/projects", json=dict(body, start=False))
    assert response.status_code == 200, response.text
    created = response.json()
    assert created["job"] is None
    return created["project"]["id"]


def project_jobs(api, pid):
    response = api.get(f"/dub/projects/{pid}/jobs")
    assert response.status_code == 200, response.text
    return response.json()


def test_an_unstarted_script_project_queues_nothing_until_it_is_started(client, script_body):  # noqa: F811
    pid = create_unstarted(client, script_body)
    assert project_jobs(client, pid) == []
    assert client.get(f"/dub/projects/{pid}").json()["status"] == "new"

    # The glossary lands before anything runs.
    patched = client.patch(f"/dub/projects/{pid}", json={"glossary": GLOSSARY})
    assert patched.status_code == 200, patched.text
    assert project_jobs(client, pid) == []

    started = client.post(f"/dub/projects/{pid}/start", json={})
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["kind"] == "analyze"
    assert job["project_id"] == pid
    assert job["steps"] == ["prepare", "script"]
    assert [j["id"] for j in project_jobs(client, pid)] == [job["id"]]
    assert wait_job(client, job["id"])["status"] == "done"
    # The script's lines, as a project created and started at once has them.
    assert [line["source_text"] for line in vi_lines(client, pid)] == ["Good morning.", "See you soon."]


def test_starting_with_auto_generate_queues_the_whole_dub(client, script_body):  # noqa: F811
    pid = create_unstarted(client, script_body)
    started = client.post(f"/dub/projects/{pid}/start", json={"auto_generate": True})
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["kind"] == "analyze"
    assert job["steps"] == DUB_STEPS
    assert job["params"]["auto_generate"] is True
    client.post(f"/dub/jobs/{job['id']}/cancel")
    wait_job(client, job["id"])


def test_a_started_project_is_never_started_twice(client, script_body):  # noqa: F811
    pid = create_unstarted(client, script_body)
    first = client.post(f"/dub/projects/{pid}/start", json={})
    assert first.status_code == 200, first.text
    wait_job(client, first.json()["id"])

    again = client.post(f"/dub/projects/{pid}/start", json={"auto_generate": True})
    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "already_started"
    assert [j["id"] for j in project_jobs(client, pid)] == [first.json()["id"]]


def test_a_project_created_started_cannot_be_started_again(client, script_body):  # noqa: F811
    created = client.post("/dub/projects", json=script_body)
    assert created.status_code == 200, created.text
    pid, job = created.json()["project"]["id"], created.json()["job"]
    wait_job(client, job["id"])
    again = client.post(f"/dub/projects/{pid}/start", json={})
    assert again.status_code == 409
    assert again.json()["detail"]["code"] == "already_started"


def test_only_a_script_project_can_wait_to_be_started(client, script_body):  # noqa: F811
    body = {k: v for k, v in script_body.items() if k != "script"}
    refused = client.post("/dub/projects", json=dict(body, start=False))
    assert refused.status_code == 400
    assert refused.json()["detail"]["code"] == "start_requires_script"


def test_starting_an_unknown_project_is_not_found(client):  # noqa: F811
    missing = client.post("/dub/projects/00000000-0000-0000-0000-000000000000/start", json={})
    assert missing.status_code == 404
