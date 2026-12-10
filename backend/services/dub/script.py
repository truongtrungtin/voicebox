"""Stage DubDuo's read-only inputs and load its script into the worker database."""

from pathlib import Path
from shutil import copyfile

import soundfile as sf

from ...database import DubProject
from ...utils import media
from . import projects, store
from .jobs import JobContext, StageError, stage
from .schemas import DubScript


def stage_script(project: DubProject, script: DubScript, folder: Path) -> None:
    """Snapshot the supplied WAVs into the worker's project directory."""
    stems = {kind: Path(path) for kind, path in script.stems.model_dump().items()}
    try:
        for path in stems.values():
            info = sf.info(path)
            if info.format not in ("WAV", "WAVEX", "RF64") or info.samplerate != 48000:
                raise projects.ProjectError("DubDuo stems must be 48 kHz WAV files.", code="bad_stems")
            if info.channels not in (1, 2) or not info.frames:
                raise projects.ProjectError("DubDuo stems must contain mono or stereo audio.", code="bad_stems")
        media.ensure_free_space(folder, sum(path.stat().st_size for path in stems.values()))
        for kind, path in stems.items():
            target = folder / f"{kind}.wav"
            copyfile(path, target)
            store.record_artifact(project, kind, target, store.file_fingerprint(target))
    except (OSError, sf.LibsndfileError, media.MediaError) as exc:
        raise projects.ProjectError("The supplied DubDuo stems could not be staged.", code="bad_stems") from exc
    rows = [line.model_dump() for line in script.lines]
    script_path = store.write_json(folder / "script.json", rows)
    store.record_artifact(project, "script", script_path, store.fingerprint(rows))


@stage("script", "Importing DubDuo script")
async def run_script(ctx: JobContext) -> None:
    project = ctx.project()
    script_path = store.artifact_path(project, "script")
    fingerprint = store.artifact_fingerprint(project, "script")
    if script_path is None:
        raise StageError("The staged DubDuo script is missing.", code="script_missing")
    if store.artifact_valid(project, "lines", fingerprint) is None:
        speakers = {speaker.label: speaker.id for speaker in projects.speakers_of(ctx.db, project.id)}
        rows = sorted(store.read_json(script_path), key=lambda line: (line["start"], line["end"]))
        for row in rows:
            row["speaker_id"] = speakers[row["speaker"]]
            row["flags"] = [projects.PROTECTED_LINE_FLAG] if row["protected"] else []
        lines = projects.replace_lines(ctx.db, project, rows)
        for line, row in zip(lines, rows, strict=True):
            if row["translation"] is not None:
                translation = projects.translation_for(ctx.db, line, "vi")
                translation.text = row["translation"]
                translation.status = "ready"
                translation.origin = "manual" if row["protected"] else "paste"
        store.record_artifact(project, "lines", script_path, fingerprint)
        ctx.db.commit()
    await ctx.progress(1.0)
