from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".flac", ".mp3", ".mpeg", ".mpga", ".ogg", ".wav"}
COHERE_URL = "https://api.cohere.com/v2/audio/transcriptions"
DEFAULT_MODEL = "cohere-transcribe-03-2026"
DEFAULT_LANGUAGE = "vi"

DEMO_SAMPLES = [
    {
        "filename": "common_voice_vi_23901118.mp3",
        "label": "Khi con có mẹ",
        "reference": "Khi con có mẹ",
    },
    {
        "filename": "common_voice_vi_23901121.mp3",
        "label": "Nước chảy trên sông",
        "reference": "Nước chảy trên sông",
    },
    {
        "filename": "common_voice_vi_23901286.mp3",
        "label": "Bánh kẹo nước ngọt",
        "reference": "Bánh kẹo nước ngọt",
    },
]

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATASET_CLIPS_DIR = BASE_DIR.parent / "dataset" / "clips"

app = FastAPI(title="Vietnamese Speech-to-Text with Cohere", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _get_model_name() -> str:
    return os.getenv("COHERE_TRANSCRIBE_MODEL", DEFAULT_MODEL)


def _get_language() -> str:
    return os.getenv("COHERE_TRANSCRIBE_LANGUAGE", DEFAULT_LANGUAGE)


def _get_timeout_seconds() -> float:
    return float(os.getenv("COHERE_TIMEOUT_SECONDS", "60"))


def _require_api_key() -> str:
    api_key = os.getenv("COHERE_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Missing COHERE_API_KEY. Add it to your environment before running.",
        )
    return api_key


def _validate_audio_file(file: UploadFile, file_bytes: bytes) -> None:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Audio file name is required.")

    extension = Path(file.filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Allowed: flac, mp3, mpeg, mpga, ogg, wav.",
        )

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail="Audio file exceeds 25MB limit required by Cohere.",
        )


def _sample_path(filename: str) -> Path:
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported sample format.")

    sample_path = DATASET_CLIPS_DIR / filename
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample audio not found.")
    return sample_path


def _sample_metadata(item: dict[str, str]) -> dict[str, str]:
    return {
        "filename": item["filename"],
        "label": item["label"],
        "reference": item["reference"],
        "url": f"/api/samples/{item['filename']}",
    }


def _sample_list() -> list[dict[str, str]]:
    return [_sample_metadata(item) for item in DEMO_SAMPLES]


async def _cohere_transcribe(filename: str, file_bytes: bytes) -> dict[str, Any]:
    api_key = _require_api_key()
    model = _get_model_name()
    language = _get_language()
    timeout_seconds = _get_timeout_seconds()

    headers = {"Authorization": f"Bearer {api_key}"}
    data = {"model": model, "language": language}
    files = {"file": (filename, file_bytes, "application/octet-stream")}

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.post(COHERE_URL, headers=headers, data=data, files=files)
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Request to Cohere timed out. Please try again.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Cannot reach Cohere API at the moment.") from exc

    if response.status_code == 200:
        return response.json()

    status_map = {
        400: (422, "Invalid audio payload for transcription."),
        401: (401, "Unauthorized. Please check COHERE_API_KEY."),
        422: (422, "Invalid audio payload for transcription."),
        429: (429, "Rate limit exceeded. Please retry shortly."),
    }

    mapped = status_map.get(response.status_code)
    if mapped:
        raise HTTPException(status_code=mapped[0], detail=mapped[1])

    if 500 <= response.status_code < 600:
        raise HTTPException(status_code=502, detail="Cohere service is unavailable. Please retry later.")

    raise HTTPException(status_code=502, detail=f"Unexpected Cohere response: {response.status_code}")


@app.get("/")
async def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "viet-stt-cohere"}


@app.get("/api/config")
async def config() -> dict[str, Any]:
    return {
        "model": _get_model_name(),
        "language": _get_language(),
        "max_file_size_bytes": MAX_FILE_SIZE_BYTES,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "samples": _sample_list(),
    }


@app.get("/api/samples")
async def samples() -> dict[str, Any]:
    return {"samples": _sample_list()}


@app.get("/api/samples/{filename}")
async def sample_audio(filename: str) -> FileResponse:
    return FileResponse(_sample_path(filename), filename=filename)


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...)) -> dict[str, Any]:
    file_bytes = await file.read()
    _validate_audio_file(file, file_bytes)

    response_json = await _cohere_transcribe(file.filename or "audio.wav", file_bytes)
    text = str(response_json.get("text", "")).strip()

    return {
        "text": text,
        "model": _get_model_name(),
        "language": _get_language(),
        "input_filename": file.filename,
        "file_size_bytes": len(file_bytes),
        "transcribed_at": datetime.now(timezone.utc).isoformat(),
    }
