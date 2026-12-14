import asyncio
import base64
import json
import uuid
from collections.abc import Awaitable, Callable

import httpx

from voice_assist.config.settings import Settings
from voice_assist.providers.errors import SpeechProviderError

_CLOUD_STT = frozenset(
    {"deepgram", "assemblyai", "speechmatics", "soniox", "azure", "google", "amazon"}
)


def _ext(mime_type: str) -> str:
    mime = (mime_type or "").split(";")[0].strip().lower()
    if "webm" in mime:
        return "webm"
    if "mpeg" in mime or "mp3" in mime:
        return "mp3"
    if "ogg" in mime:
        return "ogg"
    if "flac" in mime:
        return "flac"
    return "wav"


def _fail(response: httpx.Response, label: str) -> None:
    if response.status_code < 400:
        return
    body = response.text[:500]
    raise SpeechProviderError(f"{label} returned {response.status_code}: {body}")


async def _wait_for(
    fetch: Callable[[], Awaitable[dict]],
    *,
    done,
    failed,
    timeout: float = 90,
) -> dict:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        data = await fetch()
        if failed(data):
            message = data.get("error") or data.get("error_message") or data
            raise SpeechProviderError(f"Transcription failed: {message}")
        if done(data):
            return data
        if loop.time() > deadline:
            raise SpeechProviderError("Transcription timed out before the provider finished.")
        await asyncio.sleep(1)


class CloudSpeechToText:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def transcribe(self, audio_bytes: bytes, *, mime_type: str = "audio/wav") -> str:
        backend = self._settings.resolved_speech_stt_backend()
        if backend not in _CLOUD_STT:
            raise SpeechProviderError(f"No cloud speech-to-text client for '{backend}'.")
        language = self._settings.speech_language or "fa"
        model = self._settings.speech_stt_model
        call = {
            "deepgram": self._deepgram,
            "assemblyai": self._assemblyai,
            "speechmatics": self._speechmatics,
            "soniox": self._soniox,
            "azure": self._azure,
            "google": self._google,
            "amazon": self._amazon,
        }[backend]
        if backend == "amazon":
            return await asyncio.to_thread(self._amazon, audio_bytes, mime_type, language)
        return await call(audio_bytes, mime_type, language, model)

    async def _deepgram(self, audio: bytes, mime: str, language: str, model: str) -> str:
        key = self._settings.deepgram_api_key.strip()
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                "https://api.deepgram.com/v1/listen",
                params={"model": model or "nova-3", "language": language, "punctuate": "true"},
                headers={"Authorization": f"Token {key}", "Content-Type": mime or "audio/wav"},
                content=audio,
            )
        _fail(response, "Deepgram")
        data = response.json()
        try:
            return data["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise SpeechProviderError("Deepgram returned no transcript.") from exc

    async def _assemblyai(self, audio: bytes, mime: str, language: str, model: str) -> str:
        key = self._settings.assemblyai_api_key.strip()
        headers = {"authorization": key}
        async with httpx.AsyncClient(timeout=120) as client:
            uploaded = await client.post(
                "https://api.assemblyai.com/v2/upload",
                headers=headers,
                content=audio,
            )
            _fail(uploaded, "AssemblyAI upload")
            audio_url = uploaded.json().get("upload_url")
            if not audio_url:
                raise SpeechProviderError("AssemblyAI upload did not return a URL.")
            created = await client.post(
                "https://api.assemblyai.com/v2/transcript",
                headers=headers,
                json={
                    "audio_url": audio_url,
                    "language_code": language,
                    "speech_models": [model or "universal-3-6-pro"],
                },
            )
            _fail(created, "AssemblyAI")
            transcript_id = created.json().get("id")
            if not transcript_id:
                raise SpeechProviderError("AssemblyAI did not return a transcript id.")

            async def fetch() -> dict:
                polled = await client.get(
                    f"https://api.assemblyai.com/v2/transcript/{transcript_id}",
                    headers=headers,
                )
                _fail(polled, "AssemblyAI")
                return polled.json()

            data = await _wait_for(
                fetch,
                done=lambda item: item.get("status") == "completed",
                failed=lambda item: item.get("status") == "error",
            )
        return str(data.get("text") or "").strip()

    async def _speechmatics(self, audio: bytes, mime: str, language: str, model: str) -> str:
        key = self._settings.speechmatics_api_key.strip()
        config = {
            "type": "transcription",
            "transcription_config": {
                "language": language,
                "operating_point": model or "enhanced",
            },
        }
        headers = {"Authorization": f"Bearer {key}"}
        async with httpx.AsyncClient(timeout=120) as client:
            created = await client.post(
                "https://asr.api.speechmatics.com/v2/jobs/",
                headers=headers,
                data={"config": json.dumps(config)},
                files={"data_file": (f"audio.{_ext(mime)}", audio, mime or "audio/wav")},
            )
            _fail(created, "Speechmatics")
            job_id = created.json().get("id")
            if not job_id:
                raise SpeechProviderError("Speechmatics did not return a job id.")

            async def fetch() -> dict:
                polled = await client.get(
                    f"https://asr.api.speechmatics.com/v2/jobs/{job_id}",
                    headers=headers,
                )
                _fail(polled, "Speechmatics")
                body = polled.json()
                job = body.get("job") if isinstance(body.get("job"), dict) else body
                return job

            job = await _wait_for(
                fetch,
                done=lambda item: item.get("status") == "done",
                failed=lambda item: item.get("status") in {"rejected", "deleted", "error"},
            )
            del job
            transcript = await client.get(
                f"https://asr.api.speechmatics.com/v2/jobs/{job_id}/transcript",
                headers=headers,
                params={"format": "json"},
            )
        _fail(transcript, "Speechmatics")
        return _speechmatics_text(transcript.json())

    async def _soniox(self, audio: bytes, mime: str, language: str, model: str) -> str:
        key = self._settings.soniox_api_key.strip()
        headers = {"Authorization": f"Bearer {key}"}
        async with httpx.AsyncClient(timeout=120) as client:
            uploaded = await client.post(
                "https://api.soniox.com/v1/files",
                headers=headers,
                files={"file": (f"audio.{_ext(mime)}", audio, mime or "audio/wav")},
            )
            _fail(uploaded, "Soniox")
            file_body = uploaded.json()
            file_id = file_body.get("id") or file_body.get("file_id")
            if not file_id:
                raise SpeechProviderError("Soniox did not return a file id.")
            created = await client.post(
                "https://api.soniox.com/v1/transcriptions",
                headers=headers,
                json={
                    "model": model or "stt-async-v6",
                    "file_id": file_id,
                    "language_hints": [language],
                    "language_hints_strict": True,
                },
            )
            _fail(created, "Soniox")
            transcription_id = created.json().get("id")
            if not transcription_id:
                raise SpeechProviderError("Soniox did not return a transcription id.")

            async def fetch() -> dict:
                polled = await client.get(
                    f"https://api.soniox.com/v1/transcriptions/{transcription_id}",
                    headers=headers,
                )
                _fail(polled, "Soniox")
                return polled.json()

            await _wait_for(
                fetch,
                done=lambda item: item.get("status") == "completed",
                failed=lambda item: item.get("status") == "error",
            )
            transcript = await client.get(
                f"https://api.soniox.com/v1/transcriptions/{transcription_id}/transcript",
                headers=headers,
            )
        _fail(transcript, "Soniox")
        return _soniox_text(transcript.json())

    async def _azure(self, audio: bytes, mime: str, language: str, model: str) -> str:
        del model
        key = self._settings.azure_speech_key.strip()
        region = self._settings.azure_speech_region.strip() or "eastus"
        url = (
            f"https://{region}.stt.speech.microsoft.com"
            "/speech/recognition/conversation/cognitiveservices/v1"
        )
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                url,
                params={"language": language or "fa-IR", "format": "detailed"},
                headers={
                    "Ocp-Apim-Subscription-Key": key,
                    "Content-Type": mime or "audio/wav",
                    "Accept": "application/json",
                },
                content=audio,
            )
        _fail(response, "Azure Speech")
        data = response.json()
        text = data.get("DisplayText") or ""
        if not text:
            nbest = data.get("NBest") or []
            if nbest:
                text = nbest[0].get("Display") or nbest[0].get("Lexical") or ""
        return str(text).strip()

    async def _google(self, audio: bytes, mime: str, language: str, model: str) -> str:
        del mime
        project = self._settings.google_cloud_project.strip()
        key = self._settings.google_speech_api_key.strip()
        url = (
            "https://speech.googleapis.com/v2/projects/"
            f"{project}/locations/global/recognizers/_:recognize"
        )
        body = {
            "config": {
                "autoDecodingConfig": {},
                "languageCodes": [language or "fa-IR"],
                "model": model or "chirp_2",
            },
            "content": base64.b64encode(audio).decode("ascii"),
        }
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(url, params={"key": key}, json=body)
        _fail(response, "Google Chirp")
        return _google_text(response.json())

    def _amazon(self, audio: bytes, mime: str, language: str) -> str:
        try:
            import boto3
        except ImportError as exc:
            raise SpeechProviderError("Amazon Transcribe needs boto3. Install it with pip install boto3.") from exc

        bucket = self._settings.aws_transcribe_bucket.strip()
        region = self._settings.aws_region.strip() or "us-east-1"
        session = boto3.Session(
            aws_access_key_id=self._settings.aws_access_key_id.strip(),
            aws_secret_access_key=self._settings.aws_secret_access_key.strip(),
            region_name=region,
        )
        ext = _ext(mime)
        media_format = {"wav": "wav", "mp3": "mp3", "ogg": "ogg", "flac": "flac"}.get(ext)
        if media_format is None:
            raise SpeechProviderError("Amazon Transcribe in this app accepts WAV, MP3, FLAC, or OGG.")
        key = f"voice-assist/{uuid.uuid4().hex}.{ext}"
        job_name = f"va-{uuid.uuid4().hex}"
        s3 = session.client("s3")
        transcribe = session.client("transcribe")
        try:
            s3.put_object(Bucket=bucket, Key=key, Body=audio)
            transcribe.start_transcription_job(
                TranscriptionJobName=job_name,
                LanguageCode=language or "fa-IR",
                MediaFormat=media_format,
                Media={"MediaFileUri": f"s3://{bucket}/{key}"},
            )
            import time

            deadline = time.monotonic() + 90
            uri = ""
            while time.monotonic() < deadline:
                job = transcribe.get_transcription_job(TranscriptionJobName=job_name)
                status = job["TranscriptionJob"]["TranscriptionJobStatus"]
                if status == "COMPLETED":
                    uri = job["TranscriptionJob"]["Transcript"]["TranscriptFileUri"]
                    break
                if status == "FAILED":
                    reason = job["TranscriptionJob"].get("FailureReason") or status
                    raise SpeechProviderError(f"Amazon Transcribe failed: {reason}")
                time.sleep(1)
            if not uri:
                raise SpeechProviderError("Amazon Transcribe timed out.")
            import urllib.request

            with urllib.request.urlopen(uri, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            transcripts = payload.get("results", {}).get("transcripts") or []
            if not transcripts:
                return ""
            return str(transcripts[0].get("transcript") or "").strip()
        finally:
            try:
                transcribe.delete_transcription_job(TranscriptionJobName=job_name)
            except Exception:
                pass
            try:
                s3.delete_object(Bucket=bucket, Key=key)
            except Exception:
                pass


def _speechmatics_text(data: dict) -> str:
    parts: list[str] = []
    for result in data.get("results") or []:
        alternatives = result.get("alternatives") or []
        if not alternatives:
            continue
        content = str(alternatives[0].get("content") or "")
        if not content:
            continue
        if result.get("type") == "punctuation" and parts:
            parts[-1] = parts[-1] + content
        else:
            parts.append(content)
    return " ".join(parts).strip()


def _soniox_text(data: dict) -> str:
    if isinstance(data.get("text"), str):
        return data["text"].strip()
    tokens = data.get("tokens") or []
    return "".join(str(token.get("text") or "") for token in tokens).strip()


def _google_text(data: dict) -> str:
    parts: list[str] = []
    for result in data.get("results") or []:
        alternatives = result.get("alternatives") or []
        if alternatives:
            parts.append(str(alternatives[0].get("transcript") or ""))
        elif result.get("transcript"):
            parts.append(str(result["transcript"]))
    return " ".join(part for part in parts if part).strip()
