"""One-off generator for learning notebooks. Safe to re-run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def nb(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": cells,
    }


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


NOTEBOOKS = {
    "01_stt_speech_to_text.ipynb": [
        md(
            "# 01 — Speech-to-Text (STT)\n\n"
            "Goals:\n"
            "- Understand audio formats and sampling\n"
            "- Call OpenAI Whisper (or swap in faster-whisper locally)\n"
            "- Measure WER on short Persian/English samples\n\n"
            "Prereqs: `OPENAI_API_KEY` in `../.env`, `pip install -r ../requirements.txt`"
        ),
        code(
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path('..') / 'src'))\n\n"
            "from dotenv import load_dotenv\n"
            "load_dotenv(Path('..') / '.env')\n"
        ),
        code(
            "# Option A: transcribe a WAV file you place in notebooks/samples/\n"
            "from pathlib import Path\n"
            "import asyncio\n"
            "from voice_assist.config.settings import get_settings\n"
            "from voice_assist.stt.openai_whisper import OpenAIWhisperSTT\n\n"
            "SAMPLE = Path('samples/hello.wav')  # create or record your own\n"
            "settings = get_settings()\n"
            "stt = OpenAIWhisperSTT(settings)\n\n"
            "if SAMPLE.exists():\n"
            "    audio = SAMPLE.read_bytes()\n"
            "    text = asyncio.run(stt.transcribe(audio))\n"
            "    print('Transcript:', text)\n"
            "else:\n"
            "    print('Add', SAMPLE, 'or record via notebook 04 pipeline')"
        ),
        md("## Exercises\n1. Record 10 Persian booking phrases; note which numbers/dates fail.\n2. Add `language='fa'` if your provider supports it.\n3. Sketch latency budget for a 30s call."),
    ],
    "02_tts_text_to_speech.ipynb": [
        md("# 02 — Text-to-Speech (TTS)\n\nSynthesize short replies; save MP3; listen for pacing."),
        code(
            "import sys, asyncio\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path('..') / 'src'))\n"
            "from dotenv import load_dotenv\n"
            "load_dotenv(Path('..') / '.env')\n"
            "from voice_assist.config.settings import get_settings\n"
            "from voice_assist.tts.openai_tts import OpenAITTS\n\n"
            "settings = get_settings()\n"
            "tts = OpenAITTS(settings)\n"
            "text = 'رزرو شما برای بیست آذر ساعت ده ثبت شد.'\n"
            "audio = asyncio.run(tts.synthesize(text))\n"
            "out = Path('samples/reply.mp3')\n"
            "out.parent.mkdir(exist_ok=True)\n"
            "out.write_bytes(audio)\n"
            "print('Wrote', out, len(audio), 'bytes')"
        ),
    ],
    "03_llm_dialog_and_tools.ipynb": [
        md("# 03 — LLM dialog + CRM tools\n\nRun the booking agent on **text** with `MockCrmClient`."),
        code(
            "import sys, asyncio, uuid\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path('..') / 'src'))\n"
            "from dotenv import load_dotenv\n"
            "load_dotenv(Path('..') / '.env')\n"
            "from voice_assist.config.settings import get_settings\n"
            "from voice_assist.crm.mock_client import MockCrmClient\n"
            "from voice_assist.llm.booking_agent import BookingAgent\n\n"
            "settings = get_settings()\n"
            "agent = BookingAgent(settings, MockCrmClient())\n"
            "user = (\n"
            "    'سلام، می‌خوام برای سرویس svc_tour روز بیست آذر رزرو بگیرم. '\n"
            "    'شماره من ۰۹۱۲۱۲۳۴۵۶۷ است.'\n"
            ")\n"
            "print(asyncio.run(agent.reply(user)))"
        ),
        md("Exercise: add a tool `cancel_reservation` in `llm/tools.py` + `crm` client."),
    ],
    "04_voice_pipeline_local.ipynb": [
        md("# 04 — Local voice pipeline\n\nSTT → BookingAgent → TTS for one audio turn."),
        code(
            "import sys, asyncio\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path('..') / 'src'))\n"
            "from dotenv import load_dotenv\n"
            "load_dotenv(Path('..') / '.env')\n"
            "from voice_assist.config.settings import get_settings\n"
            "from voice_assist.crm.mock_client import MockCrmClient\n"
            "from voice_assist.llm.booking_agent import BookingAgent\n"
            "from voice_assist.stt.openai_whisper import OpenAIWhisperSTT\n"
            "from voice_assist.tts.openai_tts import OpenAITTS\n"
            "from voice_assist.agent.pipeline import VoicePipeline\n\n"
            "settings = get_settings()\n"
            "pipeline = VoicePipeline(\n"
            "    OpenAIWhisperSTT(settings),\n"
            "    BookingAgent(settings, MockCrmClient()),\n"
            "    OpenAITTS(settings),\n"
            ")\n"
            "sample = Path('samples/booking_request.wav')\n"
            "if sample.exists():\n"
            "    turn = asyncio.run(pipeline.process_audio_turn(sample.read_bytes()))\n"
            "    print('User:', turn.user_text)\n"
            "    print('Assistant:', turn.assistant_text)\n"
            "    Path('samples/assistant_reply.mp3').write_bytes(turn.assistant_audio or b'')\n"
            "else:\n"
            "    turn = asyncio.run(pipeline.process_text_turn('می‌خوام بلیط تور را رزرو کنم'))\n"
            "    print('Assistant:', turn.assistant_text)"
        ),
    ],
    "05_crm_integration.ipynb": [
        md("# 05 — CRM HTTP integration\n\nPoint `HttpCrmClient` at your staging API; adjust paths in `crm/http_client.py`."),
        code(
            "import sys, asyncio\n"
            "from datetime import date\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path('..') / 'src'))\n"
            "from dotenv import load_dotenv\n"
            "load_dotenv(Path('..') / '.env')\n"
            "from voice_assist.config.settings import get_settings\n"
            "from voice_assist.crm.http_client import HttpCrmClient\n\n"
            "settings = get_settings()\n"
            "crm = HttpCrmClient(settings)\n"
            "# Uncomment when CRM is ready:\n"
            "# slots = asyncio.run(crm.list_availability('svc_tour', date.today(), date.today()))\n"
            "# print(slots)"
        ),
    ],
    "06_telephony_twilio.ipynb": [
        md(
            "# 06 — Telephony (Twilio / SIP)\n\n"
            "1. `pip install twilio`\n"
            "2. `uvicorn voice_assist.api.app:app --reload` from `src` on PYTHONPATH\n"
            "3. Expose `/twilio/voice/inbound` via ngrok\n"
            "4. Twilio Console → Phone Number → Voice webhook\n\n"
            "Next step: Media Streams or Vapi/LiveKit for STT/LLM/TTS in real time."
        ),
        code(
            "# See src/voice_assist/telephony/twilio_webhooks.py\n"
            "print('Run: cd .. && PYTHONPATH=src uvicorn voice_assist.api.app:app --port 8000')"
        ),
    ],
    "07_openai_realtime_optional.ipynb": [
        md(
            "# 07 — OpenAI Realtime (optional full-duplex)\n\n"
            "Use when pipeline latency is too high. Study:\n"
            "- [OpenAI Realtime API](https://platform.openai.com/docs/guides/realtime)\n"
            "- Server VAD vs push-to-talk\n"
            "- Tool calling over data channel\n\n"
            "Keep CRM tools in a small backend; Realtime session only orchestrates speech."
        ),
        code("print('Implement Realtime session in week 3 if required by product.')"),
    ],
    "08_end_to_end_demo.ipynb": [
        md("# 08 — End-to-end checklist\n\n- [ ] Text agent demo\n- [ ] WAV turn\n- [ ] Staging CRM booking\n- [ ] Twilio test call\n- [ ] Logging + handoff"),
        code(
            "import subprocess, sys\n"
            "subprocess.run([sys.executable, '-m', 'pytest', '../tests'], check=False)"
        ),
    ],
}


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        path = NB_DIR / name
        path.write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()