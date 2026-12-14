from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from voice_assist.api.deps import get_assistant
from voice_assist.agent.voice_assistant import VoiceAssistant

router = APIRouter(tags=["media"])


@router.get("/media/{session_id}/{artifact_key}.mp3")
async def playback_mp3(
    session_id: str,
    artifact_key: str,
    assistant: VoiceAssistant = Depends(get_assistant),
) -> Response:
    key = artifact_key.removesuffix(".mp3") if artifact_key.endswith(".mp3") else artifact_key
    data = assistant.peek_playback_audio(session_id, key)
    if not data:
        raise HTTPException(status_code=404, detail="audio not found")
    return Response(content=data, media_type="audio/mpeg")