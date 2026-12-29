"""
Live / real-time routes.

POST /analyze-text
WebSocket /ws/tts-stream, WebSocket /ws/transcribe
POST /livekit/token, GET /livekit/rooms
"""

import asyncio
import json
import logging
import time as _time
import uuid

import httpx
import websockets
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from jose import jwt
from pydantic import BaseModel
from starlette.responses import StreamingResponse

from config import (
    LIVEKIT_API_KEY, LIVEKIT_API_SECRET, LIVEKIT_INTERNAL_URL,
    LIVEKIT_WS_URL, WHISPER_LIVE_URL,
)
from core.required_settings import require_settings
from llm import _stream_llm_runner
from models import AnalyzeTextRequest
from services import chat_svc as _chat_svc
from services.llm_prefs import _resolve_task_llm
from services.llm_prefs_svc import _get_workspace_llm_preferences
from services.meetings_svc import analyze_with_llm as _meetings_analyze_with_llm
from services.meetings_svc import save_meeting as _meetings_save_meeting
from services.saved_tasks import union
from services.text_svc import SentenceBuffer
from services.utils import _json_line

router = APIRouter()
logger = logging.getLogger("meeting-analyzer")


# ---------------------------------------------------------------------------
# Analyze text
# ---------------------------------------------------------------------------

@router.post("/analyze-text")
async def analyze_text(request: Request, body: AnalyzeTextRequest):
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required.")

    pool = request.app.state.db_pool

    async def stream():
        yield json.dumps({"status": "Analyzing with selected model..."}) + "\n"
        try:
            analysis, _ = await _meetings_analyze_with_llm(pool, text, body.workspace_id)
        except Exception as e:
            logger.error("LLM analysis failed for text input: %s", e)
            yield json.dumps({"error": f"Analysis failed: {e}"}) + "\n"
            return

        try:
            meeting_id = await _meetings_save_meeting(
                pool, "live-transcription", text, analysis, body.workspace_id,
                user_id=getattr(request.state, "user_id", None),
            )
        except Exception as e:
            logger.error("Save failed for text input: %s", e)
            yield json.dumps({"error": f"Failed to save meeting: {e}"}) + "\n"
            return

        result = {
            "id": meeting_id,
            "transcript": text,
            "summary": analysis.get("summary", ""),
            "action_items": analysis.get("action_items", []),
            "todos": analysis.get("todos", []),
            "email_body": analysis.get("email_body", ""),
        }
        yield _json_line({"result": result})

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# ---------------------------------------------------------------------------
# TTS streaming WebSocket
# ---------------------------------------------------------------------------

@router.websocket("/ws/tts-stream")
async def ws_tts_stream(ws: WebSocket):
    from main_live import _ensure_ws_user_workspace, synthesize_and_send
    await ws.accept()
    try:
        if not ws.app.state.piper_voice:
            await ws.send_json({"type": "error", "message": "Streaming TTS not available — Piper model not loaded"})
            await ws.close()
            return

        pool = ws.app.state.db_pool
        request_data = await ws.receive_json()
        question = request_data.get("question", "").strip()
        messages = request_data.get("messages") if isinstance(request_data.get("messages"), list) else None
        meeting_ids = request_data.get("meeting_ids", [])
        include_transcripts = request_data.get("include_transcripts", [])
        include_document_ids = request_data.get("include_document_ids", [])
        include_research_ids = request_data.get("include_research_ids", [])
        workspace_id = request_data.get("workspace_id")
        chat_session_id = request_data.get("chat_session_id")

        if workspace_id is None:
            await ws.send_json({"type": "error", "message": "workspace_id is required"})
            await ws.close()
            return
        if chat_session_id is None:
            await ws.send_json({"type": "error", "message": "chat_session_id is required"})
            await ws.close()
            return
        try:
            chat_session_id = int(chat_session_id)
        except Exception:
            await ws.send_json({"type": "error", "message": "chat_session_id must be an integer"})
            await ws.close()
            return
        await _ensure_ws_user_workspace(ws, workspace_id)
        await _chat_svc.get_workspace_chat_session(pool, workspace_id, chat_session_id)
        prepared = await _chat_svc.prepare_chat_turn_request(
            pool,
            workspace_id=workspace_id,
            chat_session_id=chat_session_id,
            message=question,
            messages=messages,
            meeting_ids=meeting_ids,
            include_transcripts=include_transcripts,
            include_document_ids=include_document_ids,
            include_research_ids=include_research_ids,
        )
        system_prompt = prepared["system_prompt"]
        warned = prepared["warned"]
        latest_user_message = prepared["latest_user_message"]
        built_from = prepared["built_from"]
        if latest_user_message:
            await _chat_svc.append_chat_session_message(pool, workspace_id, chat_session_id, "user", latest_user_message)
        if messages:
            history_messages = prepared["messages"]
        else:
            history_messages, earlier = await _chat_svc.chat_history_for_ai(pool, workspace_id, chat_session_id)
            built_from = union(built_from, earlier)

        if warned:
            await ws.send_json({"type": "warning", "message": "Context exceeded limit. Some transcripts were excluded."})

        await ws.send_json({
            "type": "audio_config",
            "sample_rate": ws.app.state.piper_voice.config.sample_rate,
            "channels": 1,
            "bit_depth": 16,
            "encoding": "pcm_s16le",
        })

        sentence_buffer = SentenceBuffer()
        text_parts = []

        tts_preferences = await _get_workspace_llm_preferences(pool, workspace_id)
        tts_provider, tts_model = _resolve_task_llm(tts_preferences, "chat")
        async for event in _stream_llm_runner(
            history_messages,
            system=system_prompt,
            provider=tts_provider,
            model=tts_model,
            use_case="chat",
            max_tokens=4096,
        ):
            if event.get("type") != "text_delta":
                if event.get("type") == "error":
                    raise RuntimeError(event.get("content") or "Unknown llm-runner error")
                continue
            token = event.get("content", "")
            text_parts.append(token)
            await ws.send_json({"type": "token", "text": token})

            for sentence in sentence_buffer.add_token(token):
                await ws.send_json({"type": "sentence", "text": sentence})
                await synthesize_and_send(sentence, ws)

        remaining = sentence_buffer.flush()
        if remaining:
            await ws.send_json({"type": "sentence", "text": remaining})
            await synthesize_and_send(remaining, ws)

        stored_message = await _chat_svc.append_chat_session_message(pool, workspace_id, chat_session_id, "assistant", "".join(text_parts), built_from=built_from)
        await ws.send_json({"type": "done", "full_text": "".join(text_parts), "message": stored_message})

    except WebSocketDisconnect:
        logger.info("TTS stream client disconnected")
    except Exception as e:
        logger.error("TTS stream error: %s", e)
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


# ---------------------------------------------------------------------------
# LiveKit
# ---------------------------------------------------------------------------

class LiveKitTokenRequest(BaseModel):
    room: str = "meeting"
    identity: str | None = None


def _livekit_token(claims: dict) -> str:
    require_settings("Video calls are off for now.", LIVEKIT_API_SECRET=LIVEKIT_API_SECRET)
    return jwt.encode(claims, LIVEKIT_API_SECRET, algorithm="HS256")


@router.post("/livekit/token")
async def livekit_token(body: LiveKitTokenRequest):
    """Generate a LiveKit JWT for a subscriber joining a room."""
    identity = body.identity or f"listener-{uuid.uuid4().hex[:8]}"
    now = int(_time.time())
    claims = {
        "video": {
            "roomJoin": True,
            "room": body.room,
            "canPublish": False,
            "canSubscribe": True,
        },
        "sub": identity,
        "iss": LIVEKIT_API_KEY,
        "exp": now + 3600,
        "nbf": now,
        "jti": uuid.uuid4().hex,
    }
    token = _livekit_token(claims)
    return {"token": token, "url": LIVEKIT_WS_URL, "identity": identity}


@router.get("/livekit/rooms")
async def livekit_rooms():
    """List active LiveKit rooms using the internal admin API."""
    now = int(_time.time())
    claims = {
        "video": {"roomList": True},
        "sub": "server",
        "iss": LIVEKIT_API_KEY,
        "exp": now + 60,
        "nbf": now,
        "jti": uuid.uuid4().hex,
    }
    admin_token = _livekit_token(claims)
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{LIVEKIT_INTERNAL_URL}/twirp/livekit.RoomService/ListRooms",
                headers={
                    "Authorization": f"Bearer {admin_token}",
                    "Content-Type": "application/json",
                },
                json={},
                timeout=5.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                return {"rooms": [r.get("name") for r in data.get("rooms", [])]}
    except Exception as e:
        logger.warning("Failed to list LiveKit rooms: %s", e)
    return {"rooms": []}


# ---------------------------------------------------------------------------
# WebSocket transcription proxy to WhisperLive
# ---------------------------------------------------------------------------

@router.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket):
    await ws.accept()
    whisper_ws = None

    try:
        init_data = await ws.receive_json()
        if init_data.get("action") != "start":
            await ws.send_json({"error": "Expected {action: 'start'}"})
            await ws.close()
            return

        language = init_data.get("language", "en")
        uid = str(uuid.uuid4())

        last_connect_error: Exception | None = None
        for attempt in range(3):
            try:
                whisper_ws = await websockets.connect(
                    WHISPER_LIVE_URL,
                    open_timeout=10,
                    close_timeout=5,
                    ping_interval=20,
                    ping_timeout=20,
                    max_size=None,
                )
                break
            except Exception as exc:
                last_connect_error = exc
                if attempt >= 2:
                    raise RuntimeError(f"Failed to connect to WhisperLive: {exc}") from exc
                await asyncio.sleep(0.25 * (attempt + 1))
        if whisper_ws is None:
            raise RuntimeError(f"Failed to connect to WhisperLive: {last_connect_error}")

        config = {
            "uid": uid,
            "language": language,
            "model": "base",
            "task": "transcribe",
            "use_vad": True,
            "same_output_threshold": 3,
        }
        await whisper_ws.send(json.dumps(config))

        async def relay_from_whisper():
            try:
                async for message in whisper_ws:
                    if isinstance(message, str):
                        data = json.loads(message)
                        await ws.send_json(data)
            except websockets.ConnectionClosed:
                pass
            except WebSocketDisconnect:
                pass

        relay_task = asyncio.create_task(relay_from_whisper())

        try:
            while True:
                message = await ws.receive()

                if message.get("type") == "websocket.disconnect":
                    break

                if "text" in message:
                    data = json.loads(message["text"])
                    if data.get("action") == "stop":
                        await whisper_ws.send(b"END_OF_AUDIO")
                        await asyncio.sleep(0.5)
                        await ws.send_json({"done": True})
                        break

                if "bytes" in message and message["bytes"]:
                    await whisper_ws.send(message["bytes"])

        except WebSocketDisconnect:
            pass
        finally:
            relay_task.cancel()
            try:
                await relay_task
            except asyncio.CancelledError:
                pass

    except websockets.ConnectionClosedOK:
        pass
    except Exception as e:
        logger.error("WebSocket transcribe error: %s", e)
        try:
            await ws.send_json({"error": str(e)})
        except Exception:
            pass
    finally:
        if whisper_ws:
            await whisper_ws.close()
