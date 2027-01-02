###############################################################################
#  Server routes - API routes with unified error handling
###############################################################################

import json
import asyncio
import os   # [NYX-FEAT v1.4.0] records gallery
import re   # [NYX-FEAT v1.4.0]
import threading
from aiohttp import web

from utils.logger import logger


# ─── Route helpers ──────────────────────────────────────────────────────────

def json_ok(data=None):
    """Return a success JSON response"""
    body = {"code": 0, "msg": "ok"}
    if data is not None:
        body["data"] = data
    return web.Response(
        content_type="application/json",
        text=json.dumps(body),
    )


def json_error(msg: str, code: int = -1):
    """Return an error JSON response"""
    return web.Response(
        content_type="application/json",
        text=json.dumps({"code": code, "msg": str(msg)}),
    )


from server.session_manager import session_manager
from server.avatar_routes import setup_avatar_routes

def get_session(request, sessionid: str):
    """Get the session instance from the app"""
    return session_manager.get_session(sessionid)


# decode/resample of uploaded audio is CPU-heavy - run in the default thread pool to keep the event loop free
#  (WebRTC signalling shares one loop loop); serial per session, parallel across sessions
_humanaudio_lock_guard = threading.Lock()


def _get_humanaudio_lock(avatar_session):
    """Uploads within one session must serialise (chunked enqueues must not interleave); different sessions may run in parallel"""
    lock = getattr(avatar_session, '_humanaudio_lock', None)
    if lock is None:
        with _humanaudio_lock_guard:
            lock = getattr(avatar_session, '_humanaudio_lock', None)
            if lock is None:
                lock = threading.Lock()
                avatar_session._humanaudio_lock = lock
    return lock


def _put_audio_file_serialized(avatar_session, filebytes, datainfo):
    with _get_humanaudio_lock(avatar_session):
        avatar_session.put_audio_file(filebytes, datainfo)


# ─── Route handlers ──────────────────────────────────────────────────────────

async def human(request):
    """Text input (echo/chat mode); supports voice/emotion params"""
    try:
        params: dict = await request.json()

        sessionid: str = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")

        if params.get('interrupt'):
            avatar_session.flush_talk()

        datainfo = {}
        if params.get('tts'): # tts params pass through (voice, emotion etc.)
            datainfo['tts'] = params.get('tts')

        preset_id = params.get('preset')   # [NYX-FEAT v1.4.0] persona/voice preset
        if not (isinstance(preset_id, str) and preset_id.strip()):
            # [NYX-FEAT v1.8.18] no explicit persona: the avatar's OWN identity speaks
            # (avatar id == preset key; unknown ids resolve to the default host persona).
            preset_id = getattr(getattr(avatar_session, 'opt', None), 'avatar_id', '') or ''
        if isinstance(preset_id, str) and preset_id.strip():
            from llm import get_preset
            datainfo['preset'] = preset_id.strip()
            pcfg = get_preset(datainfo['preset'])
            if 'tts' not in datainfo:
                tts_info = {}
                if pcfg.get('voice'):
                    tts_info['ref_file'] = pcfg['voice']
                if pcfg.get('speed') is not None:   # [NYX-FEAT v1.5.0] per-preset speed
                    tts_info['speed'] = pcfg['speed']
                if tts_info:
                    datainfo['tts'] = tts_info

        if params['type'] == 'echo':
            avatar_session.put_msg_txt(params['text'], datainfo)
        elif params['type'] == 'chat':
            if params.get('snap') and hasattr(avatar_session, 'capture_vision_snap_b64'):
                snap_b64 = await asyncio.to_thread(avatar_session.capture_vision_snap_b64)
                if snap_b64:
                    datainfo['vision_frame_b64'] = snap_b64
            llm_response = request.app.get("llm_response")
            if llm_response:
                asyncio.get_event_loop().run_in_executor(
                    None, llm_response, params['text'], avatar_session, datainfo
                )

        return json_ok()
    except Exception as e:
        logger.exception('human route exception:')
        return json_error(str(e))


async def interrupt_talk(request):
    """Interrupt current speech"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.flush_talk()
        return json_ok()
    except Exception as e:
        logger.exception('interrupt_talk exception:')
        return json_error(str(e))


async def set_vision(request):
    """[NYX-VISION v1.7.0] POST /set_vision {sessionid, on:true|false}.
    Toggles the room webcam feed; when on, chat messages carry the latest
    frame to the vision LLM so she can see what you hold up."""
    try:
        params: dict = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        on = bool(params.get('on', True))
        # VisionService init probes the booth (2 s) and may open the camera —
        # keep the event loop free ([NYX-VISION r14]).
        ok = await asyncio.to_thread(avatar_session.set_vision, on)
        if on and not ok:
            return json_error("vision unavailable (no camera)")
        status = avatar_session.get_vision_status() if hasattr(avatar_session, 'get_vision_status') else {}
        return json_ok(data={"vision": "on" if ok and on else "off", **status})
    except Exception as e:
        logger.exception('set_vision exception:')
        return json_error(str(e))


async def vision_status(request):
    """[NYX-VISION v1.8.0] GET /api/vision/status?sessionid=... -> {on, source, frame_age_s, stale}."""
    try:
        sessionid = request.query.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        data = avatar_session.get_vision_status() if hasattr(avatar_session, 'get_vision_status') else {
            "on": False, "source": None, "frame_age_s": None, "stale": True
        }
        return json_ok(data=data)
    except Exception as e:
        logger.exception('vision_status exception:')
        return json_error(str(e))


async def vision_frame(request):
    """[NYX-VISION v1.8.0] GET /api/vision/frame?sessionid=... -> latest JPEG thumbnail or 204."""
    try:
        sessionid = request.query.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return web.Response(status=404, text="session not found")
        raw = avatar_session.get_vision_frame_bytes() if hasattr(avatar_session, 'get_vision_frame_bytes') else None
        if not raw:
            return web.Response(status=204)
        return web.Response(body=raw, content_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except Exception as e:
        logger.exception('vision_frame exception:')
        return web.Response(status=500, text=str(e))


async def get_framing(request):
    """[NYX-FRAMING v1.6.1] GET /api/framing?avatar_id=nyx_mt -> bust framing or null."""
    try:
        from utils.safety import resolve_child_path
        avatar_id = request.query.get('avatar_id', '') or ''
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', avatar_id):
            return json_ok(data=None)
        path = resolve_child_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                               'data', 'avatars'),
                                  os.path.join(avatar_id, 'framing.json'))
        if path is None or not os.path.isfile(path):
            return json_ok(data=None)
        with open(path, 'r') as f:
            return json_ok(data=json.load(f))
    except Exception as e:
        logger.exception('get_framing exception:')
        return json_error(str(e))


async def set_eyes(request):
    """[NYX-EYES v1.6.0] POST /set_eyes {sessionid, mode: off|procedural|camera}."""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        mode = (params.get('mode') or '').strip().lower()
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        # [NYX-EYES r15] EyeBrain init probes the booth (2 s), may open/read the
        # camera and loads the MediaPipe model — keep the event loop free.
        current = await asyncio.to_thread(avatar_session.set_eye_mode, mode)
        # [NYX-EYES v1.8.8] r20: return the brain's REAL status so the UI can
        # stop claiming "she is watching" when no camera feed actually exists.
        data = {"mode": current}
        brain = getattr(avatar_session, "eye_brain", None)
        if brain is not None:
            try:
                data.update(brain.status())
            except Exception:
                pass
        return json_ok(data=data)
    except ValueError as e:
        return json_error(str(e))
    except Exception as e:
        logger.exception('set_eyes exception:')
        return json_error(str(e))


async def clear_chat(request):
    """[NYX-FEAT] Clear multi-turn LLM conversation history for a session."""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        if hasattr(avatar_session, 'clear_chat_history'):
            avatar_session.clear_chat_history()
        return json_ok()
    except Exception as e:
        logger.exception('clear_chat exception:')
        return json_error(str(e))


async def humanaudio(request):
    """Upload an audio file (streamed with size cap)"""
    max_bytes = max(1, int(os.getenv("NYX_MAX_AUDIO_MB", "25"))) * 1024 * 1024
    try:
        reader = await request.multipart()
        sessionid = ''
        chunks = []
        total = 0
        got_file = False
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == 'sessionid':
                sessionid = (await part.text()).strip()
            elif part.name == 'file':
                got_file = True
                while True:
                    chunk = await part.read_chunk(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        return web.Response(status=413, text=f"audio file exceeds {max_bytes // (1024 * 1024)} MB limit")
                    chunks.append(chunk)
        if not got_file:
            return json_error("missing audio file")

        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        filebytes = b"".join(chunks)
        del chunks
        # decode/resample time scales with audio length - run in the default thread pool to keep the event loop free;
        # serial per session, parallel across sessions
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _put_audio_file_serialized, avatar_session, filebytes, {})
        return json_ok()
    except Exception as e:
        logger.exception('humanaudio exception:')
        return json_error(str(e))


async def set_audiotype(request):
    """Set a custom state (action choreography)"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.set_custom_state(params['audiotype'])
        return json_ok()
    except Exception as e:
        logger.exception('set_audiotype exception:')
        return json_error(str(e))


async def record(request):
    """Recording control"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        if params['type'] == 'start_record':
            avatar_session.start_recording()
        elif params['type'] == 'end_record':
            avatar_session.stop_recording()
        return json_ok()
    except Exception as e:
        logger.exception('record exception:')
        return json_error(str(e))


async def is_speaking(request):
    """Query whether the avatar is currently speaking"""
    params = await request.json()
    sessionid = params.get('sessionid', '')
    avatar_session = get_session(request, sessionid)
    if avatar_session is None:
        return json_error("session not found")
    return json_ok(data=avatar_session.is_speaking())

async def sse_handler(request):
    """SSE event stream pushing server status updates to clients"""
    sessionid = request.query.get('sessionid', '')
    avatar_session = session_manager.get_session(sessionid)
    if avatar_session is None:
        return json_error("session not found")

    response = web.StreamResponse(
        status=200,
        reason='OK',
        headers={
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
        }
    )
    await response.prepare(request)

    import queue
    msgqueue = queue.Queue()
    avatar_session.add_msgqueue(msgqueue)

    try:
        while True:
            try:
                msg = msgqueue.get_nowait()
                await response.write(f"data: {msg}\n\n".encode('utf-8'))
            except queue.Empty:
                await asyncio.sleep(0.01)
    except (asyncio.CancelledError, ConnectionResetError):
        logger.info('SSE connection closed for session: %s', sessionid)
    finally:
        avatar_session.remove_msgqueue(msgqueue)

    return response


async def admin_config(request):
    """Admin: get global config parameters"""
    try:
        opt = request.app.get("opt")
        if opt:
            return json_ok(data={"config": vars(opt)})
        return json_error("Config not found")
    except Exception as e:
        logger.exception('admin_config exception:')
        return json_error(str(e))


async def admin_sessions(request):
    """Admin: get active sessions and their configs"""
    try:
        sessions_info = []
        for sid, avatar_session in session_manager.sessions.items():
            if avatar_session:
                s_opt = getattr(avatar_session, 'opt', None)
                s_data = {
                    "sessionid": sid,
                    "speaking": avatar_session.is_speaking() if hasattr(avatar_session, 'is_speaking') else False,
                    "recording": getattr(avatar_session, 'recording', False),
                }
                if hasattr(avatar_session, 'get_sense_status'):
                    s_data.update(avatar_session.get_sense_status())
                if s_opt:
                    s_data.update({
                        "model": getattr(s_opt, "model", ""),
                        "avatar_id": getattr(s_opt, "avatar_id", ""),
                        "REF_FILE": getattr(s_opt, "REF_FILE", ""),
                        "transport": getattr(s_opt, "transport", ""),
                        "batch_size": getattr(s_opt, "batch_size", 0),
                        "customopt": getattr(s_opt, "customopt", []),
                    })
                sessions_info.append(s_data)
        return json_ok(data={"sessions": sessions_info})
    except Exception as e:
        logger.exception('admin_sessions exception:')
        return json_error(str(e))


# ─── Route registration ──────────────────────────────────────────────────────────────

async def index(request):
    """Serve the main chat UI."""
    raise web.HTTPFound('/index.html')


BUILD = {"version": "unknown", "tag": "unknown"}   # [NYXCHAT] set at startup from VERSION+git


def set_build_info(version: str, tag: str):
    BUILD.update({"version": version, "tag": tag})


def _serialize_presets(items: dict) -> list:
    out = []
    for pid, cfg in items.items():
        row = {"id": pid, "label": cfg["label"], "voice": cfg.get("voice", ""), "speed": cfg.get("speed", 1.0)}
        for k in ("framing", "eyes", "vision"):
            if k in cfg:
                row[k] = cfg[k]
        out.append(row)
    return out


async def get_presets(request):
    """[NYX-FEAT v1.4.0] GET /api/presets - persona/voice presets from presets.yaml."""
    from llm import load_presets
    return json_ok(data={"presets": _serialize_presets(load_presets())})


async def reload_presets(request):
    """[NYX-FEAT v1.5.0] POST /api/presets/reload - hot-reload presets.yaml without restart."""
    from llm import load_presets
    return json_ok(data={"presets": _serialize_presets(load_presets(force_reload=True))})


def _record_dir(request) -> str:
    return os.path.join("data", "record")   # same truth as app.py download_record


async def list_records(request):
    """[NYX-FEAT v1.4.0] GET /api/records - saved MP4 recordings, newest first."""
    rec_dir = _record_dir(request)
    items = []
    if os.path.isdir(rec_dir):
        for name in os.listdir(rec_dir):
            if not name.endswith(".mp4"):
                continue
            sid = name[:-4]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", sid):
                continue
            full = os.path.join(rec_dir, name)
            if not os.path.isfile(full):
                continue
            st = os.stat(full)
            items.append({"sessionid": sid, "name": name, "size_bytes": st.st_size, "mtime": st.st_mtime})
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return json_ok(data={"records": items})


async def delete_record(request):
    """[NYX-FEAT v1.4.0] DELETE /api/records/{sessionid} - delete a saved recording safely."""
    from utils.safety import resolve_child_path
    sessionid = request.match_info.get("sessionid", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", sessionid):
        return web.Response(status=400, text="invalid sessionid")
    rec_dir = _record_dir(request)
    try:
        target = resolve_child_path(rec_dir, f"{sessionid}.mp4")
    except ValueError:
        return web.Response(status=400, text="invalid path")
    if not os.path.isfile(target):
        return json_error("record not found")
    try:
        os.remove(target)
    except OSError as e:
        return json_error(str(e))
    return json_ok()


async def get_version(request):
    """GET /version - release number the running server identifies as."""
    return json_ok(data=dict(BUILD))


def setup_routes(app):
    """Register all routes on the aiohttp app"""
    app.router.add_get("/", index)
    app.router.add_get("/version", get_version)   # [NYXCHAT] release badge source
    app.router.add_get("/api/presets", get_presets)   # [NYX-FEAT v1.4.0]
    app.router.add_post("/api/presets/reload", reload_presets)   # [NYX-FEAT v1.5.0]
    app.router.add_get("/api/records", list_records)
    app.router.add_get("/api/framing", get_framing)   # [NYX-FRAMING v1.6.1]
    app.router.add_delete("/api/records/{sessionid}", delete_record)
    app.router.add_post("/human", human)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_post("/set_audiotype", set_audiotype)
    app.router.add_post("/record", record)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_post("/chat/clear", clear_chat)   # [NYX-FEAT]
    app.router.add_post("/set_eyes", set_eyes)   # [NYX-EYES v1.6.0]
    app.router.add_post("/set_vision", set_vision)   # [NYX-VISION v1.7.0]
    app.router.add_get("/api/vision/status", vision_status)   # [NYX-VISION v1.8.0]
    app.router.add_get("/api/vision/frame", vision_frame)   # [NYX-VISION v1.8.0]
    app.router.add_post("/is_speaking", is_speaking)
    app.router.add_get("/api/admin/config", admin_config)
    app.router.add_get("/api/admin/sessions", admin_sessions)
    app.router.add_get('/sse', sse_handler)

    # ── Local ASR endpoint (SenseVoice/FunASR) ── Issue #604 ──
    try:
        from server.asr_server import asr_websocket_handler, is_funasr_available
        if is_funasr_available():
            app.router.add_get("/api/asr", asr_websocket_handler)
            logger.info("[ASR] Local SenseVoice ASR endpoint enabled at /api/asr")
        else:
            logger.info("[ASR] funasr not installed - local ASR endpoint disabled "
                        "(pip install funasr modelscope)")
    except Exception as e:
        logger.warning(f"[ASR] Failed to register ASR endpoint: {e}")

    # register avatar generation / management routes
    setup_avatar_routes(app)

    app.router.add_static('/', path='web')
