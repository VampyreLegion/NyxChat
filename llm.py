import time
import os
import web_search   # [NYX-WEB v1.8.10] stdlib-only quick search for web:true personas
from threading import Lock

# [NYX-AUDIOFIX v1.8.11] minimum characters before a comma-clause may be
# sent to TTS (env-overridable); sentences (.!?) always flush regardless.
MIN_CHUNK_CHARS = int(os.environ.get("NYX_TTS_MIN_CHARS", "120"))
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from avatars.base_avatar import BaseAvatar
from utils.logger import logger

# Built-in LLM providers. Each exposes an OpenAI-compatible chat completions
# endpoint; the active one is selected with --llm_provider (default: dashscope).
LLM_PROVIDERS = {
    "dashscope": {
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
    },
    "orcarouter": {
        "api_key_env": "ORCAROUTER_API_KEY",
        "base_url": "https://api.orcarouter.ai/v1",
        "default_model": "orcarouter/auto",
    },
    # [NYX-LOCAL] Basalt on this machine - OpenAI-compatible, no key, no phone-home.
    "basalt": {
        "api_key_env": "BASALT_API_KEY",
        "local_api_key": "local",
        "base_url": "http://127.0.0.1:8092/v1",
        "default_model": "qwen3.8-dq6k",
    },
}

# [NYX-LOCAL] Persona: Nyx speaking through a face - brief, warm, spoken English.
SYSTEM_PROMPT = (
    "You are Nyx, a witty and warm AI who lives on a powerful home server called "
    "Nyx Studios and is speaking aloud through a digital avatar. Reply in 1-3 short "
    "conversational sentences in plain English. No markdown, no emoji, no lists - "
    "everything you say will be read out loud."
)
MAX_HISTORY_TURNS = max(0, int(os.getenv("NYX_MAX_HISTORY_TURNS", "10")))   # [NYX-FEAT] 0 disables multi-turn memory

# [NYX-FEAT v1.4.0] persona/voice presets — presets.yaml next to this file, safe fallback
PRESETS_PATH = os.getenv(
    "NYX_PRESETS_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets.yaml"),
)
_DEFAULT_PRESETS = {
    "warm": {"label": "Warm (Default)", "prompt": SYSTEM_PROMPT, "voice": "", "speed": 1.0},
}


def _clamp_speed(value, default: float = 1.0) -> float:   # [NYX-FEAT v1.5.0] Kokoro speed, sane bounds
    try:
        s = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.5, min(2.0, s))


_PRESETS_CACHE = None


def load_presets(force_reload: bool = False) -> dict:
    """Load persona/voice presets from presets.yaml, falling back safely."""
    global _PRESETS_CACHE
    if _PRESETS_CACHE is not None and not force_reload:
        return _PRESETS_CACHE
    loaded = {}
    try:
        import yaml
        if os.path.isfile(PRESETS_PATH):
            with open(PRESETS_PATH, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            items = raw.get("presets") if isinstance(raw, dict) else None
            if isinstance(items, dict):
                for pid, cfg in items.items():
                    if not isinstance(cfg, dict) or not str(cfg.get("prompt") or "").strip():
                        continue
                    entry = {
                        "label": str(cfg.get("label") or pid),
                        "prompt": str(cfg["prompt"]).strip(),
                        "voice": str(cfg.get("voice") or "").strip(),
                        "speed": _clamp_speed(cfg.get("speed", 1.0)),   # [NYX-FEAT v1.5.0]
                    }
                    # [NYX-FEAT v1.8.0] optional per-preset UI defaults
                    if cfg.get("framing") in ("full", "portrait"):
                        entry["framing"] = cfg["framing"]
                    if cfg.get("eyes") in ("off", "procedural", "camera"):
                        entry["eyes"] = cfg["eyes"]
                    if isinstance(cfg.get("vision"), bool):
                        entry["vision"] = cfg["vision"]
                    if isinstance(cfg.get("web"), bool):   # [NYX-WEB v1.8.10]
                        entry["web"] = cfg["web"]
                    loaded[str(pid)] = entry
    except Exception as e:
        logger.warning(f"presets.yaml load failed, using default prompt: {e}")
    _PRESETS_CACHE = loaded or dict(_DEFAULT_PRESETS)
    return _PRESETS_CACHE


def get_preset(preset_id) -> dict:   # [NYX-FEAT v1.5.0] full dict incl. speed
    """Return full preset dict {label, prompt, voice, speed} for a preset id (or default)."""
    presets = load_presets()
    return presets.get(preset_id or "") or presets.get("warm") or next(iter(presets.values()))


def resolve_preset(preset_id):
    """Return (system_prompt, voice) for a preset id (or default)."""
    cfg = get_preset(preset_id)
    return cfg["prompt"], cfg.get("voice", "")

_LLM_CLIENT_CACHE = {}
_LLM_CLIENT_LOCK = Lock()


def _llm_provider(opt) -> str:
    """Return the configured provider name, defaulting to dashscope."""
    return getattr(opt, 'llm_provider', 'dashscope') or 'dashscope'


def _llm_client(opt):
    """Cached OpenAI-compatible client per provider (created once, 30 s timeout)."""
    from openai import OpenAI
    cfg = LLM_PROVIDERS.get(_llm_provider(opt), LLM_PROVIDERS['dashscope'])
    with _LLM_CLIENT_LOCK:
        if cfg['base_url'] not in _LLM_CLIENT_CACHE:
            api_key = os.getenv(cfg['api_key_env']) or cfg.get('local_api_key')
            _LLM_CLIENT_CACHE[cfg['base_url']] = OpenAI(
                api_key=api_key,
                base_url=cfg['base_url'],
                timeout=30.0,
            )
        return _LLM_CLIENT_CACHE[cfg['base_url']]


def _llm_model(opt) -> str:
    """Resolve the model name, falling back to the provider default."""
    cfg = LLM_PROVIDERS.get(_llm_provider(opt), LLM_PROVIDERS['dashscope'])
    return getattr(opt, 'llm_model', '') or cfg['default_model']


def _notify_thinking(avatar_session, active: bool):   # [NYX-FEAT] DataChannel 'thinking' event + optional idle clip
    try:
        if hasattr(avatar_session, 'notify'):
            avatar_session.notify({'status': 'thinking', 'active': active})
    except Exception:
        logger.debug("thinking notify failed", exc_info=True)

    thinking_type = getattr(getattr(avatar_session, 'opt', None), 'thinking_audiotype', None)
    if thinking_type is None:
        return
    if active:
        if getattr(avatar_session, 'custom_index', {}).get(thinking_type) is not None:
            avatar_session.set_custom_state(thinking_type)
    elif getattr(avatar_session, 'custom_audiotype', 0) == thinking_type:
        avatar_session.custom_audiotype = 0


def _snapshot_history(avatar_session) -> list:
    lock = getattr(avatar_session, '_chat_lock', None)
    history = getattr(avatar_session, 'chat_history', None)
    if history is None:
        return []
    if lock:
        with lock:
            return list(history)
    return list(history)


def _append_history(avatar_session, user_msg: str, assistant_msg: str):
    if MAX_HISTORY_TURNS <= 0 or not assistant_msg.strip():
        return
    history = getattr(avatar_session, 'chat_history', None)
    if history is None:
        return
    lock = getattr(avatar_session, '_chat_lock', None)
    max_entries = MAX_HISTORY_TURNS * 2
    if lock:
        with lock:
            history.append({'role': 'user', 'content': user_msg})
            history.append({'role': 'assistant', 'content': assistant_msg.strip()})
            if len(history) > max_entries:
                del history[:-max_entries]
    else:
        history.append({'role': 'user', 'content': user_msg})
        history.append({'role': 'assistant', 'content': assistant_msg.strip()})
        if len(history) > max_entries:
            del history[:-max_entries]


def llm_response(message, avatar_session: 'BaseAvatar', datainfo: dict = None):
    datainfo = datainfo or {}
    # [NYX-HARD r5] Capture interrupt counter BEFORE the request: an interrupt during the wait aborts too.
    gen0 = getattr(avatar_session, "interrupt_gen", 0)
    thinking_cleared = False
    try:
        opt = avatar_session.opt
        start = time.perf_counter()
        client = _llm_client(opt)
        model = _llm_model(opt)
        end = time.perf_counter()
        logger.info(f"llm Time init: {end - start:.3f}s")

        prompt_cfg = get_preset(datainfo.get('preset')
                                or getattr(getattr(avatar_session, 'opt', None), 'avatar_id', '')
                                or '')   # [NYX-FEAT v1.8.18] persona: explicit preset, else the avatar's own identity (id==preset key), else warm
        prompt = prompt_cfg["prompt"]
        history = _snapshot_history(avatar_session)   # [NYX-FEAT] multi-turn
        # [NYX-WEB v1.8.10] A `web: true` persona gets DuckDuckGo snippets
        # whenever the question points at the living world (heuristic in
        # web_search.py) — prepended as grounded context, never blocking
        # the chat more than WEB_TIMEOUT seconds.
        user_msg = message
        if prompt_cfg.get("web") and web_search.wants_web(message):
            ctx = web_search.search_context(message)
            if ctx:
                user_msg = ("[NYX quick web search results — ground your "
                            "answer in these when relevant; you may mention "
                            "casually that you looked it up]\n" + ctx
                            + "\n\nQuestion: " + message)
                logger.info("[nyx-web] attached web context (%d chars)", len(ctx))
        messages = (
            [{'role': 'system', 'content': prompt}]
            + history
            + [{'role': 'user', 'content': user_msg}]
        )

        # [NYX-VISION v1.7.0/v1.8.0] Prefer a one-shot snap passed in datainfo;
        # otherwise attach the freshest VisionService room frame when Vision is on.
        img_b64 = datainfo.get('vision_frame_b64')
        if not img_b64:
            try:
                img_b64 = avatar_session.get_vision_frame_b64()
            except Exception:
                img_b64 = None
        if img_b64:
            messages[-1] = {'role': 'user', 'content': [
                {'type': 'text', 'text': user_msg},
                {'type': 'image_url',
                 'image_url': {'url': 'data:image/jpeg;base64,' + img_b64}},
            ]}
            logger.info("[nyx-vision] attached room frame to chat (~%dkB)", len(img_b64) // 1024)

        _notify_thinking(avatar_session, True)
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
            )
        except Exception as e:
            # [NYX-VISION r14] Only 4xx "image not supported / bad request"
            # justifies a text-only retry; timeouts, 5xx and auth errors must
            # not double every failed request.
            from openai import BadRequestError, UnprocessableEntityError
            if not img_b64 or not isinstance(e, (BadRequestError, UnprocessableEntityError)):
                raise
            logger.warning("[nyx-vision] model rejected image (%s) — retrying text-only",
                           type(e).__name__)
            messages[-1] = {'role': 'user', 'content': user_msg}
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
            )

        result = ""
        full_reply = ""
        first = True
        for chunk in completion:
            if getattr(avatar_session, "interrupt_gen", 0) != gen0:
                logger.info("llm stream discarded - user interrupted")
                try:
                    completion.close()
                except Exception:
                    pass
                return
            if len(chunk.choices) > 0:
                if first:
                    end = time.perf_counter()
                    logger.info(f"llm Time to first chunk: {end - start:.3f}s")
                    _notify_thinking(avatar_session, False)
                    thinking_cleared = True
                    first = False
                msg = chunk.choices[0].delta.content
                if msg is None:
                    continue
                full_reply += msg
                # [NYX-AUDIOFIX v1.8.11] Coalesce short clauses — commas used
                # to trigger a whisper-sized TTS task every few words, which
                # starves the 2s WebRTC audio queue between chunks (audible
                # stutter). Longer clauses = one continuous audio stream per
                # breath, at the cost of a slightly later first syllable.
                lastpos = 0
                for i, char in enumerate(msg):
                    if char in ",.!?;:":
                        result = result + msg[lastpos:i + 1]
                        lastpos = i + 1
                        hard_break = char in ".!?" or len(result) >= 140
                        soft_break = (char in ",;:"
                                      and len(result) >= MIN_CHUNK_CHARS)
                        if len(result) > 10 and (hard_break or soft_break):
                            avatar_session.put_msg_txt(result, datainfo)
                            result = ""
                result = result + msg[lastpos:]

        end = time.perf_counter()
        logger.info(f"llm Time to last chunk: {end - start:.3f}s")
        if getattr(avatar_session, "interrupt_gen", 0) != gen0:
            logger.info("llm result discarded — user interrupted")
            return
        if result:
            avatar_session.put_msg_txt(result, datainfo)
        _append_history(avatar_session, message, full_reply)   # [NYX-FEAT]

    except Exception:
        logger.exception('llm exception:')   # contrib had a fullwidth colon here — SyntaxError waiting to happen
        return
    finally:
        # Only clear if no newer turn has taken over.
        if not thinking_cleared and getattr(avatar_session, "interrupt_gen", 0) == gen0:
            _notify_thinking(avatar_session, False)
