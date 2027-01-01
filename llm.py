import time
import os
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


def _llm_provider(opt) -> str:
    """Return the configured provider name, defaulting to dashscope."""
    return getattr(opt, 'llm_provider', 'dashscope') or 'dashscope'


def _llm_clients() -> dict:
    global _LLM_CLIENT_CACHE
    try:
        return _LLM_CLIENT_CACHE
    except NameError:
        _LLM_CLIENT_CACHE = {}
        return _LLM_CLIENT_CACHE


def _llm_client(opt):
    """Cached OpenAI-compatible client per provider (created once, 30 s timeout)."""
    from openai import OpenAI
    cfg = LLM_PROVIDERS.get(_llm_provider(opt), LLM_PROVIDERS['dashscope'])
    clients = _llm_clients()
    if cfg['base_url'] not in clients:
        api_key = os.getenv(cfg['api_key_env']) or cfg.get('local_api_key')  # [NYX-LOCAL] local providers need no env key
        clients[cfg['base_url']] = OpenAI(
            api_key=api_key,
            base_url=cfg['base_url'],
            timeout=30.0,   # [NYX-HARD r4] a hung server must not pin the executor thread
        )
    return clients[cfg['base_url']]


def _llm_model(opt) -> str:
    """Resolve the model name, falling back to the provider default."""
    cfg = LLM_PROVIDERS.get(_llm_provider(opt), LLM_PROVIDERS['dashscope'])
    return getattr(opt, 'llm_model', '') or cfg['default_model']


def llm_response(message,avatar_session:'BaseAvatar',datainfo:dict={}):
    try:
        opt = avatar_session.opt
        start = time.perf_counter()
        client = _llm_client(opt)
        model = _llm_model(opt)
        end = time.perf_counter()
        logger.info(f"llm Time init: {end-start}s,{message}")
        completion = client.chat.completions.create(
            model=model,
            # [NYX-LOCAL] Persona: Nyx speaking through a face - brief, warm, spoken English.
            messages=[{'role': 'system', 'content': 'You are Nyx, a witty and warm AI who lives on a powerful home server called Nyx Studios and is speaking aloud through a digital avatar. Reply in 1-3 short conversational sentences in plain English. No markdown, no emoji, no lists - everything you say will be read out loud.'},
                    {'role': 'user', 'content': message}],
            stream=True,
            # Display token usage in the last line of the streamed response.
            stream_options={"include_usage": True}
        )
        result=""
        first = True
        gen0 = getattr(avatar_session, "interrupt_gen", 0)   # [NYX-HARD r4] bail if user interrupts mid-stream
        for chunk in completion:
            if getattr(avatar_session, "interrupt_gen", 0) != gen0:
                logger.info("llm stream discarded - user interrupted")
                try:
                    completion.close()
                except Exception:
                    pass
                return
            if len(chunk.choices)>0:
                #print(chunk.choices[0].delta.content)
                if first:
                    end = time.perf_counter()
                    logger.info(f"llm Time to first chunk: {end-start}s")
                    first = False
                msg = chunk.choices[0].delta.content
                if msg is None:
                    continue
                lastpos=0
                #msglist = re.split('[,.!;:,. ! ?]',msg)
                for i, char in enumerate(msg):
                    if char in ",.!?;:":
                        result = result+msg[lastpos:i+1]
                        lastpos = i+1
                        if len(result)>10:
                            logger.info(result)
                            avatar_session.put_msg_txt(result,datainfo)
                            result=""
                result = result+msg[lastpos:]
        end = time.perf_counter()
        logger.info(f"llm Time to last chunk: {end-start}s")
        if result:
            avatar_session.put_msg_txt(result,datainfo)

    except Exception as e:
        logger.exception('llm exception:')
        return
