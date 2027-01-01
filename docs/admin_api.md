# Admin endpoint API docs

Base path: `http://<host>:<listenport>`

This file covers global config and active-session queries; avatar CRUD lives in [avatar_api.md](avatar_api.md) under the avatar-management endpoints.

---

## 1. getglobalconfig

```
GET /api/admin/config
```

Returns the global config captured at server start (from CLI args / YAML config).

**Request params**: none

**response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "config": {
      "config": "config.yaml",
      "fps": 25,
      "l": 10,
      "m": 8,
      "r": 10,
      "model": "wav2lip",
      "avatar_id": "wav2lip256_avatar1",
      "batch_size": 16,
      "modelres": 192,
      "modelfile": "",
      "customvideo_config": "",
      "tts": "edgetts",
      "REF_FILE": "zh-CN-YunxiaNeural",
      "REF_TEXT": null,
      "TTS_SERVER": "http://127.0.0.1:9880",
      "llm_provider": "dashscope",
      "llm_model": "",
      "transport": "webrtc",
      "stun": "stun:stun.freeswitch.org:3478",
      "push_url": "http://localhost:1985/rtc/v1/whip/?app=live&stream=livestream",
      "max_session": 5,
      "listenport": 8010,
      "audio_output_device": null,
      "customopt": []
    }
  }
}
```

### configfieldnotes

| field | Type | Default | Notes |
|------|------|--------|------|
| `config` | string | "config.yaml" | YAML config file path (empty string disables loading)  |
| `fps` | int | 25 | video fps (must be 25)  |
| `l` | int | 10 | audio buffer parameter |
| `m` | int | 8 | audio buffer parameter |
| `r` | int | 10 | audio buffer parameter |
| `model` | string | "wav2lip" | Avatar model: musetalk / wav2lip / ultralight (fixed at startup)  |
| `avatar_id` | string | "wav2lip256_avatar1" | default Avatar identifier (directory name under `data/avatars`)  |
| `batch_size` | int | 16 | inference batch size |
| `modelres` | int | 192 | model resolution |
| `modelfile` | string | "" | custom model file path |
| `customvideo_config` | string | "" | custom action JSON filepath |
| `tts` | string | "edgetts" | TTS plugin |
| `REF_FILE` | string | "zh-CN-YunxiaNeural" | TTS reference file or voice model ID |
| `REF_TEXT` | string | null | TTS referencetext |
| `TTS_SERVER` | string | "http://127.0.0.1:9880" | TTS serviceaddress |
| `llm_provider` | string | "dashscope" | LLM provider: dashscope / orcarouter |
| `llm_model` | string | "" | LLM model name; empty = provider default |
| `transport` | string | "webrtc" | output transport: rtcpush / webrtc / rtmp / virtualcam |
| `stun` | string | "stun:stun.freeswitch.org:3478" | STUN server URL; empty string disables STUN |
| `push_url` | string | - | RTCPush target URL |
| `max_session` | int | 5 | max concurrent sessions |
| `listenport` | int | 8010 | HTTP listen port |
| `audio_output_device` | int | null | audio output device index (virtualcam only; null = system default)  |
| `customopt` | array | [] | custom action config (parsed)  |

---

## 2. Get the active session list

```
GET /api/admin/sessions
```

Returns all active sessions with their status and config.

**Request params**: none

**response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "sessions": [
      {
        "sessionid": "uuid-string",
        "speaking": true,
        "recording": false,
        "model": "musetalk",
        "avatar_id": "avatar1",
        "REF_FILE": "zh-CN-YunxiaNeural",
        "transport": "webrtc",
        "batch_size": 16,
        "customopt": []
      }
    ]
  }
}
```

### sessionfieldnotes

| field | Type | Notes |
|------|------|------|
| `sessionid` | string | unique session identifier |
| `speaking` | bool | whether the avatar is speaking right now |
| `recording` | bool | whether it is recording right now |
| `model` | string | the Avatar model used by the session |
| `avatar_id` | string | the Avatar identifier used by the session |
| `REF_FILE` | string | TTS referencefile/modelID |
| `transport` | string | transport mode |
| `batch_size` | int | inference batch size |
| `customopt` | array | custom actionconfig |

---

