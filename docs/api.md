# LiveTalking API endpointdocs

Base path: `http://<host>:<listenport>`

Apart from WebRTC signalling (`/offer`, `/whep`) and file downloads (`/record/{sessionid}`), all endpoints share one response format:

```json
{ "code": 0, "msg": "ok", "data": {} }
```

`code` 0 means success; non-zero means error.

---

## 1. WebRTC Offer (JSON)

Exchanges SDP to establish the WebRTC connection; extra params ride in the JSON body.

```
POST /offer
```

**Content-Type**: `application/json`

| param | required | Type | Default | Notes |
|------|------|------|--------|------|
| `sdp` | Yes | string | - | WebRTC offer SDP |
| `type` | Yes | string | - | must be `offer` |
| `avatar` | No | string | startup-parameter value | Avatar ID to use (directory name under `data/avatars`)  |
| `refaudio` | No | string | - | reference audio |
| `reftext` | No | string | - | reference text |
| `custom_config` | No | string | - | action choreography config as a JSON string |

> the model (`--model`) is fixed at server start and cannot be switched per session.

**response** (200):

```json
{
  "sdp": "v=0\r\n...",
  "type": "answer",
  "sessionid": "session-uuid"
}
```

> To receive subtitles or other server pushes, create a DataChannel before sending the offer — see [11. DataChannel event push (subtitles)](#11-datachannel-eventpushsubtitles).

---

## 2. WebRTC Offer (WHEP)

Follows the [WHEP spec](https://datatracker.ietf.org/doc/draft-ietf-wish-whep/) (WebRTC-HTTP Egress Protocol).
The SDP offer is sent as raw `application/sdp` text; extra params travel via the query string.

```
POST /whep
```

**Content-Type**: `application/sdp`

**Query params**:

| param | required | Type | Default | Notes |
|------|------|------|--------|------|
| `avatar` | No | string | startup-parameter value | Avatar ID to use (directory name under `data/avatars`)  |
| `refaudio` | No | string | - | reference audio |
| `reftext` | No | string | - | reference text |
| `custom_config` | No | string | - | action choreography config as a JSON string |

**Body**: raw SDP offer text, e.g.:

```
v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\n...
```

**response** (201):

- `Content-Type`: `application/sdp`
- `X-Session-ID`: the generated session ID (UUID)

The body is the raw SDP answer text:

```
v=0\r\no=- ...\r\n...
```

**clientexample**:

```javascript
const params = new URLSearchParams({
  avatar: 'wav2lip256_avatar1',
  refaudio: 'zh-CN-YunxiaNeural',
});

const res = await fetch('/whep?' + params.toString(), {
  method: 'POST',
  headers: { 'Content-Type': 'application/sdp' },
  body: pc.localDescription.sdp,
});

const answerSdp = await res.text();
const sessionid = res.headers.get('X-Session-ID');
await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });
```

---

## 3. Text-driven (Human)

Text input drives avatar speech, either direct echo or LLM chat.

```
POST /human
```

**Content-Type**: `application/json`

| param | required | Type | Default | Notes |
|------|------|------|--------|------|
| `sessionid` | Yes | string | - | session ID |
| `text` | Yes | string | - | text to speak |
| `type` | Yes | string | - | `echo`: speak as-is; `chat`: ask the LLM |
| `interrupt` | No | bool | false | interrupt the current utterance |
| `tts` | No | object | - | config passed through to the TTS plugin (e.g. `voice`, `emotion`)  |

**response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 4. Audio-driven (Human Audio)

Uploads an audio file to drive the avatar.

```
POST /humanaudio
```

**Content-Type**: `multipart/form-data`

| param | required | Type | Notes |
|------|------|------|------|
| `sessionid` | Yes | string | session ID |
| `file` | Yes | file | audio file |

**response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 5. Interrupt speech

Immediately clears the current session's audio queue.

```
POST /interrupt_talk
```

| param | required | Type | Notes |
|------|------|------|------|
| `sessionid` | Yes | string | session ID |

**response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 6. Query speaking status

```
POST /is_speaking
```

| param | required | Type | Notes |
|------|------|------|------|
| `sessionid` | Yes | string | session ID |

**response**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": true
}
```

---

## 7. Recording control

Controls rendering and recording on the server.

```
POST /record
```

| param | required | Type | Notes |
|------|------|------|------|
| `sessionid` | Yes | string | session ID |
| `type` | Yes | string | `start_record`: begin recording; `end_record`: stop and mux |

**response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 8. Download a recording

Downloads the finished MP4 recording.

```
GET /record/{sessionid}
```

**pathparams**: `sessionid` - session ID

**Response**: an MP4 file stream; 404 if the file does not exist.

---

## 9. setaction choreography (Audiotype)

```
POST /set_audiotype
```

| param | required | Type | Notes |
|------|------|------|------|
| `sessionid` | Yes | string | session ID |
| `audiotype` | Yes | int | index of a predefined action/status |

**response**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 10. SSE event stream

```
GET /sse?sessionid=<sessionid>
```

**Protocol**: Server-Sent Events (SSE)

Receives asynchronous **server → client** status pushes (speech events, state changes, etc.)

**requestparams (Query)**:

| param | required | Type | Notes |
|------|------|------|------|
| `sessionid` | Yes | string | session ID |

**Response format**: `Content-Type: text/event-stream`

One JSON object per event line, in the form:

```
data: {"status": "start"}

```

**clientexample**:

```javascript
const es = new EventSource(`/sse?sessionid=${sessionid}`);
es.onmessage = (event) => {
    const data = JSON.parse(event.data);
    // data carries speech status/events pushed by the server
};
es.onerror = () => {
    // on connection errors or a server-side disconnect, EventSource reconnects automatically
};

// on disconnect
es.close();
```

> SSE and the DataChannel carry the same message queue — use either one.

---

## 11. DataChannel eventpush (subtitles)

Receives live **server → client** events (subtitles, speech status) over the DataChannel as an alternative to SSE.

**Setup**: the client creates the data channel before the offer, with label fixed to `chat`:

```javascript
pc = new RTCPeerConnection(config);

dc = pc.createDataChannel('chat');
dc.addEventListener('message', (evt) => {
    const data = JSON.parse(evt.data);   // subtitles/statusevent
});
dc.addEventListener('open',  () => console.log('datachannel open'));
dc.addEventListener('close', () => console.log('datachannel close'));

negotiate();   // then POST /offer as usual
```

Once the server receives the `datachannel`, it creates a message queue for that channel and pushes every `avatar_session` event as a JSON string.

**Server → client messages**:

```json
{ "status": "start", "text": "Hello, welcome to LiveTalking" }
{ "status": "end",   "text": "Hello, welcome to LiveTalking" }
```

| field | Type | Notes |
|------|------|------|
| `status` | string | `start`: this sentence began; `end`: it finished |
| `text` | string | the spoken sentence (usable for subtitles)  |

> Each sentence pushes a `start` and an `end` message; taking only `start` avoids duplicate subtitles.
> messages may also carry a TTS pass-through `tts` field; once ASR is wired in, user text will carry `from: "user"`.

**Client → server messages**:

| message | notes |
|------|------|
| `ping` | heartbeat; the server echoes the payload after `ping` back as `pong`  |

**Lifecycle**: when the data channel closes, the server cancels the push coroutine and removes it from the queue list — no leaks. Multiple channels are independent.

`web/index.html` already includes this logic; after a successful connection subtitles scroll in the "Subtitles (DataChannel)" panel.
