# NyxChat

**NyxChat** is Nyx Studios' local, fully-offline talking-avatar experience:
a photoreal face that listens, thinks and speaks — nothing leaves the house.

| Layer | Engine | Port |
|---|---|---|
| Face | MuseTalk V15 (LiveTalking fork) | 8011 (WebRTC) |
| Brain | Basalt (local vLLM, persona-tuned) | 8092 |
| Voice | Kokoro-FastAPI (`bf_isabella`) | 8880 |

Built on [lipku/LiveTalking](https://github.com/lipku/LiveTalking) (Apache-2.0);
face engine [TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk) (MIT).
See `NOTICE`.

## Releases

Every deployed release is an **annotated git tag** — `git describe --tags` in this
directory is the authoritative answer to "which NyxChat are we running?"
The server logs the tag at startup (`NyxChat <tag>` in the banner).

| Tag | Date | Notes |
|---|---|---|
| v1.0.0 | 2026-12-31 | First release: MuseTalk V15 + motion-loop avatar, Kokoro voice, Basalt brain, English UI, head sway/nod idle motion (Emma-class) |

## Provenance (local engine fixes carried in this fork)

- `avatars/musetalk/myutil.py` — clamp paste-back crop to frame bounds ([NYX-MT-BLEND]); fixes silent mouth-freeze on tightly-cropped portrait avatars.
- `tts/kokoro.py` — chunk stride `idx += self.chunk` ([NYX-AUDIO-FIX]); upstream stride of 1 streamed only the first ~33 ms of every utterance.
- `web/index.html` — English default UI + audio-autoplay unlock + RX level meter.
- `avatars/musetalk/genavatar` workflow + `nyx_motion.py` — periodic-motion avatar loop generator.

## Setup (assets are not in git)

- `models/` — musetalkV15, dwpose, face-parse, sd-vae-ft-mse, whisper (mirror: `hf-mirror.com/yiliAST/livetalking-assets`)
- `data/avatars/` — built avatars (`nyx` wav2lip, `nyx_mt` portrait, `nyx_mt2` motion-loop)
- Run: `python3 -u app.py --transport webrtc --model musetalk --avatar_id nyx_mt2 --listenport 8011`
- Voice/brain endpoints and persona live in `config.yaml` / `llm.py`.
