import os
import base64
import time
import json
import uuid
import numpy as np
import resampy
import requests
from typing import Iterator

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register

# Volcengine Doubao TTS - one-way streaming synthesis over HTTP Chunked
# reference: https://docs.volcengine.com/docs/6561/2528925
URL = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
END_CODE = 20000000  # server streaming end marker


@register("tts", "doubao")
class DoubaoTTS(BaseTTS):
    """Doubao TTS (Volcengine) — one-way streaming synthesis over HTTP Chunked.

    one-shottext goes in, streaming audio out; multi-language with varied accents.

    requires env var DOUBAO_API_KEY (Volcengine console > API Key management).
    REF_FILE is the voice ID (speaker), e.g. zh_female_vv_uranus_bigtts.
    """

    def __init__(self, opt, parent):
        super().__init__(opt, parent)

        # Get the API key from the console > API Key management
        self.api_key = os.getenv("DOUBAO_API_KEY")
        # X-Api-Resource-Id: seed-tts-2.0 (LMM 2.0 voices) / seed-icl-2.0 (voice-cloning voices)
        self.resource_id = getattr(opt, "doubao_resource_id", "seed-tts-2.0")
        # voice ID, reuses the REF_FILE param
        self.voice = opt.REF_FILE or "zh_female_vv_uranus_bigtts" 

        # audio params: format supports mp3 / pcm / ogg_opus / wav; prefer pcm for streaming
        self.audio_format = getattr(opt, "doubao_audio_format", "pcm")
        self.src_sr = int(getattr(opt, "doubao_sample_rate", self.sample_rate))

        # connection reuse (Connection: keep-alive)
        self.session = requests.Session()

        if not self.api_key:
            logger.warning("DoubaoTTS: DOUBAO_API_KEY not set — export the env var")

        logger.info(
            f"DoubaoTTS init: resource_id={self.resource_id}, voice={self.voice}, "
            f"format={self.audio_format}, sample_rate={self.src_sr}"
        )

    def txt_to_audio(self, msg: tuple[str, dict]):
        text, textevent = msg

        # voice / model version overridable per message
        tts_cfg = textevent.get("tts", {})
        speaker = tts_cfg.get("ref_file", self.voice)
        resource_id = tts_cfg.get("resource_id", self.resource_id)

        self.stream_tts(
            self._synthesize(text=text, speaker=speaker, resource_id=resource_id),
            msg,
        )

    # ── API calls ──────────────────────────────────────────────

    def _synthesize(self, text: str, speaker: str, resource_id: str) -> Iterator[bytes]:
        """Call the one-way streaming API, yielding decoded audio bytes segment by segment."""
        headers = {
            "X-Api-Key": self.api_key,
            "X-Api-Resource-Id": resource_id,
            "X-Api-Request-Id": str(uuid.uuid4()),
            "Content-Type": "application/json",
            "Connection": "keep-alive",
            "X-Control-Require-Usage-Tokens-Return": "*",
        }

        payload = {
            "req_params": {
                "text": text,
                "speaker": speaker,
                "audio_params": {
                    "format": self.audio_format,
                    "sample_rate": self.src_sr,
                },
            }
        }

        start = time.perf_counter()
        logger.info(f"DoubaoTTS POST speaker={speaker} text={text[:60]}...")

        try:
            with self.session.post(
                URL, headers=headers, json=payload, stream=True, timeout=120
            ) as res:
                if res.status_code != 200:
                    logger.error("DoubaoTTS server error: %s", res.text)
                    return

                first = True
                for line in res.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        logger.error("DoubaoTTS cannot parse response line: %s", line)
                        continue

                    code = data.get("code", 0)
                    if code == 0:
                        b64 = data.get("data")
                        if not b64:
                            continue
                        if first:
                            end = time.perf_counter()
                            logger.info(f"doubao tts Time to first chunk: {end - start}s")
                            first = False
                        if self.state == State.RUNNING:
                            yield base64.b64decode(b64)
                    elif code == END_CODE:
                        break
                    else:
                        logger.error("DoubaoTTS error response: %s", data)
                        break

        except requests.exceptions.Timeout:
            logger.error("DoubaoTTS request timeout")
        except Exception:
            logger.exception("DoubaoTTS synthesize error")

    # ── stream → frames (same as omnitts / fish mode) ──────────────

    def stream_tts(self, audio_stream: Iterator[bytes], msg: tuple[str, dict]):
        text, textevent = msg
        first = True
        last_stream = np.array([], dtype=np.float32)

        for chunk in audio_stream:
            if not chunk or len(chunk) == 0:
                continue

            # Raw PCM 16-bit → float32
            stream = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32767

            # resample to 16kHz when rates differ 16kHz
            if self.src_sr != self.sample_rate:
                stream = resampy.resample(
                    x=stream, sr_orig=self.src_sr, sr_new=self.sample_rate
                )

            # append previous leftover
            if last_stream.shape[0] > 0:
                stream = np.concatenate([last_stream, stream])

            total = stream.shape[0]
            idx = 0
            while total - idx >= self.chunk and self.state == State.RUNNING:
                eventpoint = {}
                if first:
                    eventpoint = {"status": "start", "text": text}
                    first = False
                eventpoint.update(**textevent)
                self.parent.put_audio_frame(
                    stream[idx : idx + self.chunk], eventpoint
                )
                idx += self.chunk

            last_stream = stream[idx:]  # sub-chunk remainder kept for next time

        # ── send end marker ──
        eventpoint = {"status": "end", "text": text}
        eventpoint.update(**textevent)
        self.parent.put_audio_frame(
            np.zeros(self.chunk, dtype=np.float32), eventpoint
        )

    def stop_tts(self):
        self.session.close()
        logger.info("DoubaoTTS session closed")
