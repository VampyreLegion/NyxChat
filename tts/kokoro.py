import time
import numpy as np
import requests
import soundfile as sf
import resampy
from io import BytesIO

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register

@register("tts", "kokoro")
class KokoroTTS(BaseTTS):
    """Local Kokoro-FastAPI TTS (OpenAI-compatible /v1/audio/speech). No phone-home."""
    def txt_to_audio(self, msg: tuple[str, dict]):
        text, textevent = msg
        textevent = textevent or {}                      # [NYX-HARD] None-safe
        tts_cfg = textevent.get("tts") or {}
        url = getattr(self.opt, "KOKORO_URL", None) or "http://127.0.0.1:8880/v1/audio/speech"
        voice = (tts_cfg.get("ref_file")
                 or getattr(self.opt, "REF_FILE", None) or "bf_isabella")
        try:   # [NYX-FEAT v1.5.0] per-preset speaking speed (verified live: byte size scales 1/speed)
            speed = max(0.5, min(2.0, float(tts_cfg.get("speed", 1.0))))
        except (TypeError, ValueError):
            speed = 1.0
        t = time.time()
        try:
            r = requests.post(
                url,
                json={"model": "kokoro", "voice": voice, "input": text,
                      "response_format": "wav", "speed": speed},
                timeout=120,
            )
            r.raise_for_status()
        except Exception:
            logger.exception("kokoro tts request failed")
            return
        logger.info(f"-------kokoro tts time:{time.time()-t:.4f}s")
        stream = self.__create_bytes_stream(BytesIO(r.content))   # [NYX-HARD] fresh buffer per request

        if self._leadin_pending:   # [NYX-AUDIOFIX v1.8.19] see base_tts: closed-mouth beat before first words
            self._leadin_pending = False
            if self._leadin_ms > 0:
                lead = int(round(self.sample_rate * self._leadin_ms / 1000.0))
                logger.info(f"[NYX-AUDIOFIX] lead-in silence {self._leadin_ms}ms before first utterance")
                stream = np.concatenate([np.zeros(lead, dtype=np.float32), stream])

        streamlen = stream.shape[0]
        idx = 0
        while streamlen >= self.chunk and self.state == State.RUNNING:
            eventpoint = {}
            streamlen -= self.chunk
            if idx == 0:
                eventpoint = {"status": "start", "text": text}
            elif streamlen < self.chunk:
                eventpoint = {"status": "end", "text": text}
            eventpoint.update(**textevent)
            self.parent.put_audio_frame(stream[idx:idx+self.chunk], eventpoint)
            idx += self.chunk  # [NYX-AUDIO-FIX] was idx += 1: only first ~33 ms ever streamed
        if 0 < streamlen < self.chunk and self.state == State.RUNNING:
            # [NYX-TAIL] pad & emit the final short remainder (was dropped, clipping
            # up to 20 ms of speech tail)
            tail = np.pad(stream[idx:idx+streamlen], (0, self.chunk - streamlen))
            ep = {"text": text}
            if idx == 0:
                ep["status"] = "start"     # whole utterance shorter than one chunk
            ep.update(**textevent)
            self.parent.put_audio_frame(tail, ep)

    def __create_bytes_stream(self, byte_stream):
        stream, sample_rate = sf.read(byte_stream)
        logger.info(f"[INFO]tts audio stream {sample_rate}: {stream.shape}")
        stream = stream.astype(np.float32)
        if stream.ndim > 1:
            logger.info(f"[WARN] audio has {stream.shape[1]} channels, only use the first.")
            stream = stream[:, 0]
        if sample_rate != self.sample_rate and stream.shape[0] > 0:
            logger.info(f"[WARN] audio sample rate is {sample_rate}, resampling into {self.sample_rate}.")
            stream = resampy.resample(x=stream, sr_orig=sample_rate, sr_new=self.sample_rate)
        return stream
