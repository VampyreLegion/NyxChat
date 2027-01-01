import os
import time
import math
import numpy as np
import azure.cognitiveservices.speech as speechsdk

from utils.logger import logger
from .base_tts import BaseTTS, State
from registry import register

@register("tts", "azuretts")
class AzureTTS(BaseTTS):
    """Azure Speech (Cognitive Services) — HTTP-based streaming synthesis.

    audiooutput format is fixed 16kHz 16bit mono PCM, streamed out chunk by chunk via the synthesizing callback.

    requires env vars AZURE_SPEECH_KEY and AZURE_TTS_ENDPOINT
    REF_FILE is the voice name, e.g. zh-CN-XiaoxiaoMultilingualNeural.

    """

    def __init__(self, opt, parent):
        super().__init__(opt, parent)
        self.audio_buffer = b''
        self.voice = opt.REF_FILE or "zh-CN-XiaoxiaoMultilingualNeural"   # https://learn.microsoft.com/zh-cn/azure/ai-services/speech-service/language-support?tabs=tts
        speech_key = os.getenv("AZURE_SPEECH_KEY")
        speech_endpoint = os.getenv("AZURE_TTS_ENDPOINT")

        if not speech_key or not speech_endpoint:
            logger.warning("AzureTTS: AZURE_SPEECH_KEY / AZURE_TTS_ENDPOINT not set — check the environment")

        #speech_endpoint = f"wss://{tts_region}.tts.speech.microsoft.com/cognitiveservices/websocket/v2"
        self.speech_config = speechsdk.SpeechConfig(subscription=speech_key, endpoint=speech_endpoint)
        self.speech_config.speech_synthesis_voice_name = self.voice
        self.speech_config.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Raw16Khz16BitMonoPcm)

        # get the in-memory streamed result
        self.speech_synthesizer = speechsdk.SpeechSynthesizer(speech_config=self.speech_config, audio_config=None)
        self.speech_synthesizer.synthesizing.connect(self._on_synthesizing)
        self.speech_synthesizer.synthesis_completed.connect(self._on_completed)
        self.speech_synthesizer.synthesis_canceled.connect(self._on_canceled)

        # streaming context of the current message; callbacks attach eventpoint
        self._cur_text = ""
        self._cur_textevent = {}
        self._first = True       # whether the start event is still unsent start event
        self._ended = False      # whether the end event was sent end event (prevent duplicates)
        self._t_start = None     # first-chunk latency timer

        logger.info(f"AzureTTS init: voice={self.voice}")

    def txt_to_audio(self, msg: tuple[str, dict]):
        msg_text, textevent = msg

        # overridable per message: voice
        tts_cfg = textevent.get("tts", {})
        voice = tts_cfg.get("ref_file", self.voice)

        # reset streaming state for this message
        self.audio_buffer = b''
        self._cur_text = msg_text
        self._cur_textevent = textevent
        self._first = True
        self._ended = False
        self._t_start = time.perf_counter()

        logger.info(f"AzureTTS synthesize: voice={voice} text={msg_text[:60]}...")

        try:
            result = self.speech_synthesizer.speak_text(msg_text) 

            # # latency metrics
            # fb_latency = int(result.properties.get_property(
            #     speechsdk.PropertyId.SpeechServiceResponse_SynthesisFirstByteLatencyMs
            # ))
            # fin_latency = int(result.properties.get_property(
            #     speechsdk.PropertyId.SpeechServiceResponse_SynthesisFinishLatencyMs
            # ))
            # logger.info(f"azure audio gen: first-byte latency {fb_latency} ms, finish latency {fin_latency} ms, result_id={result.result_id}")
        except Exception:
            logger.exception("AzureTTS synthesize error")
            self._finish()

        # fallback: if the completion callback never fired, emit the end marker here
        self._finish()

    # ── streaming callbacks ──────────────────────────────────────────────

    def _on_synthesizing(self, evt: speechsdk.SpeechSynthesisEventArgs):
        """Fired per arriving audio chunk (reason == SynthesizingAudio)."""
        if evt.result.reason == speechsdk.ResultReason.Canceled:
            self._finish(error="canceled")
            return
        if self.state != State.RUNNING:
            self.audio_buffer = b''
            return

        data = evt.result.audio_data
        if not data:
            return

        self.audio_buffer += data
        chunk_bytes = self.chunk * 2  # 320 samples * 2 bytes (int16)
        while len(self.audio_buffer) >= chunk_bytes:
            raw = self.audio_buffer[:chunk_bytes]
            self.audio_buffer = self.audio_buffer[chunk_bytes:]

            frame = (np.frombuffer(raw, dtype=np.int16)
                       .astype(np.float32) / 32767.0)

            eventpoint = {}
            if self._first:
                eventpoint = {"status": "start", "text": self._cur_text}
                self._first = False
                logger.info(f"azure first-chunk latency: {time.perf_counter() - self._t_start:.2f}s")
            eventpoint.update(**self._cur_textevent)
            self.parent.put_audio_frame(frame, eventpoint)

    def _on_completed(self, evt: speechsdk.SpeechSynthesisEventArgs):
        """Synthesis complete (reason == SynthesizingAudioCompleted)."""
        self._finish()

    def _on_canceled(self, evt: speechsdk.SpeechSynthesisEventArgs):
        details = evt.result.cancellation_details
        error = f"canceled: {details.reason}"
        if details.reason == speechsdk.CancellationReason.Error:
            error = f"canceled: {details.reason}, {details.error_details}"
        self._finish(error=error)

    # ── finish handling (idempotent) ───────────────────────────────────────

    def _finish(self, error: str = None):
        if self._ended:
            return
        self._ended = True

        if error:
            logger.error(f"AzureTTS synthesis-end error: {error}")

        # send end marker (same as doubao/omnitts mode)
        if self.state == State.RUNNING:
            eventpoint = {"status": "end", "text": self._cur_text}
            eventpoint.update(**self._cur_textevent)
            self.parent.put_audio_frame(
                np.zeros(self.chunk, dtype=np.float32), eventpoint
            )

    def stop_tts(self):
        try:
            self.speech_synthesizer.stop_speaking()
        except Exception:
            pass
        logger.info("AzureTTS stopped")
