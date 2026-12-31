###############################################################################
#  Ditto talkinghead avatar — [NYX-DITTO] port of the proven fast-stream core
#  (ops/ditto_nyx_fast.py r1: RTF 0.76 / ~27 fps sustained on GB10) into the
#  NyxChat session architecture.
#
#  Ditto renders FULLY COMPOSITED frames (its own paste-back onto the source
#  portrait) and animates head + eyes + mouth from audio, so it bypasses the
#  mel-ASR feature path entirely: raw 16 kHz chunks are fed straight into the
#  Ditto SDK (HubERT lives inside it) and composited frames arriving from the
#  SDK writer chain are paired back to the audio feed timeline 1:1
#  (25 fps ⇔ 640 samples per frame). Ditto renders silence too, so the head
#  stays alive when idle.
#
#  Heavy pieces (per skill talking-avatar-stack §Fast Stream Renderer):
#    - FastWarp   = WarpingNetwork .pth under torch autocast fp16 (~21 ms/fr,
#                   beats the TRT GridSample3D-plugin path, fp32-only plugin)
#    - FastDecode = TRTWrapper(decoder_fp8.engine) with setup() HOISTED and IO
#                   buffers cached (their wrapper reallocs every call ≈ 38 ms)
#    - hybrid cfg pkl v0.4_hubert_cfg_nyx_fast (small nets stay torch .pth)
###############################################################################

import os
import sys
import time
import queue
from queue import Queue
from threading import Thread, Event

import numpy as np
import cv2
import torch

from avatars.base_avatar import BaseAvatar, AudioFrameData
from utils.logger import logger
from registry import register

DITTO_HOME = os.environ.get("DITTO_HOME", os.path.expanduser("~/legionprojects/ditto-talkinghead"))
if DITTO_HOME not in sys.path:
    sys.path.insert(0, DITTO_HOME)

CK = os.path.join(DITTO_HOME, "checkpoints")
FAST_CFG = os.path.join(CK, "ditto_cfg", "v0.4_hubert_cfg_nyx_fast.pkl")
TRT_DIR = os.path.join(CK, "ditto_trt_nyx")
WARP_PTH = os.path.join(CK, "ditto_pytorch", "models", "warp_network.pth")
DECODER_FP8 = os.path.join(TRT_DIR, "decoder_fp8.engine")

SAMPLE_RATE = 16000
FPS = 25
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS          # 640
CHUNKSIZE = (3, 5, 2)                           # hubert online cadence
SPLIT_LEN = int(sum(CHUNKSIZE) * 0.04 * SAMPLE_RATE) + 80   # 6480 (window)
STEP_SAMPLES = CHUNKSIZE[1] * 640               # 3200 (5 frames per run_chunk)
PREPEND_SILENCE = CHUNKSIZE[0] * 640            # 1920 — matches proven r1 feed

# Feed-timeline alignment: frame k carries feed[k*640 + ALIGN_OFFSET ...].
# Calibrated 2026-12-31 by ops/ditto_avatar_check.py burst+cross-correlation
# (r=0.28 @ lag 0): online-mode windows leave the rendered video ~13 frames
# ahead of naive feed[k*640] pairing → 13×640 = 8320 samples.
ALIGN_OFFSET_SAMPLES = int(os.environ.get("DITTO_ALIGN_OFFSET", "8320"))

SETUP_KWARGS = dict(
    online_mode=True,
    sampling_timesteps=12,
    smo_k_s=25, smo_k_d=7,
    overall_ctrl_info={"delta_pitch": 1},
    template_n_frames=1,
)


# ---------------------------------------------------------------------------
# Fast components (lifted from ops/ditto_nyx_fast.py r1, per-session instances:
# FastDecode owns mutable TRT IO buffers — not safe to share across sessions)
# ---------------------------------------------------------------------------
class FastDecode:
    """FP8 decoder engine with setup() hoisted and IO buffers cached."""

    def __init__(self, engine_path):
        from core.utils.tensorrt_utils import TRTWrapper
        self.model = TRTWrapper(engine_path)
        self.ready = False

    def __call__(self, f_3d):
        feat = (f_3d.detach().float().cpu().numpy() if torch.is_tensor(f_3d)
                else np.asarray(f_3d)).astype(np.float32)
        if not self.ready:
            self.model.setup({"feature": np.ascontiguousarray(feat)})
            self.ready = True
        else:
            np.copyto(self.model.buffer["feature"][0], feat)
        self.model.infer()
        pred = self.model.buffer["output"][0]
        return np.transpose(pred[0], [1, 2, 0]).clip(0, 1) * 255

    def close(self):
        try:
            self.model.destroy()
        except Exception:
            pass


class FastWarp:
    """WarpingNetwork .pth under torch autocast fp16 (native 5D grid_sample)."""

    def __init__(self, pth_path):
        from core.models.modules import WarpingNetwork
        self.net = WarpingNetwork()
        self.net.load_model(pth_path).to("cuda").eval().requires_grad_(False)

    def __call__(self, f_s, x_s, x_d):
        dev = "cuda"
        t = lambda v: torch.as_tensor(v, device=dev, dtype=torch.float32)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            return self.net(t(f_s), t(x_s), t(x_d))


class _FrameSink:
    """Replaces SDK.writer. Must expose close() — SDK.close() calls writer.close()
    (silently truncates if missing, proven pitfall)."""

    def __init__(self, on_frame):
        self._on_frame = on_frame
        self.count = 0

    def __call__(self, rgb, fmt="rgb"):
        self.count += 1
        self._on_frame(rgb)

    def close(self):
        pass


# ---------------------------------------------------------------------------
# app.py module interface
# ---------------------------------------------------------------------------
def load_model(opt=None):
    """Validate fast assets; heavy nets build per session inside DittoReal
    (StreamSDK binds source image + worker threads + TRT IO buffers to a
    session). Returns a lightweight descriptor."""
    missing = [p for p in (FAST_CFG, DECODER_FP8, WARP_PTH) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"[NYX-DITTO] missing fast assets: {missing} — see skill "
            f"talking-avatar-stack §Fast Stream Renderer")
    return {"cfg": FAST_CFG, "data_root": TRT_DIR}


def load_avatar(avatar_id):
    """Ditto needs only a single source portrait."""
    base = os.path.join("./data/avatars", avatar_id)
    for name in ("source.png", "source.jpg", "source.jpeg", "source.webp"):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return {"source_path": p}
    raise FileNotFoundError(f"[NYX-DITTO] no source.* portrait in {base}")


def warm_up(*args, **kwargs):
    logger.info("[NYX-DITTO] warm-up deferred to session setup (first run_chunk)")


# ---------------------------------------------------------------------------
# The avatar
# ---------------------------------------------------------------------------
@register("avatar", "ditto")
class DittoReal(BaseAvatar):
    """LiveTalking-contract wrapper around the Ditto fast-stream SDK."""

    def __init__(self, opt, model, avatar):
        super().__init__(opt)
        self.model = model
        self.avatar = avatar

        from stream_pipeline_online import StreamSDK
        self._StreamSDK = StreamSDK
        self.sdk = None

        # raw 16 kHz AudioFrameData chunks from TTS (put_audio_frame override)
        self.audio_q: Queue = Queue()

        # feed timeline = what run_chunk windows were built from:
        #   feed[0:PREPEND_SILENCE] = prepad zeros, then stepped real/pad audio.
        self._feed = np.zeros(0, dtype=np.float32)
        self._feed_speaking = np.zeros(0, dtype=np.int8)  # 1 = real audio samples
        self._feed = np.zeros(PREPEND_SILENCE, dtype=np.float32)
        self._feed_speaking = np.zeros(PREPEND_SILENCE, dtype=np.int8)
        self._stepped = PREPEND_SILENCE   # feed length already materialised
        self._frame_k = 0
        self._pending_eps = []            # [(feed_pos, eventpoint), ...]
        self.align_offset = ALIGN_OFFSET_SAMPLES

    # ---- audio input (overrides base: base routes into self.asr) ----------
    def put_audio_frame(self, audio_chunk, datainfo: dict = {}):
        self.audio_q.put(AudioFrameData(data=np.asarray(audio_chunk, dtype=np.float32),
                                        type=0, userdata=datainfo or {}))

    def flush_talk(self):
        if hasattr(self, 'tts') and hasattr(self.tts, 'flush_talk'):
            self.tts.flush_talk()
        self.custom_audiotype = 0

    # ---- feed-timeline helpers (driver thread only) ------------------------
    def _ensure_stepped(self, upto):
        """Extend feed timeline to `upto` samples, pulling from audio_q;
        starved stretches are silence (type-1)."""
        while self._stepped < upto:
            need = min(STEP_SAMPLES, upto - self._stepped)
            parts, flags, got = [], [], 0
            while got < need:
                try:
                    item = self.audio_q.get_nowait()
                except queue.Empty:
                    break
                chunk = item.data
                if len(chunk) == 0:
                    continue
                if item.userdata:
                    self._pending_eps.append((self._stepped + got, dict(item.userdata)))
                take = min(len(chunk), need - got)
                parts.append(chunk[:take]); flags.append(1); got += take
                if take < len(chunk):
                    # put the remainder back for the next step
                    item.data = chunk[take:]
                    if item.userdata:
                        item.userdata = {}
                    self.audio_q.put(item)
            if got:
                self._feed = np.concatenate([self._feed, np.concatenate(parts),
                                             np.zeros(need - got, np.float32)])
                self._feed_speaking = np.concatenate([self._feed_speaking,
                                                      np.ones(got, np.int8),
                                                      np.zeros(need - got, np.int8)])
            else:
                self._feed = np.concatenate([self._feed, np.zeros(need, np.float32)])
                self._feed_speaking = np.concatenate([self._feed_speaking,
                                                      np.zeros(need, np.int8)])
            self._stepped += need

    # ---- ditto driver: run_chunk cadence ------------------------------------
    def _ditto_driver(self, quit_event):
        k = 0
        while not quit_event.is_set():
            self._ensure_stepped(self._stepped + STEP_SAMPLES)
            start = self._stepped - STEP_SAMPLES
            window = self._feed[start:start + SPLIT_LEN]
            if len(window) < SPLIT_LEN:
                window = np.pad(window, (0, SPLIT_LEN - len(window)))
            t0 = time.perf_counter()
            self.sdk.run_chunk(window.astype(np.float32), CHUNKSIZE)
            # output backpressure — same policy as BaseAvatar.render
            buffer_size = self.output.get_buffer_size() if hasattr(self.output, 'get_buffer_size') else 0
            if buffer_size >= 5:
                logger.debug('[ditto] sleep qsize=%d', buffer_size)
                time.sleep(0.04 * buffer_size * 0.8)
            k += 1
            if k % 100 == 0:
                logger.info(f"[ditto] driver: {k} chunks stepped "
                            f"({self._stepped/16000:.1f}s feed), last run_chunk "
                            f"{(time.perf_counter()-t0)*1000:.0f}ms")
        logger.info('[ditto] driver thread stop')

    # ---- frame sink (SDK writer thread) → res_frame_queue -------------------
    def _on_frame(self, rgb):
        k = self._frame_k
        self._frame_k += 1
        frame = np.ascontiguousarray(
            np.clip(rgb, 0, 255).astype(np.uint8)[:, :, ::-1])  # rgb → bgr

        start = k * SAMPLES_PER_FRAME + self.align_offset
        end = start + SAMPLES_PER_FRAME
        a = np.zeros(SAMPLES_PER_FRAME, np.float32)
        sp = np.zeros(SAMPLES_PER_FRAME, np.int8)
        feed = self._feed                    # GIL-safe snapshots
        speak = self._feed_speaking
        hi = min(end, self._stepped, len(feed))
        s0, s1 = max(0, start), max(0, hi)
        if s1 > s0:
            a[s0 - start:s1 - start] = feed[s0:s1]
            sp[s0 - start:s1 - start] = speak[s0:s1]

        userdata = {}
        keep = []
        for pos, ep in self._pending_eps:
            if pos < end:
                userdata.update(ep)
                self.notify(ep)
            else:
                keep.append((pos, ep))
        self._pending_eps = keep

        t0 = 0 if sp[:SAMPLES_PER_FRAME // 2].any() else 1
        t1 = 0 if sp[SAMPLES_PER_FRAME // 2:].any() else 1
        pairs = [AudioFrameData(data=a[:SAMPLES_PER_FRAME // 2], type=t0,
                                userdata=userdata),
                 AudioFrameData(data=a[SAMPLES_PER_FRAME // 2:], type=t1)]
        self.res_frame_queue.put((frame, pairs, 0))

    # ---- render loop (overrides base: no asr, ditto SDK supplies frames) ----
    def process_frames(self, quit_event):
        self.output.start()
        while not quit_event.is_set():
            try:
                res_frame, audio_frames, idx = self.res_frame_queue.get(block=True, timeout=0.5)
            except queue.Empty:
                continue

            self.speaking = any(af.type == 0 for af in audio_frames)
            combine_frame = res_frame
            cv2.putText(combine_frame, "NyxChat", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128, 128, 128), 1)

            self.output.push_video_frame(combine_frame)
            self.record_video_data(combine_frame)

            for audio_frame in audio_frames:
                frame = (audio_frame.data * 32767).astype(np.int16)
                self.output.push_audio_frame(frame, audio_frame.userdata)
                self.record_audio_data(frame)

        self.output.stop()
        logger.info('[ditto] process_frames thread stop')

    def render(self, quit_event):
        self.quit_event = quit_event
        self.init_customindex()
        self.tts.render(quit_event)

        logger.info(f"[NYX-DITTO] SDK setup: source={self.avatar['source_path']}")
        t0 = time.perf_counter()
        self.sdk = self._StreamSDK(self.model["cfg"], self.model["data_root"])
        self.sdk.warp_f3d = FastWarp(WARP_PTH)
        self.sdk.decode_f3d = FastDecode(DECODER_FP8)
        tmp_out = f"/tmp/nyxchat_ditto_{self.sessionid}.mp4"
        self.sdk.setup(self.avatar["source_path"], tmp_out, **SETUP_KWARGS)
        self.sdk.writer = _FrameSink(self._on_frame)
        logger.info(f"[NYX-DITTO] SDK ready in {time.perf_counter()-t0:.1f}s "
                    f"(align_offset={self.align_offset})")

        driver_quit = Event()
        driver = Thread(target=self._ditto_driver, args=(driver_quit,), daemon=True)
        driver.start()

        process_quit = Event()
        process_thread = Thread(target=self.process_frames, args=(process_quit,), daemon=True)
        process_thread.start()

        while not quit_event.is_set():
            time.sleep(0.1)

        driver_quit.set()
        driver.join()
        try:
            self.sdk.close()   # flushes the worker chain; sink drains to queue
        except Exception as e:
            logger.error(f"[NYX-DITTO] sdk close: {e}")
        try:
            os.remove(tmp_out)
        except OSError:
            pass
        self.sdk = None

        process_quit.set()
        process_thread.join()
        logger.info('[ditto] render thread stop')
