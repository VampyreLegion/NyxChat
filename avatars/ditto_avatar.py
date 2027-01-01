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
from threading import Thread, Event, Lock

import numpy as np
import cv2
import torch

from avatars.base_avatar import BaseAvatar, AudioFrameData
from utils.logger import logger
from utils.safety import validate_safe_id, resolve_child_path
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
    avatar_id = validate_safe_id(avatar_id, "avatar_id")
    base = resolve_child_path("./data/avatars", avatar_id)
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
        #   absolute index 0..PREPEND_SILENCE = prepad zeros, then stepped real/pad audio.
        # _feed holds only the live window [_feed_base, _stepped); consumed head is
        # trimmed each step (review r1 fix: unbounded np.concatenate was O(n²)).
        self._lock = Lock()                    # guards _feed/_feed_speaking/_stepped/_pending_eps
        self._feed = np.zeros(PREPEND_SILENCE, dtype=np.float32)
        self._feed_speaking = np.zeros(PREPEND_SILENCE, dtype=np.int8)
        self._feed_base = 0                    # absolute index of _feed[0]
        self._stepped = PREPEND_SILENCE        # absolute length of feed materialised
        self._carry_item = None                # partial chunk carried to next step (keeps order)
        self._frame_k = 0
        self._pending_eps = []                 # [(abs_pos, eventpoint), ...]
        self.align_offset = ALIGN_OFFSET_SAMPLES
        self._trim_margin = 640 * 20           # frames of head kept behind the writer

    # ---- audio input (overrides base: base routes into self.asr) ----------
    def put_audio_frame(self, audio_chunk, datainfo: dict = {}):
        self.audio_q.put(AudioFrameData(data=np.asarray(audio_chunk, dtype=np.float32),
                                        type=0, userdata=datainfo or {}))

    def flush_talk(self):
        if hasattr(self, 'tts') and hasattr(self.tts, 'flush_talk'):
            self.tts.flush_talk()
        self.custom_audiotype = 0

    # ---- feed-timeline helpers (driver thread only; lock guards writers/readers)
    def _ensure_stepped(self, upto, keep_from=None):
        """Extend feed timeline to absolute `upto`, pulling real audio from
        audio_q in arrival order (a partial chunk is CARRIED to the next step,
        never re-queued — review r1: re-queue reordered audio). Starved
        stretches become silence (type-1). Consumed head is trimmed so the
        buffers stay O(window), not O(session)."""
        if upto > self._stepped + 16000:
            logger.warning(f"[ditto] reader starved: frame needs lag > {(upto-self._stepped)/16000:.2f}s")
        parts, spk_flags, eps, got = [], [], [], 0
        while got < upto - self._stepped:
            need = upto - self._stepped - got
            item = self._carry_item
            if item is None:
                try:
                    item = self.audio_q.get_nowait()
                except queue.Empty:
                    break
            chunk = np.asarray(item.data, dtype=np.float32)
            if len(chunk) == 0:
                item = None
                continue
            take = min(len(chunk), need)
            if item.userdata:
                eps.append((self._stepped + got, dict(item.userdata)))
            parts.append(chunk[:take]); spk_flags.append(1); got += take
            if take < len(chunk):
                item.data = chunk[take:]
                item.userdata = {}          # eventpoint already recorded at its position
                self._carry_item = item     # stays at HEAD of the stream next step
                break
            self._carry_item = None
        seg = (np.concatenate(parts) if got else np.zeros(0, np.float32))
        seg_spk = (np.ones(got, np.int8) if got else np.zeros(0, np.int8))
        with self._lock:
            self._feed = np.concatenate([self._feed, seg,
                                         np.zeros(upto - self._stepped - got, np.float32)])
            self._feed_speaking = np.concatenate([self._feed_speaking, seg_spk,
                                                  np.zeros(upto - self._stepped - got, np.int8)])
            self._stepped = max(self._stepped, upto)
            self._pending_eps.extend(eps)
            # trim head behind both the writer's reach and the caller's pending window
            fk = getattr(self, "_frame_k", 0)
            cap = self._stepped - 2 * SAMPLES_PER_FRAME
            if keep_from is not None:
                cap = min(cap, keep_from)
            new_base = max(0, min(fk * SAMPLES_PER_FRAME + self.align_offset - self._trim_margin, cap))
            drop = new_base - self._feed_base
            if drop > 0:
                self._feed = self._feed[drop:]
                self._feed_speaking = self._feed_speaking[drop:]
                self._feed_base = new_base

    def _window_for_step(self, step_start):
        """Zero-padded run_chunk window starting at absolute feed index (driver thread)."""
        with self._lock:
            s0 = max(step_start, self._feed_base) - self._feed_base
            seg = self._feed[s0:s0 + SPLIT_LEN]
        if len(seg) < SPLIT_LEN:
            seg = np.pad(seg, (0, SPLIT_LEN - len(seg)))
        return seg.astype(np.float32)

    # ---- ditto driver: run_chunk cadence ------------------------------------
    def _ditto_driver(self, quit_event):
        k = 0
        next_step = PREPEND_SILENCE   # same window schedule as r1 (align_offset calibrated on it)
        while not quit_event.is_set():
            self._ensure_stepped(next_step + STEP_SAMPLES, keep_from=next_step)
            window = self._window_for_step(next_step)
            next_step += STEP_SAMPLES
            t0 = time.perf_counter()
            self.sdk.run_chunk(window, CHUNKSIZE)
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

        start = k * SAMPLES_PER_FRAME + self.align_offset   # absolute feed coords
        end = start + SAMPLES_PER_FRAME
        a = np.zeros(SAMPLES_PER_FRAME, np.float32)
        sp = np.zeros(SAMPLES_PER_FRAME, np.int8)
        userdata = {}
        fired_eps = []
        with self._lock:
            base = self._feed_base
            hi = min(end, self._stepped, base + len(self._feed))
            s0, s1 = max(start, base), max(start, hi)
            if s1 > s0:
                a[s0 - start:s1 - start] = self._feed[s0 - base:s1 - base]
                sp[s0 - start:s1 - start] = self._feed_speaking[s0 - base:s1 - base]
            fired = [i for i, (pos, ep) in enumerate(self._pending_eps) if pos < end]
            for i in fired:
                ep = self._pending_eps[i][1]
                fired_eps.append(ep)
                userdata.update(ep)
            for i in reversed(fired):
                self._pending_eps.pop(i)
        for ep in fired_eps:
            self.notify(ep)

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
        # [NYX-EYES v1.6.0] gaze-follow / soft head sway via overall_ctrl_info
        if getattr(self, "eye_brain", None) is not None and self.eye_brain.mode != "off":
            try:
                from nyx_eyes import DittoEyeController
                self.eye_ctrl = DittoEyeController(
                    self.sdk, self.eye_brain, lambda: self._frame_k)
                logger.info("[nyx-eyes] Ditto eye controller active (mode=%s)", self.eye_brain.mode)
            except Exception as e:
                logger.warning(f"[nyx-eyes] ditto ctrl wiring failed: {e}")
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
