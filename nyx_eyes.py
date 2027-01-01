###############################################################################
#  nyx_eyes — selectable eye/blink behaviour for NyxChat avatars   [NYX-EYES v1.6.0]
#
#  Modes (per session, hot-switchable at runtime):
#    off        — engine default (Ditto: audio-driven eyes; MuseTalk: frozen source)
#    procedural — synthetic blinks + micro-saccades (both engines)
#    camera     — MediaPipe Face Mesh on the local webcam; avatar gaze follows
#                 the viewer's head. Falls back to procedural when no camera or
#                 no face found for >3 s (logged, self-healing).
#
#  MuseTalk: the engine regenerates the mouth region only, so eyes are applied
#  to the SOURCE frame (frame_list_cycle) BEFORE paste-back:
#    blink  — eyelid skin-band interpolation (upper→lower lid), Poisson timing
#    saccade — small iris-region translation
#    camera — gaze offset derived from viewer head yaw/pitch, with smoothing
#  Ditto: eyes are already audio-animated; procedural adds blinks on top via
#  per-frame ctrl_info (delta_exp eyelid rows) + delta_yaw/soft head, and
#  camera mode sets a persistent gaze-follow delta via overall_ctrl_info.
###############################################################################

import glob
import math
import os
import random
import threading
import time
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp

from utils.logger import logger

MODES = ("off", "procedural", "camera")


def _clampf(v, lo, hi):
    return max(lo, min(hi, float(v)))


# ---------------------------------------------------------------------------
#  Per-session brain: produces one EyeState per rendered frame index
# ---------------------------------------------------------------------------
class _Blink:
    __slots__ = ("start", "len")

    def __init__(self, start, length):
        self.start = start
        self.len = length

    def openness(self, frame_idx):
        """0 = wide open, 1 = shut. Smooth cosine close+open over self.len frames."""
        d = frame_idx - self.start
        if d < 0 or d >= self.len:
            return 0.0
        t = d / self.len                      # 0..1
        return math.sin(math.pi * t) ** 0.7   # fast close, brief hold, softer open


def _iter_mjpeg(url, stop):
    """[NYX-VISION r14] Yield complete JPEGs from an MJPEG endpoint until stop.
    Shared by VisionService (room feed) and EyeBrain (follow-me camera) so all
    consumers ride the photo-booth's single-opener C615 stream when it's up."""
    import urllib.request
    while not stop.is_set():
        try:
            req = urllib.request.Request(url, headers={"X-Nyx-Stream": "1"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                buf = b""
                while not stop.is_set():
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) > 4 << 20:
                        s0 = buf.find(b"\xff\xd8")
                        buf = buf[s0:] if 0 < s0 < (1 << 20) else b""
                    while True:
                        s = buf.find(b"\xff\xd8")
                        if s < 0:
                            buf = b""
                            break
                        e = buf.find(b"\xff\xd9", s)
                        if e < 0:
                            break
                        yield buf[s:e + 2]
                        buf = buf[e + 2:]
        except Exception as e:
            logger.debug("[nyx-vision] mjpeg stream %s dropped (%s) — retrying", url, e)
            yield None   # [NYX-VISION r15] tell consumers the stream dropped;
                         # it may be gone for good and they must be able to notice
            stop.wait(2.0)


class EyeBrain:
    """Synthetic + camera-driven eye state generator (engine-agnostic, integer
    openness/gaze per frame). Frame-rate assumed 25 fps for timing math."""

    def __init__(self, fps=25, mode="procedural", frame_provider=None):
        self.fps = fps
        self.mode = mode
        self._frame_provider = frame_provider
        self.lock = threading.Lock()
        # blink scheduling
        self._next_blink_t = time.time() + random.uniform(1.5, 3.0)
        self._blinks = []                      # list[_Blink]
        self._frame_t0 = time.time()
        # gaze state (normalised -1..1, +x = viewer's right, +y = up)
        self._gaze = np.zeros(2, np.float32)
        self._gaze_target = np.zeros(2, np.float32)
        self._next_saccade_t = time.time() + random.uniform(0.4, 1.2)
        self._stare_t = time.time()            # long-fixation drift anchor
        # camera plumbing
        self._viewer = np.zeros(2, np.float32)   # viewer head offset (yaw, pitch) norm
        self._last_face_t = 0.0
        self._camera = None
        self._cam_src = None
        self._cam_thread = None
        self._cam_stop = threading.Event()
        self._mp_face = None
        if mode == "camera":
            self._start_camera()

    # ---- public ------------------------------------------------------------
    def set_mode(self, mode):
        assert mode in MODES, f"unknown eye mode {mode!r}"
        if mode == self.mode:
            return
        self.mode = mode
        if mode == "camera" and self._cam_thread is None:
            self._start_camera()
        elif mode != "camera" and (self._cam_thread is not None or self._camera is not None):
            self._stop_camera()

    def state(self, frame_idx):
        """Return (gaze: np.float32[2] in -1..1, blink_open: 0..1 closedness).
        Safe to call from render threads at any frame cadence."""
        now = time.time()
        with self.lock:
            # schedule blinks: Poisson-ish mean 4.5 s, plus micro-blinks
            while now >= self._next_blink_t:
                if random.random() < 0.12:
                    length = int(self.fps * random.uniform(0.06, 0.10))  # micro-blink
                else:
                    length = int(self.fps * random.uniform(0.14, 0.22))
                self._blinks.append(_Blink(frame_idx, length))
                self._next_blink_t = now + random.expovariate(1 / 4.5) + 0.8
            self._blinks = [b for b in self._blinks if frame_idx - b.start < b.len + 2]

            if self.mode == "procedural":
                self._procedural_gaze(now)
            elif self.mode == "camera":
                self._camera_gaze(now)

            blink = max((b.openness(frame_idx) for b in self._blinks), default=0.0)
            return self._gaze.copy(), _clampf(blink, 0.0, 1.0)

    # ---- mode internals ----------------------------------------------------
    def _procedural_gaze(self, now):
        # saccade: new target every 0.3-1.5 s, Gaussian around centre
        # [NYX-EYES v1.7.0] amplitude up ~40% per Legion: more alive feel
        if now >= self._next_saccade_t:
            ang = random.uniform(0, 2 * math.pi)
            r = abs(random.gauss(0, 0.30))
            self._gaze_target = np.array(
                [math.cos(ang) * r, math.sin(ang) * r * 0.7], np.float32)
            self._next_saccade_t = now + random.uniform(0.3, 1.5)
        # long fixation: slow wander so she never looks welded
        if now - self._stare_t > 2.5:
            self._gaze_target = self._gaze_target + np.array(
                [random.uniform(-0.045, 0.045), random.uniform(-0.03, 0.03)], np.float32)
            self._stare_t = now
        self._gaze = self._gaze + (self._gaze_target - self._gaze) * 0.35

    def _camera_gaze(self, now):
        stale = (now - self._last_face_t) > 3.0
        if stale:
            self._procedural_gaze(now)       # graceful fallback
            return
        # follow the viewer's head offset, inverted so she "looks at" them,
        # smoothed hard (no jitter), clamped to anatomical range
        # [NYX-EYES v1.7.0] gain & clamps up so follow-through is clearly visible
        desired = -self._viewer * 1.9
        desired[0] = _clampf(desired[0], -0.75, 0.75)
        desired[1] = _clampf(desired[1], -0.55, 0.55)
        self._gaze = self._gaze + (desired - self._gaze) * 0.12

    # ---- camera ------------------------------------------------------------
    def _open_own_source(self):
        # [NYX-EYES r14] The C615 allows ONE opener: ride the photo-booth's
        # shared MJPEG stream when the booth is up; only then open the
        # device directly (video0 first, MJPG, verified reads — video1 is
        # the metadata node: opens but never yields frames).
        if VisionService._booth_alive():
            self._cam_src = "booth"
            self._camera = None
            logger.info("[nyx-eyes] follow-me using shared photo-booth stream")
            return True
        for dev in (0, 1):
            c = cv2.VideoCapture(dev)
            if not c.isOpened():
                c.release()
                continue
            c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            if any(c.read()[0] for _ in range(3)):
                self._cam_src = "direct"
                self._camera = c
                return True
            c.release()
        return False

    def _start_camera(self):
        try:
            from mediapipe.tasks import python as mtp
            from mediapipe.tasks.python import vision as mptv
            cands = (glob.glob(os.path.expanduser(
                "~/legionprojects/*/checkpoints/**/face_landmarker.task"), recursive=True)
                + glob.glob("/usr/share/mediapipe/face_landmarker.task"))
            if not cands:
                raise RuntimeError("face_landmarker.task model not found")
            opts = mptv.FaceLandmarkerOptions(
                base_options=mtp.BaseOptions(model_asset_path=cands[0]),
                running_mode=mptv.RunningMode.VIDEO, num_faces=1,
                output_face_blendshapes=True,
                min_face_detection_confidence=0.5)
            self._mp_face = mptv.FaceLandmarker.create_from_options(opts)
            # [NYX-VISION v1.8.0] If VisionService is active on this session,
            # reuse its decoded frame stream instead of opening a second reader.
            if self._frame_provider is not None and self._frame_provider() is not None:
                self._cam_src = "shared"
                self._camera = None
                logger.info("[nyx-eyes] follow-me sharing VisionService camera stream")
            elif not self._open_own_source():
                logger.warning("[nyx-eyes] webcam not available — staying in procedural behaviour")
                try:
                    self._mp_face.close()
                except Exception:
                    pass
                self._mp_face = None
                return
            self._cam_stop.clear()
            self._cam_thread = threading.Thread(target=self._cam_loop, daemon=True)
            self._cam_thread.start()
            logger.info("[nyx-eyes] camera gaze-tracking ON")
        except Exception as e:
            logger.warning(f"[nyx-eyes] camera init failed ({e}) — procedural fallback")
            if self._mp_face is not None:
                try:
                    self._mp_face.close()
                except Exception:
                    pass
            self._camera = None
            self._cam_src = None
            self._mp_face = None

    def _stop_camera(self):
        self._cam_stop.set()
        if self._cam_thread:
            self._cam_thread.join(timeout=2)
            self._cam_thread = None
        if self._camera is not None:
            try:
                self._camera.release()
            except Exception:
                pass
            self._camera = None
        if self._mp_face is not None:
            try:
                self._mp_face.close()
            except Exception:
                pass
            self._mp_face = None

    def _cam_loop(self):
        # Head pose proxy from FaceLandmarker (VIDEO mode): nose tip vs eye
        # centre geometry in normalised coords. Frames come from the shared
        # booth stream or the direct device ([NYX-EYES r14]).
        NOSE, LE, RE = 1, 33, 263
        t0 = time.monotonic()
        last_ts = -1

        def consume(frame):
            nonlocal last_ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(last_ts + 1, int((time.monotonic() - t0) * 1000))
            last_ts = ts_ms
            res = self._mp_face.detect_for_video(mp_img, ts_ms)
            if res.face_landmarks:
                lm = res.face_landmarks[0]
                ex = (lm[LE].x + lm[RE].x) / 2
                ey = (lm[LE].y + lm[RE].y) / 2
                yaw = (lm[NOSE].x - ex) * 4.0
                pitch = (lm[NOSE].y - ey) * 5.0
                with self.lock:
                    self._viewer = np.array(
                        [_clampf(yaw, -1, 1), _clampf(-pitch, -1, 1)], np.float32)
                    self._last_face_t = time.time()

        last_shared_t = 0.0
        def _consume_jpeg(jpeg):
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                consume(frame)

        try:
            while not self._cam_stop.is_set():
                # [NYX-VISION v1.8.0] Always prefer VisionService's shared frame
                # cache when active so only one camera/MJPEG reader runs.
                shared = self._frame_provider() if self._frame_provider is not None else None
                if shared is not None:
                    if self._camera is not None:
                        try:
                            self._camera.release()
                        except Exception:
                            pass
                        self._camera = None
                    self._cam_src = "shared"
                    jpeg, ts = shared
                    if jpeg is not None and ts != last_shared_t:
                        last_shared_t = ts
                        try:
                            _consume_jpeg(jpeg)
                        except Exception as e:
                            logger.debug("[nyx-eyes] shared frame step skipped: %s", e)
                    self._cam_stop.wait(0.05)
                    continue

                if self._cam_src == "shared" or (self._cam_src == "direct" and self._camera is None):
                    if not self._open_own_source():
                        self._cam_stop.wait(1.0)
                        continue

                if self._cam_src == "booth":
                    for jpeg in _iter_mjpeg(VisionService.BOOTH_URL, self._cam_stop):
                        if self._frame_provider is not None and self._frame_provider() is not None:
                            self._cam_src = "shared"
                            break
                        if jpeg is None:      # [NYX-VISION r15] drop notice, not a frame
                            continue
                        try:
                            _consume_jpeg(jpeg)
                        except Exception as e:
                            logger.debug("[nyx-eyes] camera loop step skipped: %s", e)
                else:
                    try:
                        ok, frame = self._camera.read()
                        if ok:
                            consume(frame)
                        else:
                            self._cam_stop.wait(0.1)
                    except Exception as e:
                        logger.debug("[nyx-eyes] camera loop step skipped: %s", e)
                    self._cam_stop.wait(0.05)
        except Exception as e:
            logger.debug("[nyx-eyes] camera loop ended: %s", e)

    def status(self) -> dict:
        with self.lock:
            last_t = self._last_face_t
        age = round(time.time() - last_t, 2) if last_t > 0 else None
        return {
            "mode": self.mode,
            "source": self._cam_src if self.mode == "camera" else None,
            "last_face_age_s": age,
        }

    def close(self):
        self._stop_camera()


# ---------------------------------------------------------------------------
#  MuseTalk renderer: paint eyes onto the source frame before paste-back
# ---------------------------------------------------------------------------
class MuseEyeRenderer:
    """Pre-baked eye landmarks (MediaPipe on full avatar frames) + per-frame
    eyelid-shift blink and iris-shift saccades on frame_list_cycle copies."""

    def __init__(self, frames_bgr, brain):
        self.brain = brain
        self.landmarks = self._bake(frames_bgr)
        self.n = len(frames_bgr)
        self._mask_cache = {}   # [NYX-EYES v1.8.1] feathered iris-patch alphas

    @staticmethod
    def _bake(frames_bgr):
        """Extract eye landmark indices per frame ONCE via FaceLandmarker (IMAGE mode)."""
        from mediapipe.tasks import python as mtp
        from mediapipe.tasks.python import vision as mptv
        UPPER_L, LOWER_L = (33, 160, 158, 133, 153, 144), (33, 153, 144, 145, 159, 160)
        UPPER_R, LOWER_R = (362, 385, 387, 263, 373, 380), (362, 373, 380, 374, 386, 387)
        IRIS_L, IRIS_R = (468, 469, 470, 471, 472), (473, 474, 475, 476, 477)
        EYE_L, EYE_R = (33, 133), (362, 263)
        groups = dict(ul=UPPER_L, ll=LOWER_L, ur=UPPER_R, lr=LOWER_R,
                      il=IRIS_L, ir=IRIS_R, el=EYE_L, er=EYE_R)
        cands = (glob.glob(os.path.expanduser(
            "~/legionprojects/*/checkpoints/**/face_landmarker.task"), recursive=True)
            + glob.glob("/usr/share/mediapipe/face_landmarker.task"))
        if not cands:
            logger.warning("[nyx-eyes] face_landmarker.task not found — eyes stay source-faithful")
            return [None] * len(frames_bgr)
        landmarker = mptv.FaceLandmarker.create_from_options(mptv.FaceLandmarkerOptions(
            base_options=mtp.BaseOptions(model_asset_path=cands[0]),
            running_mode=mptv.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.4))
        out = []
        try:
            for img in frames_bgr:
                h, w = img.shape[:2]
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                res = landmarker.detect(mp_img)
                if not res.face_landmarks:
                    out.append(None)
                    continue
                lm = res.face_landmarks[0]
                if len(lm) < 478:
                    out.append(None)
                    continue
                pt = lambda i: np.array([lm[i].x * w, lm[i].y * h], np.float32)
                g = {k: np.array([pt(i) for i in v], np.float32) for k, v in groups.items()}
                # [NYX-EYES v1.7.0] bake centres: iris centroid + eye aperture centre
                # per eye, so _gaze can re-centre a drifted iris (Legion: right eye
                # sat right of left at rest) and drive both eyes conjugately.
                g["il_c"] = g["il"].mean(0)
                g["ir_c"] = g["ir"].mean(0)
                g["el_c"] = (g["el"][0] + g["el"][1]) / 2.0
                g["er_c"] = (g["er"][0] + g["er"][1]) / 2.0
                g["span"] = float((np.linalg.norm(g["el"][0] - g["el"][1])
                                   + np.linalg.norm(g["er"][0] - g["er"][1])) / 2.0)
                out.append(g)
        finally:
            landmarker.close()
        baked = sum(1 for x in out if x)
        logger.info("[nyx-eyes] MuseEyeRenderer baked eye landmarks: %d/%d frames", baked, len(frames_bgr))
        return out

    def render(self, frame, frame_idx):
        lm = self.landmarks[frame_idx % self.n]
        if lm is None:
            return frame
        gaze, blink = self.brain.state(frame_idx)
        out = frame
        gmag = float(np.hypot(*gaze))
        # [NYX-EYES v1.8.5] ORDER: gaze FIRST, blink second. (a) _blink paints
        # lid colour IN-PLACE over the frame; if _gaze ran second, its iris/bg
        # cache could be built from an already-closed eye and poisoned forever
        # (reviewer r17). (b) during a blink the lids paint over the moved
        # iris, which is exactly right anyway.
        if gmag > 0.06:
            out = self._gaze(out, lm, gaze, max(gmag, 1e-6), frame_idx)
        if blink > 0.08:
            out = self._blink(out, lm, blink)
        # [NYX-EYES v1.8.4] REST MEANS REST: at gmag<=0.06 the portrait's own
        # eyes go to air bit-identical (Legion: "the still picture has the
        # best eyes"). Warp runs only for genuine saccades / follow-me.
        return out

    @staticmethod
    def _shifted(a, b, s):
        # a is upper lid, b is lower lid: close upper lid DOWN toward lower as s: 0 -> 1
        return a + (b - a) * s

    def _blink(self, img, lm, blink):
        for up, low in (("ul", "ll"), ("ur", "lr")):
            upper, lower = lm[up], lm[low]
            fiss_l, fiss_r = upper[:, 1].min(), upper[:, 1].max()
            y0 = int(max(0, fiss_l - 2))
            y1 = int(min(img.shape[0], lower[:, 1].max() + 2))
            x0 = int(max(0, min(upper[:, 0].min(), lower[:, 0].min())))
            x1 = int(min(img.shape[1], max(upper[:, 0].max(), lower[:, 0].max())))
            if y1 - y0 < 3 or x1 - x0 < 4:
                continue
            # Lid colour: sample a thin strip of REAL eyelid skin sitting just
            # above the upper lash line (below the brow), taking the per-channel
            # MEDIAN of the lightest pixels so lashes/hair never contaminate it.
            strip_h = max(2, int(0.18 * (fiss_r - fiss_l)))
            s_top = max(0, int(fiss_l) - strip_h - 1)
            s_bot = max(s_top + 1, int(fiss_l) - 1)
            strip = img[s_top:s_bot, x0:x1].reshape(-1, 3)
            if strip.size == 0:
                continue
            lum = strip.sum(1)
            light = strip[lum >= np.percentile(lum, 55)]          # drop dark lash/hair px
            skin = np.median(light, axis=0) if light.size else np.median(strip, axis=0)
            # Paint every row from the lash line down to the shifted lid edge:
            # a real closed eye is bare lid skin all the way to the lash line.
            lid_edge_y = int(self._shifted(upper, lower, min(1.0, blink * 1.15))[:, 1].mean())
            lid_edge_y = max(int(fiss_l) + 2, min(lid_edge_y, y1))
            band = img[y0:lid_edge_y, x0:x1].astype(np.float32)
            a = min(1.0, blink + 0.25)
            img[y0:lid_edge_y, x0:x1] = np.clip(band * (1 - a) + skin * a, 0, 255).astype(np.uint8)
            # subtle lid crease where the lid margin meets the lower lashes
            crease_y = min(img.shape[0] - 1, lid_edge_y)
            cv2.line(img, (x0 + 2, crease_y), (x1 - 2, crease_y),
                     (int(skin[0] * 0.72), int(skin[1] * 0.72), int(skin[2] * 0.72)),
                     1, cv2.LINE_AA)
        return img

    def _gaze(self, img, lm, gaze, mag, frame_idx=-1):
        # [NYX-EYES v1.8.3] ONLY the iris+pupil disc travels; amplitude kept
        # gentle (0.12*span at mag 0.5) — natural gaze is small.
        amp = min(mag / 0.5, 1.0) * 0.12 * lm["span"]
        ux = float(gaze[0]) / max(mag, 1e-6)
        uy = float(gaze[1]) / max(mag, 1e-6) * 0.6
        lim = 0.25 * lm["span"]
        for grp, ic_key, ec_key in (("il", "il_c", "el_c"), ("ir", "ir_c", "er_c")):
            pts = lm[grp]
            ic = lm.get(ic_key)
            if ic is None:
                ic = pts.mean(0)
            # [NYX-EYES v1.8.5] shift RELATIVE TO THE PORTRAIT'S OWN iris
            # (r17: adding the ec-ic re-centre the instant gmag crossed 0.06
            # made the iris JUMP — that snap was the "second set of eyes").
            dx, dy = ux * amp, uy * amp
            dx = _clampf(dx, -lim, lim)
            dy = _clampf(dy, -lim, lim)
            if grp == "il":
                up_pts, low_pts = lm["ul"], lm["ll"]
            else:
                up_pts, low_pts = lm["ur"], lm["lr"]
            pts_all = np.vstack([up_pts, low_pts])
            pad = int(lim) + 8
            x0 = max(0, int(pts_all[:, 0].min()) - pad); y0 = max(0, int(pts_all[:, 1].min()) - pad)
            x1 = min(img.shape[1], int(pts_all[:, 0].max()) + pad + 1)
            y1 = min(img.shape[0], int(pts_all[:, 1].max()) + pad + 1)
            seg = img[y0:y1, x0:x1]
            if seg.size == 0 or y1 - y0 < 6 or x1 - x0 < 6:
                continue
            H, W = y1 - y0, x1 - x0
            # [NYX-EYES v1.8.6] Geometric iris disc from MediaPipe's 5 iris
            # landmarks (468-472 / 473-477) instead of luma/chroma thresholding
            # (r18: thresholds always miss mid-tone iris ring pixels and the
            # limbal dark, and catchlights break connectedComponents — whatever
            # the mask misses is NEVER erased from bg, leaving the static iris
            # painted under the moved one = literal "two irises in one eye").
            # Now the ENTIRE iris circle (incl. limbal ring) is erased with
            # clean sclera sampled strictly OUTSIDE the disc (70th pct — lashes
            # never darken it; no post-blur that drags lash pixels back), and
            # the whole real iris disc travels as one unit. ap no longer
            # over-erodes the iris rim; everything cached per frame_idx.
            rk = ("geo", grp, frame_idx)
            got = self._mask_cache.get(rk)
            if got is None:
                poly = np.vstack([up_pts, low_pts[::-1]]).astype(np.int32) - np.int32([x0, y0])
                ap_raw = np.zeros((H, W), np.float32)
                cv2.fillPoly(ap_raw, [poly], 1.0)
                ap = cv2.GaussianBlur(cv2.erode(ap_raw, np.ones((2, 2), np.uint8)),
                                      (0, 0), 0.9)[..., None]
                ox, oy = float(pts[0][0]) - x0, float(pts[0][1]) - y0
                if len(pts) >= 5:
                    iris_r = float(np.mean(np.linalg.norm(pts[1:] - pts[0], axis=1)))
                else:
                    iris_r = 0.24 * float(pts_all[:, 0].max() - pts_all[:, 0].min())
                iris_r = max(2.5, iris_r)
                yy0, xx0 = np.mgrid[0:H, 0:W].astype(np.float32)
                rr = np.sqrt((xx0 - ox) ** 2 + (yy0 - oy) ** 2)
                # [NYX-EYES v1.8.6b] MediaPipe's 5-point ring tracks the INNER
                # iris and under-measures a painted coloured iris — a fixed
                # +2.5px erase still left the old ring as a crescent (audit
                # r18.1). RADIAL SCAN from the landmark radius out to 45% of
                # the fissure: keep expanding while the annulus is still dark
                # or chromatically far from sclera — geometric disc, MEASURED
                # extent.
                gray_w = cv2.cvtColor(seg, cv2.COLOR_BGR2GRAY).astype(np.float32)
                inap = gray_w[ap_raw > 0.5]
                sclera = np.percentile(inap, 65) if inap.size else 180.0
                litp = (ap_raw > 0.5) & (gray_w > 0.8 * sclera)
                scl_med = (np.median(seg[litp], axis=0) if litp.sum() >= 4
                           else np.array([200., 205., 210.], np.float32))
                fiss_w = float(pts_all[:, 0].max() - pts_all[:, 0].min())
                rmax = 0.45 * fiss_w
                r_scan = iris_r
                for rad in np.arange(max(2.0, iris_r - 1.0), rmax, 0.5):
                    ann = (rr >= rad) & (rr < rad + 0.5)
                    if ann.sum() == 0:
                        break
                    ring = seg[ann].astype(np.float32)
                    dark_frac = float((gray_w[ann] < 0.78 * sclera).mean())
                    chrom_frac = float((np.sqrt(((ring - scl_med) ** 2).sum(1))
                                        > 0.55 * sclera).mean())
                    if dark_frac > 0.45 or chrom_frac > 0.45:
                        r_scan = rad
                    elif rad > r_scan + 2.5 and rad > iris_r + 4.0:
                        break
                iris_r = min(max(iris_r, r_scan + 1.0), rmax)
                # Tight feathered iris disc to MOVE (intersected with the RAW
                # aperture so the full iris reaches the real lid margin, never
                # clipped by an eroded mask).
                move_r = iris_r + 0.8
                iris_m = np.clip((move_r + 0.75 - rr) / 1.5, 0.0, 1.0) * ap_raw
                # Erase disc: measured iris extent + margin, and the FILL is
                # each row's OWN sclera interpolated horizontally from the
                # bright sclera just left/right of the disc (row-by-row) —
                # preserves the eye's natural vertical shading; a flat median
                # fill reads as a painted patch (audit r18.1).
                erase_r = iris_r + 1.5
                erase_a = (np.clip((erase_r + 1.0 - rr) / 2.0, 0.0, 1.0) * ap_raw)[..., None]
                fill = seg.astype(np.float32)
                y0d = int(max(0, oy - erase_r - 2)); y1d = int(min(H, oy + erase_r + 3))
                for yy in range(y0d, y1d):
                    span = np.where(erase_a[yy, :, 0] > 0.5)[0]
                    if span.size == 0:
                        continue
                    lx, rx = int(span.min()), int(span.max())
                    cl = cr = None
                    # Sides must be CHROMATICALLY sclera (luma alone accepts
                    # the pink caruncle and corner skin → beige "painted" fill)
                    def _ok_sclera(xt):
                        if not (0 <= xt < W and ap_raw[yy, xt] > 0.5):
                            return False
                        if gray_w[yy, xt] <= 0.70 * sclera:
                            return False
                        c = seg[yy, xt].astype(np.float32)
                        return float(np.sqrt(((c - scl_med) ** 2).sum())) < 0.35 * sclera
                    for xt in range(lx - 1, max(-1, lx - 18), -1):
                        if _ok_sclera(xt):
                            cl = seg[yy, max(0, xt - 1):xt + 2].reshape(-1, 3).mean(0)
                            break
                    for xt in range(rx + 1, min(W, rx + 18)):
                        if _ok_sclera(xt):
                            cr = seg[yy, xt - 1:min(W, xt + 2)].reshape(-1, 3).mean(0)
                            break
                    if cl is None and cr is None:
                        cl = cr = scl_med
                    elif cl is None:
                        cl = cr
                    elif cr is None:
                        cr = cl
                    ramp = np.linspace(0.0, 1.0, rx - lx + 1)[:, None]
                    fill[yy, lx:rx + 1] = np.outer(1 - ramp[:, 0], cl) + np.outer(ramp[:, 0], cr)
                bg = seg.astype(np.float32) * (1.0 - erase_a) + fill * erase_a
                got = (ap, iris_m.astype(np.float32), bg.astype(np.float32))
                self._mask_cache[rk] = got
            ap, iris_m, bg = got
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            warped = cv2.warpAffine(seg, M, (W, H), borderMode=cv2.BORDER_REFLECT_101)
            mn = cv2.warpAffine(iris_m, M, (W, H))[..., None]
            eye_layer = warped.astype(np.float32) * mn + bg * (1.0 - mn)
            img[y0:y1, x0:x1] = np.clip(eye_layer * ap
                                        + seg.astype(np.float32) * (1.0 - ap), 0, 255).astype(np.uint8)
        return img


# ---------------------------------------------------------------------------
#  Ditto glue: procedural/camera → per-frame ctrl_info
# ---------------------------------------------------------------------------
class DittoEyeController:
    """Feeds gaze-follow + soft head sway into Ditto via overall_ctrl_info
    (delta_yaw/delta_pitch), refreshed from the EyeBrain every ~100 ms.
    Ditto already blinks and moves its own eyes; we make them *follow you*."""

    REFRESH_S = 0.1

    def __init__(self, sdk, brain, frame_idx_fn):
        self.sdk = sdk
        self.brain = brain
        self.frame_idx_fn = frame_idx_fn
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                gaze, _blink = self.brain.state(self.frame_idx_fn())
                ctrl = self.sdk.motion_stitch.overall_ctrl_info
                ctrl["delta_yaw"] = -float(gaze[0]) * 10.0     # deg: soft head turn
                ctrl["delta_pitch"] = 1 + float(gaze[1]) * 6.0  # base 1 + gaze pitch
            except Exception as e:
                logger.debug("[nyx-eyes] ditto ctrl update skipped: %s", e)
            time.sleep(self.REFRESH_S)

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None


# ---------------------------------------------------------------------------
#  [NYX-VISION v1.7.0] room feed for the AGI brain
# ---------------------------------------------------------------------------
class VisionService:
    """[NYX-VISION v1.7.0] Room feed for the AGI brain.

    The Logitech C615 on this box allows only ONE opener on /dev/video0, and
    the photo-booth service (port 8788) already owns a shared CameraManager
    with an MJPEG fan-out. So: prefer consuming that stream over HTTP (zero
    camera contention, booth reaper handles lifecycle); fall back to opening
    the device directly (MJPEG, verified reads) only when the booth is down.
    Keeps the latest complete JPEG so chat requests attach a frame <1 s old."""

    BOOTH_URL = "http://127.0.0.1:8788/api/stream/0"
    BOOTH_PROBE_S = 2.0
    MAX_AGE_S = 15.0

    def __init__(self, width: int = 1280, height: int = 720):
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._t = 0.0
        self._cap = None
        self._w, self._h = width, height
        self._mode = "booth" if self._booth_alive() else "direct"
        if self._mode == "direct":
            self._cap = self._open_direct(width, height)   # raises if no real camera
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="nyx-vision")
        self._thread.start()
        logger.info("[nyx-vision] room feed ON (source: %s)", self._mode)

    @staticmethod
    def _booth_alive() -> bool:
        try:
            import urllib.request
            with urllib.request.urlopen(
                    VisionService.BOOTH_URL.replace("/api/stream/0", "/api/cameras"),
                    timeout=VisionService.BOOTH_PROBE_S) as r:
                return r.status == 200
        except Exception:
            return False

    def _open_direct(self, width, height):
        # video0 FIRST (capture node). video1 is the C615 metadata node:
        # isOpened() succeeds but reads never return — never trust it first.
        for dev in (0, 1):
            cap = cv2.VideoCapture(dev)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok = any(cap.read()[0] for _ in range(3))     # verify real frames
            if ok:
                return cap
            cap.release()
        raise RuntimeError("no webcam available for vision")

    def _store(self, jpeg: bytes):
        first = self._jpeg is None
        with self._lock:
            self._jpeg = jpeg
            self._t = time.time()
        if first:
            logger.info("[nyx-vision] first room frame cached (%d KB)", len(jpeg) // 1024)

    def _loop(self):
        # [NYX-VISION r14] outer loop so a dead booth can demote to direct and
        # a revived booth can pull direct mode back onto the shared feed.
        while not self._stop.is_set():
            if self._mode == "booth":
                self._loop_http()
            else:
                self._loop_direct()

    def _loop_http(self):
        for jpeg in _iter_mjpeg(self.BOOTH_URL, self._stop):
            if self._stop.is_set():
                return
            if jpeg is None:
                # [NYX-VISION r15] stream drop notice: _iter_mjpeg retries
                # forever, so the demotion decision lives HERE — if no fresh
                # frame for 30 s, take the camera directly while the booth
                # stays down.
                if time.time() - self._t > 30:
                    try:
                        self._cap = self._open_direct(self._w, self._h)
                        self._mode = "direct"
                        logger.info("[nyx-vision] booth lost — demoted to direct camera")
                        return
                    except Exception:
                        pass      # no free camera either — keep waiting on the booth
                continue
            self._store(jpeg)

    def _loop_direct(self):
        # [NYX-VISION r15/v1.8.0] booth re-probe on its OWN clock starting now,
        # so we don't fire an extra probe immediately after demoting.
        last_probe = time.time()
        while not self._stop.is_set():
            try:
                ok, frame = self._cap.read()
                if ok:
                    ok2, b = cv2.imencode(".jpg", frame,
                                          [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok2:
                        self._store(b.tobytes())
            except Exception as e:
                logger.debug("[nyx-vision] grab skipped: %s", e)
            # hop back onto the shared feed when the booth comes up, so we
            # stop hogging the single-opener C615.
            now = time.time()
            if now - last_probe > 10.0:
                last_probe = now
                if self._booth_alive():
                    logger.info("[nyx-vision] booth is back — switching to shared feed")
                    try:
                        self._cap.release()
                    except Exception:
                        pass
                    self._cap = None
                    self._mode = "booth"
                    return
            self._stop.wait(0.5)

    def latest_jpeg(self) -> tuple:
        """Return (jpeg_bytes_or_None, timestamp) for shared consumers."""
        with self._lock:
            return self._jpeg, self._t

    def jpeg_bytes(self) -> Optional[bytes]:
        """Most recent fresh room frame as raw JPEG bytes, or None if stale/absent."""
        with self._lock:
            if self._jpeg is None or (time.time() - self._t) > self.MAX_AGE_S:
                return None
            return self._jpeg

    def jpeg_b64(self) -> Optional[str]:
        """Most recent room frame as base64 JPEG, or None if stale/absent."""
        import base64 as _b64
        raw = self.jpeg_bytes()
        if raw is None:
            return None
        return _b64.b64encode(raw).decode("ascii")

    def status(self) -> dict:
        with self._lock:
            has_frame = self._jpeg is not None
            t = self._t
            mode = self._mode
        age = round(time.time() - t, 2) if has_frame and t > 0 else None
        return {
            "on": True,
            "source": mode,
            "frame_age_s": age,
            "stale": (age is None) or (age > self.MAX_AGE_S),
        }

    @classmethod
    def snapshot_once(cls, width: int = 1280, height: int = 720, timeout_s: float = 4.0) -> Optional[bytes]:
        """[NYX-VISION v1.8.0] Grab a single JPEG frame (booth stream first,
        then direct camera fallback) without leaving Vision running."""
        if cls._booth_alive():
            stop = threading.Event()
            deadline = time.time() + timeout_s
            try:
                for jpeg in _iter_mjpeg(cls.BOOTH_URL, stop):
                    if jpeg is not None:
                        return jpeg
                    if time.time() >= deadline:
                        break
            finally:
                stop.set()
        for dev in (0, 1):
            cap = cv2.VideoCapture(dev)
            if not cap.isOpened():
                cap.release()
                continue
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                for _ in range(3):
                    ok, frame = cap.read()
                    if ok:
                        ok2, b = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                        if ok2:
                            return b.tobytes()
            finally:
                cap.release()
        return None

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=4)
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        logger.info("[nyx-vision] room feed OFF")
