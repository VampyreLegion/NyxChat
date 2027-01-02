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
            # [NYX-EYES v1.8.9] r21: same (None, 0.0) trap here too — claiming
            # "shared" on Vision's empty pre-first-frame tuple logged a
            # misleading line and skipped opening our own source for one tick.
            _sh = self._frame_provider() if self._frame_provider is not None else None
            if (_sh is not None and _sh[0] is not None
                    and (time.time() - float(_sh[1])) < 3.0):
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
                # [NYX-EYES v1.8.8] r20: combine WHERE the viewer sits in front
                # of the webcam (screen position) with head rotation — nose
                # offset alone stayed ~0 when Legion leaned left/right facing
                # the camera, so Follow Me never tracked.
                pos_x = (ex - 0.5) * 2.8
                pos_y = (ey - 0.45) * 2.2
                yaw = pos_x + (lm[NOSE].x - ex) * 2.2
                # [v1.8.9] r21: a neutral face puts the nose tip ~0.08 BELOW the
                # eye line — without this baseline every viewer got a permanent
                # downcast stare. Subtract the neutral offset before gain.
                pitch = pos_y + ((lm[NOSE].y - ey) - 0.08) * 2.5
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
                # [NYX-EYES v1.8.8] r20: latest_jpeg() returns (None, 0.0)
                # BEFORE its first frame — a truthy tuple that used to claim the
                # camera and starve _cam_loop forever. Shared counts only when
                # it carries a JPEG AND is <3 s fresh; else fall through and
                # read our own source (reopen handled below).
                shared_ok = (shared is not None and shared[0] is not None
                             and (time.time() - float(shared[1])) < 3.0)
                if shared_ok:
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
                    self._booth_t0 = time.time()   # [v1.8.20] silence watchdog start
                    for jpeg in _iter_mjpeg(VisionService.BOOTH_URL, self._cam_stop):
                        _sh = self._frame_provider() if self._frame_provider is not None else None
                        # [NYX-EYES v1.8.8] same (None, 0.0) trap as the outer
                        # loop: only hand over when Vision truly carries a
                        # FRESH JPEG, never the empty pre-first-frame tuple.
                        if (_sh is not None and _sh[0] is not None
                                and (time.time() - float(_sh[1])) < 3.0):
                            self._cam_src = "shared"
                            break
                        if jpeg is None:      # [NYX-VISION r15] drop notice, not a frame
                            # [NYX-VISION v1.8.20] booth claimed but frame-silent:
                            # demote follow-me to a direct open after 6 s.
                            if time.time() - _booth_t0 > 6:
                                logger.info("[nyx-eyes] booth silent — demoting follow-me to direct")
                                self._cam_src = "shared"   # forces _open_own_source next loop
                                break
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
        # [NYX-EYES v1.8.8] r20: the old 6-pt tuples MIXED upper and lower lid
        # points (153/144 are lower-lid indices that sat inside UPPER_L etc.),
        # so vstack+reverse built a SELF-INTERSECTING polygon; even-odd
        # fillPoly punched a hole straight through the middle of every eye
        # aperture — the "white crack through the iris" in every build since
        # v1.8.2. These are MediaPipe's true 9-pt upper/lower chains.
        UPPER_L, LOWER_L = (33, 246, 161, 160, 159, 158, 157, 173, 133), (33, 7, 163, 144, 145, 153, 154, 155, 133)
        UPPER_R, LOWER_R = (362, 398, 384, 385, 386, 387, 388, 466, 263), (362, 382, 381, 380, 374, 373, 390, 249, 263)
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
        # [NYX-EYES v1.8.8] r20: CONTOUR-MASKED lid drop replaces the old
        # flat-coloured RECTANGLE across the whole bbox (which painted a brown
        # bar over corners, lashes and tear duct — Legion's screenshots).
        # Now: the real upper-lid skin is remapped column-by-column down to
        # the interpolated lid margin, masked to the almond with feathered
        # edges, and a curved tapered lash arc follows the closed margin.
        h, w = img.shape[:2]
        s = min(1.0, blink)
        a = min(1.0, blink + 0.15)
        for up, low in (("ul", "ll"), ("ur", "lr")):
            upper, lower = lm[up].astype(np.float32), lm[low].astype(np.float32)
            cur = self._shifted(upper, lower, s)          # live lash margin
            poly = np.vstack([upper, cur[-2:0:-1]]).astype(np.int32)
            x0 = int(max(0, poly[:, 0].min() - 1)); x1 = int(min(w, poly[:, 0].max() + 2))
            y0 = int(max(0, poly[:, 1].min() - 10)); y1 = int(min(h, poly[:, 1].max() + 2))
            if x1 - x0 < 4 or y1 - y0 < 3:
                continue
            W_, H_ = x1 - x0, y1 - y0
            mask = np.zeros((H_, W_), np.float32)
            cv2.fillPoly(mask, [poly - np.int32([x0, y0])], 1.0)
            mask = cv2.GaussianBlur(mask, (0, 0), 0.8)
            xs_ = np.arange(x0, x1, dtype=np.float32)
            o_u = np.argsort(upper[:, 0]); o_c = np.argsort(cur[:, 0])
            marg_y = np.interp(xs_, upper[o_u, 0], upper[o_u, 1])
            cur_y = np.interp(xs_, cur[o_c, 0], cur[o_c, 1])
            drop = np.maximum(cur_y - marg_y, 0.0)
            if float(drop.max()) < 1.0:
                continue
            # darkest px just above the resting margin = lash colour for the arc
            sy0 = max(0, int(marg_y.min()) - 4)
            dark = img[sy0:int(marg_y.max()) + 1, x0:x1].reshape(-1, 3)
            lums = dark.sum(1)
            lash_col = (np.median(dark[lums <= np.percentile(lums, 18)], axis=0)
                        if lums.size else np.array([60., 50., 55.]))
            layer = img[y0:y1, x0:x1].copy()
            for i in np.where(drop >= 1.0)[0]:
                uy = int(round(marg_y[i] - y0)); cy = int(round(cur_y[i] - y0))
                uy = max(1, min(uy, H_ - 1)); cy = max(uy + 1, min(cy, H_ - 1))
                kh = max(2, int(round(0.55 * (cy - uy))))
                dst = np.arange(uy, cy + 1)
                frac = (dst - uy) / max(cy - uy, 1)
                src = np.clip((uy - kh) + frac * kh, max(0, uy - kh - 8), uy).astype(int)
                layer[dst, i] = img[y0 + src, x0 + i]
            m = mask[..., None] * a
            img[y0:y1, x0:x1] = np.clip(
                img[y0:y1, x0:x1] * (1 - m) + layer * m, 0, 255).astype(np.uint8)
            if blink > 0.25:
                # arc stops at the real eye corners (r21: was bleeding 1-2 px
                # of flat line past the canthi since xs_ spans the padded box)
                m_arc = (xs_ >= float(poly[:, 0].min())) & (xs_ <= float(poly[:, 0].max()))
                arc = np.stack([xs_[m_arc], np.minimum(cur_y[m_arc], h - 1)], 1).astype(np.int32)
                lcol = tuple(int(c) for c in (lash_col * 0.85).tolist())
                cv2.polylines(img, [arc], False, lcol, 1, cv2.LINE_AA)
        return img

    def _gaze(self, img, lm, gaze, mag, frame_idx=-1):
        # [NYX-EYES v1.8.7] Subtle HORIZONTAL-ONLY iris glance (r19 reviewer,
        # authored after Legion's live screenshots of v1.8.6 artifacts).
        # v1.8.6's radial scan annuli were UNMASKED, so every ring above/below
        # the iris hit dark lashes and inflated iris_r to ~0.45*fiss_w (the
        # whole eye) — the giant disc dragged a second black lash band onto the
        # iris ("two eyelids") and the giant erase wiped the naturally shadowed
        # eye corners into a bright wedge. Now:
        #  - Trust MediaPipe's 5-point iris radius, hard-capped <= 0.27*fiss_w.
        #  - VERTICALLY ERODED source mask so lash pixels can never enter the
        #    shifted eyeball layer.
        #  - Horizontal-only (dy = 0), gentle 0.08*span, clamped inside the
        #    opening — the upper lid can never be pulled over the iris.
        #  - Tight erase disc filled with SHADED per-row sclera (median, not
        #    70th pct; samples strictly inside the opening, outside the rim).
        amp = min(mag / 0.5, 1.0) * 0.08 * lm["span"]
        amp_v = min(mag / 0.5, 1.0) * 0.05 * lm["span"]   # [v1.8.8] modest vertical
        ux = float(gaze[0]) / max(mag, 1e-6)
        uy = float(gaze[1]) / max(mag, 1e-6)
        raw_dx = ux * amp
        raw_dy = uy * amp_v
        for grp, ic_key, ec_key in (("il", "il_c", "el_c"), ("ir", "ir_c", "er_c")):
            pts = lm[grp]
            if grp == "il":
                up_pts, low_pts = lm["ul"], lm["ll"]
            else:
                up_pts, low_pts = lm["ur"], lm["lr"]
            pts_all = np.vstack([up_pts, low_pts])
            fiss_w = float(pts_all[:, 0].max() - pts_all[:, 0].min())
            lim = max(1.5, min(0.14 * lm["span"], 0.22 * fiss_w))
            lim_y = 0.06 * lm["span"]                     # [v1.8.8] tighter vertical
            dx = _clampf(raw_dx, -lim, lim)
            dy = _clampf(raw_dy, -lim_y, lim_y)
            if abs(dx) < 0.25 and abs(dy) < 0.25:
                continue
            pad = int(lim) + 6
            x0 = max(0, int(pts_all[:, 0].min()) - pad); y0 = max(0, int(pts_all[:, 1].min()) - pad)
            x1 = min(img.shape[1], int(pts_all[:, 0].max()) + pad + 1)
            y1 = min(img.shape[0], int(pts_all[:, 1].max()) + pad + 1)
            seg = img[y0:y1, x0:x1]
            if seg.size == 0 or y1 - y0 < 6 or x1 - x0 < 6:
                continue
            H, W = y1 - y0, x1 - x0
            rk = ("geo7", grp, frame_idx)
            got = self._mask_cache.get(rk)
            if got is None:
                poly = np.vstack([up_pts, low_pts[-2:0:-1]]).astype(np.int32) - np.int32([x0, y0])
                ap_raw = np.zeros((H, W), np.float32)
                cv2.fillPoly(ap_raw, [poly], 1.0)
                # Composite mask stays cleanly inside lids (lashes untouched).
                ap_in = cv2.erode(ap_raw, np.ones((2, 2), np.uint8))
                ap = cv2.GaussianBlur(ap_in, (0, 0), 0.8)[..., None]
                # [v1.8.8] r20 rim-halo fix: the moving disc used an extra
                # VERTICALLY eroded mask while the erase used ap_in, so at the
                # top/bottom rim the old iris got erased but the new one was
                # masked out — pale halo. With the CORRECT almond contour both
                # masks share ap_in; lashes are outside the lid margin anyway.

                ox, oy = float(pts[0][0]) - x0, float(pts[0][1]) - y0
                if len(pts) >= 5:
                    iris_r = float(np.mean(np.linalg.norm(pts[1:] - pts[0], axis=1)))
                else:
                    iris_r = 0.22 * fiss_w
                # Tight cap: no oversized discs wiping shadowed corners.
                iris_r = max(2.5, min(iris_r + 0.5, 0.27 * fiss_w))
                yy0, xx0 = np.mgrid[0:H, 0:W].astype(np.float32)
                rr = np.sqrt((xx0 - ox) ** 2 + (yy0 - oy) ** 2)

                # Moving iris disc (soft ~1.4px edge, clipped away from lashes).
                move_r = iris_r + 0.4
                iris_m = np.clip((move_r + 0.7 - rr) / 1.4, 0.0, 1.0) * ap_in

                # Tight erase disc covering the real iris + limbal ring only.
                erase_r = iris_r + 1.4
                erase_a = (np.clip((erase_r + 0.8 - rr) / 1.6, 0.0, 1.0) * ap_in)[..., None]

                gray_w = cv2.cvtColor(seg, cv2.COLOR_BGR2GRAY).astype(np.float32)
                scl_cand = (ap_in > 0.5) & (rr > erase_r + 0.5)
                if scl_cand.sum() >= 6:
                    # Median (not 70th pct) preserves natural SHADED sclera tone.
                    scl_med = np.median(seg[scl_cand].astype(np.float32), axis=0)
                    scl_luma = float(np.median(gray_w[scl_cand]))
                else:
                    scl_luma = float(np.median(gray_w[ap_in > 0.5])) if (ap_in > 0.5).any() else 170.0
                    scl_med = np.array([scl_luma, scl_luma, scl_luma], np.float32)

                fill = seg.astype(np.float32)
                y0d = int(max(0, oy - erase_r - 2)); y1d = int(min(H, oy + erase_r + 3))
                for yy in range(y0d, y1d):
                    span = np.where(erase_a[yy, :, 0] > 0.05)[0]
                    if span.size == 0:
                        continue
                    lx, rx = int(span.min()), int(span.max())
                    def _ok_sclera(xt):
                        if not (0 <= xt < W and ap_in[yy, xt] > 0.5):
                            return False
                        if float(rr[yy, xt]) <= erase_r + 0.5:
                            return False
                        if gray_w[yy, xt] < 0.45 * scl_luma:
                            return False
                        c = seg[yy, xt].astype(np.float32)
                        return float(np.sqrt(((c - scl_med) ** 2).sum())) < max(65.0, 0.45 * scl_luma)
                    cl = cr = None
                    for xt in range(lx - 1, max(-1, lx - 12), -1):
                        if _ok_sclera(xt):
                            cl = seg[yy, xt].astype(np.float32)
                            break
                    for xt in range(rx + 1, min(W, rx + 12)):
                        if _ok_sclera(xt):
                            cr = seg[yy, xt].astype(np.float32)
                            break
                    if cl is None and cr is None:
                        cl = cr = scl_med
                    elif cl is None:
                        cl = 0.7 * cr + 0.3 * scl_med
                    elif cr is None:
                        cr = 0.7 * cl + 0.3 * scl_med
                    ramp = np.linspace(0.0, 1.0, rx - lx + 1, dtype=np.float32)
                    fill[yy, lx:rx + 1] = np.outer(1.0 - ramp, cl) + np.outer(ramp, cr)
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
            import json as _json
            import urllib.request
            with urllib.request.urlopen(
                    VisionService.BOOTH_URL.replace("/api/stream/0", "/api/cameras"),
                    timeout=VisionService.BOOTH_PROBE_S) as r:
                if r.status != 200:
                    return False
                # [NYX-VISION v1.8.20] strict probe: a flapping/zombie listener that
                # answers anything non-JSON used to lure consumers into a frameless
                # booth path (Legion's "no camera plugged in" toasts at 05:05/05:11).
                body = _json.loads(r.read(4096).decode("utf-8", "replace"))
                cams = body.get("cameras", body) if isinstance(body, dict) else body
                return bool(cams)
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
                if time.time() - self._t > 6:   # [v1.8.20] was 30s — too slow for a zombie booth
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


# ---------------------------------------------------------------------------
#  Process-wide single camera feed  [NYX-VISION v1.8.20]
#  The C615 allows exactly ONE opener; overlapping sessions and the
#  vision+follow-me pair used to fight each other for /dev/video0 (EBUSY ->
#  "webcam not available" and "no camera plugged in" toasts while the camera
#  sat plugged in fine). Refcount one VisionService per process; every
#  consumer rides it, and the device is freed only when the last consumer
#  leaves.
# ---------------------------------------------------------------------------
_VISION: Optional["VisionService"] = None
_VISION_REFS = 0
_VISION_LOCK = threading.Lock()


def acquire_vision(width: int = 1280, height: int = 720) -> "VisionService":
    """Return the process-wide room feed, starting it if nobody holds it."""
    global _VISION, _VISION_REFS
    with _VISION_LOCK:
        if _VISION is None:
            _VISION = VisionService(width, height)
        _VISION_REFS += 1
        return _VISION


def release_vision(svc: Optional["VisionService"]) -> None:
    """Drop one reference; closes the feed when the last consumer leaves."""
    global _VISION, _VISION_REFS
    if svc is None:
        return
    with _VISION_LOCK:
        if svc is not _VISION:          # a private feed (e.g. created while the
            try:                        # global one died) — close it directly.
                svc.close()
            except Exception:
                pass
            return
        _VISION_REFS -= 1
        if _VISION_REFS <= 0:
            _VISION_REFS = 0
            try:
                svc.close()
            except Exception:
                pass
            _VISION = None
