#!/usr/bin/env python3
"""[NYX-FRAMING v1.6.1] Compute Nuance/Nuplex-style bust framing for an avatar.

Target look: head-and-shoulders portrait in an 11:10 viewport (Nuplex native
704x640). Constraints, in priority order:
  1. the whole head stays visible (crown margin preserved)
  2. the chin sits inside the frame, as close to ~84% down as possible
  3. no empty gaps at the edges (window stays inside the source frame)
  4. zoom in as far as those allow (k >= 1.0)

The result is pure display geometry — the engines keep rendering their native
square frames; the browser applies it as a CSS crop (wrapper aspect-ratio +
absolute-positioned video with --fr-k/--fr-x/--fr-y variables).

Writes data/avatars/<avatar_id>/framing.json:
  {"aspect": "11 / 10", "k": 1.07, "y_pct": 5.1, "x_pct": 3.9, "chin_pct": 0.86}
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

ASPECT = "11 / 10"
A = 1.1          # viewport aspect W/H (Nuplex native 704x640)


def first_frame(avatar_dir):
    for pat in ("full_imgs/*", "*.png", "*.jpg", "*.jpeg"):
        files = sorted(glob.glob(os.path.join(avatar_dir, pat)))
        if files:
            return files[0]
    return None


def detect_face(img):
    import mediapipe as mp
    from mediapipe.tasks import python as mtp
    from mediapipe.tasks.python import vision as mptv
    cand = (glob.glob(os.path.join(os.path.expanduser("~"),
                                   "legionprojects/*/checkpoints/**/face_landmarker.task"),
                      recursive=True)
            + glob.glob("/usr/share/mediapipe/face_landmarker.task"))
    if not cand:
        raise RuntimeError("face_landmarker.task not found")
    lfm = mptv.FaceLandmarker.create_from_options(mptv.FaceLandmarkerOptions(
        base_options=mtp.BaseOptions(model_asset_path=cand[0]),
        running_mode=mptv.RunningMode.IMAGE, num_faces=1))
    try:
        res = lfm.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    finally:
        lfm.close()
    if not res.face_landmarks:
        return None
    return res.face_landmarks[0]


def framing_for(img, chin_target=0.84):
    """Return portrait-framing dict for a BGR frame containing a face, or None."""
    h, w = img.shape[:2]
    lm = detect_face(img)
    if lm is None:
        return None
    def pt(i):
        return np.array([lm[i].x * w, lm[i].y * h])
    eye_y = (pt(33)[1] + pt(263)[1]) / 2
    chin_y = pt(152)[1]
    nose_x = pt(1)[0]
    head_h = 1.05 * (chin_y - eye_y)
    crown_y = max(0.0, eye_y - 0.95 * head_h)

    # Cover for a square-ish source into a wider-than-tall viewport is
    # width-limited: at zoom k the window is (w/k) wide x (w/(k*A)) tall.
    # Evaluate every zoom level; keep the feasible one whose chin lands
    # closest to the composition target (prefer less zoom on ties).
    best = None
    for k in (1.0, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12):
        win_h = w / (k * A)
        if win_h > h:                                   # wider source than 1:1
            k = w / (A * h)
            win_h = w / (k * A)
        t_lo = max(0.0, chin_y - 0.97 * win_h)          # chin must stay inside
        t_hi = min(h - win_h, crown_y + 0.05 * win_h)   # crown margin preserved
        if t_lo > t_hi:
            continue
        t = float(np.clip(chin_y - chin_target * win_h, t_lo, t_hi))
        chin_pct = (chin_y - t) / win_h
        score = abs(chin_pct - chin_target)
        if best is None or score < best[0] - 1e-9:
            cx = float(np.clip(nose_x, (w / k) / 2, w - (w / k) / 2) / w)
            # window left edge as fraction of source (= fraction of the video element)
            left_frac = cx - 1.0 / (2.0 * k)
            best = (score, {"aspect": ASPECT,
                            "ar": A,
                            "k": round(float(k), 4),
                            "y_pct": round(100.0 * t / h, 3),
                            "x_pct": round(100.0 * left_frac, 3),
                            "chin_pct": round(float(chin_pct), 3),
                            "source": "auto"})
    return best[1] if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("avatar_id")
    ap.add_argument("--preview", action="store_true",
                    help="write /tmp/framing_preview_<id>.png of the effective crop")
    args = ap.parse_args()
    sys.path.insert(0, REPO)
    from utils.safety import validate_safe_id
    avatar_id = validate_safe_id(args.avatar_id, "avatar_id")
    d = os.path.join(REPO, "data", "avatars", avatar_id)
    ff = first_frame(d)
    if ff is None:
        sys.exit(f"no source frames found under {d}")
    img = cv2.imread(ff)
    fr = framing_for(img)
    if fr is None:
        sys.exit("no feasible portrait framing (or no face detected)")
    out = os.path.join(d, "framing.json")
    with open(out, "w") as f:
        json.dump(fr, f, indent=2)
    print("wrote", out)
    print(json.dumps(fr, indent=2))
    if args.preview:
        h, w = img.shape[:2]
        k = fr["k"]
        win_w, win_h = w / k, (w / k) / A
        x = int(fr["x_pct"] / 100.0 * w)
        y = int(fr["y_pct"] / 100.0 * h)
        prev = img[y:y + int(win_h), max(0, x):max(0, x) + int(win_w)]
        p = f"/tmp/framing_preview_{args.avatar_id}.png"
        cv2.imwrite(p, prev)
        print("preview:", p, prev.shape)


if __name__ == "__main__":
    main()
