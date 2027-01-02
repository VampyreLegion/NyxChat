# [NYX-MOTION r2] 2027-01-01 — LOCKED camera by default (Legion: the sway made
# the picture "float"; house style = nyx_mt's zero-drift locked frames).
# NYX_MOTION_AMP=1.0 restores the r1 organic sway. Input: /tmp/nyx_crop.png.
import cv2, math, subprocess, os

SRC = "/tmp/nyx_crop.png"
OUT = "/tmp/nyx_motion.mp4"
FPS = 25
DUR = 13.0          # loop period T (s) — all motion periods divide this
N = int(FPS * DUR)
AMP = float(os.environ.get("NYX_MOTION_AMP", "0"))   # 0 = locked-off camera

img = cv2.imread(SRC)
h, w = img.shape[:2]
cx, cy = w / 2, h / 2

def frame_at(t):
    p = 2 * math.pi * t / DUR
    # breathing zoom (one full cycle per loop)
    zoom = 1.02 + AMP * 0.018 * math.sin(p)
    # slow gaze-pan + two small nod harmonics for organic sway
    dx = w * AMP * (0.008 * math.sin(p + 0.7) + 0.0025 * math.sin(2 * p + 1.9))
    dy = h * AMP * (0.003 * math.sin(p + 2.2) + 0.0035 * math.sin(3 * p))
    rot = AMP * (1.15 * math.sin(p + 0.4) + 0.35 * math.sin(2 * p + 2.8))   # degrees
    M = cv2.getRotationMatrix2D((cx, cy), rot, zoom)   # already centres rot+zoom on (cx,cy)
    M[0, 2] += dx                                      # pan only — review r1: extra terms undid centring
    M[1, 2] += dy
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REFLECT)

vw = cv2.VideoWriter("/tmp/nyx_motion_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
for i in range(N):
    vw.write(frame_at(i / FPS))
vw.release()

subprocess.run(["ffmpeg", "-y", "-i", "/tmp/nyx_motion_raw.mp4",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", OUT],
               check=True, capture_output=True)
r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0", OUT],
                   capture_output=True, text=True)
print("motion loop:", r.stdout.replace("\n", " "))
