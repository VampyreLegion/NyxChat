import sys, subprocess
sys.path.insert(0, "/home/legion/legionprojects/LiveTalking")
import torch, cv2, numpy as np
from avatars.wav2lip.face_detection import FaceAlignment, LandmarksType

SRC = "/media/Nyx_storage/ComfyUIOutput/nyx_avatar_face_00001_.png"
align = FaceAlignment(LandmarksType._2D, flip_input=False, device="cpu")
img = cv2.imread(SRC)
res = align.get_detections_for_batch(np.array([img]))
x1, y1, x2, y2 = res[0]
print("face bbox:", x1, y1, x2, y2)
h, w = img.shape[:2]
cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
size = int(max(x2 - x1, y2 - y1) * 3.4)
size = min(size - size % 2, min(h, w))  # stay inside the canvas
sx = min(max(cx - size / 2, 0), w - size)
sy = min(max(cy - size / 2, 0), h - size)
crop = img[int(sy):int(sy) + size, int(sx):int(sx) + size]
crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LANCZOS4)
cv2.imwrite("/tmp/nyx_crop.png", crop)
print("crop saved 512x512 at", int(sx), int(sy), size)
subprocess.run(["ffmpeg", "-y", "-loop", "1", "-framerate", "25", "-i", "/tmp/nyx_crop.png",
                "-t", "13.04", "-pix_fmt", "yuv420p", "/tmp/nyx_face.mp4"],
               check=True, capture_output=True)
r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0",
                    "/tmp/nyx_face.mp4"], capture_output=True, text=True)
print("video:", r.stdout.replace("\n", " "))
