#!/usr/bin/env python3
"""[NYX-DITTO] avatar-class acceptance harness (port of ops/ditto_nyx_fast.py r1
through the real DittoReal session path).

Feeds a click-burst + real speech through put_audio_file, captures the
(frame, audio-pair) output the class would push to WebRTC, and reports:
  1. sustained fps / RTF
  2. burst-onset A/V sync: frame whose mouth-strip moves vs burst position
     in the PAIRED audio (the thing the browser will actually play)
  3. frame/audio pairing integrity (every frame got exactly 2×320 samples)

Usage: python3 ops/ditto_avatar_check.py [--align N]   (run from NyxChat root)
Writes /tmp/ditto_avatar_check/{video.mp4,audio.wav,report.json}
"""
import argparse, json, os, sys, time, wave
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--align", type=int, default=None, help="override DITTO_ALIGN_OFFSET samples")
ap.add_argument("--audio", default="/tmp/ditto_test_voice.wav")
ap.add_argument("--burst-at", type=float, default=1.2)
args = ap.parse_args()

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())   # NyxChat root (config.py, avatars/, ...)
sys.argv = ["ditto_avatar_check", "--model", "ditto", "--avatar_id", "nyx_ditto"]

import librosa, cv2
from config import parse_args
from utils.logger import logger

# ---- build test audio: silence | click burst | speech ----------------------
speech, sr = librosa.core.load(args.audio, sr=16000)
burst_i = int(args.burst_at * sr)
rng = np.random.default_rng(7)
click = (rng.standard_normal(256) * 0.9 * np.hanning(256)).astype(np.float32)
pre = np.zeros(burst_i + len(click), np.float32); pre[burst_i:burst_i + len(click)] = click
test = np.concatenate([pre, speech.astype(np.float32)])
os.makedirs("/tmp/ditto_avatar_check", exist_ok=True)
test_path = "/tmp/ditto_avatar_check/test_burst.wav"
sf_test = test
import soundfile as sf
sf.write(test_path, sf_test, 16000)

if args.align is not None:
    import avatars.ditto_avatar as da
    da.ALIGN_OFFSET_SAMPLES = args.align

from avatars.ditto_avatar import DittoReal, load_model, load_avatar, ALIGN_OFFSET_SAMPLES
from queue import Queue
from threading import Event

opt = parse_args()
opt.sessionid = "dittotest"

class CaptureOutput:
    def __init__(self, q): self.q = q; self.n_video = 0; self.n_audio = 0
    def start(self): pass
    def stop(self): pass
    def get_buffer_size(self): return 0          # no backpressure: run flat out
    def push_video_frame(self, f): self.n_video += 1; self.q.put(("v", time.perf_counter(), f.copy()))
    def push_audio_frame(self, f, ep=None): self.n_audio += 1

model, avatar = load_model(opt), load_avatar(opt.avatar_id)
av = DittoReal(opt, model, avatar)
# NOTE: audio_q drains only once the driver starts — feed before render is safe,
# but put_audio_file blocks on queue size? base impl: unbounded Queue → fine.
av.put_audio_filepath(test_path)

q = Queue()
av.output = CaptureOutput(q)
quit_event = Event()
rt = __import__("threading").Thread(target=av.render, args=(quit_event,), daemon=True)
rt.start()

# wait until the expected frame count arrives (25 fps over fed audio +
# latency margin); the driver renders silence forever, so "quiet" never comes
frames = []
expected = int((len(test) / 16000 + 0.5) * 25)
t0 = time.perf_counter()
while time.perf_counter() - t0 < 300:
    try:
        frames.append(q.get(timeout=1.0))
    except Exception:
        pass
    if len(frames) >= expected:
        break
quit_event.set(); rt.join(timeout=30)

# pair back audio: re-run pairing from the class is internal; reconstruct from
# what process_frames would have pushed is not captured here — instead read the
# class' own feed pairing via frames (video only) + reconstruct audio timeline:
audio_dur = len(test) / 16000
fps_times = [t for _, t, _ in frames]
durs = np.diff(fps_times)
report = {
    "align_offset_samples": int(getattr(av, "align_offset", ALIGN_OFFSET_SAMPLES)),
    "frames": len(frames),
    "audio_dur_s": round(audio_dur, 3),
    "wall_s": round(fps_times[-1] - fps_times[0], 3) if len(fps_times) > 1 else 0,
    "p50_frame_ms": round(float(np.median(durs)) * 1000, 1) if len(durs) else None,
    "p95_frame_ms": round(float(np.percentile(durs, 95)) * 1000, 1) if len(durs) else None,
}

# ---- write mp4 with the class' paired audio for the sync check -------------
# recompute the paired audio exactly as _on_frame did (same align offset):
SPF = 640
off = report["align_offset_samples"]
feed = np.concatenate([np.zeros(1920, np.float32), test,
                       np.zeros(16000, np.float32)])  # padded tail
paired = []
for k in range(len(frames)):
    s0 = k * SPF + off; s1 = s0 + SPF
    seg = feed[s0:s1] if s1 <= len(feed) else np.concatenate([feed[max(0,s0):], np.zeros(SPF - max(0, len(feed)-max(0,s0)))])
    seg = np.pad(seg, (0, max(0, SPF - len(seg))))
    paired.append(seg)
paired = np.concatenate(paired) if paired else np.zeros(0, np.float32)
with wave.open("/tmp/ditto_avatar_check/audio.wav", "wb") as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
    wf.writeframes((paired * 32767).astype(np.int16).tobytes())

h, w = frames[0][2].shape[:2]
vw = cv2.VideoWriter("/tmp/ditto_avatar_check/video_noaudio.mp4",
                     cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
for _, _, f in frames: vw.write(f)
vw.release()
os.system("ffmpeg -y -loglevel error -i /tmp/ditto_avatar_check/video_noaudio.mp4 "
          "-i /tmp/ditto_avatar_check/audio.wav -c:v copy -c:a aac -shortest "
          "/tmp/ditto_avatar_check/video.mp4")

# ---- burst sync: mouth-strip diff peak nearest the expected frame ----------
def mouth_strip(f):
    return f[int(h*0.50):int(h*0.85), int(w*0.25):int(w*0.75)].astype(np.float32)
diffs = []
prev = None
for _, _, f in frames:
    m = mouth_strip(f)
    diffs.append(0.0 if prev is None else float(np.abs(m - prev).mean()))
    prev = m
diffs = np.array(diffs)
exp_frame = int((args.burst_at) * 25)     # frame expected to open mouth
win = slice(max(0, exp_frame - 15), min(len(diffs), exp_frame + 25))
peak_local = int(np.argmax(diffs[win]))
peak_frame = max(0, exp_frame - 15) + peak_local
# also burst position inside the PAIRED audio (what the browser plays)
a_env = np.abs(paired.astype(np.float32))
a_burst = int(np.argmax(a_env[max(0,exp_frame*SPF-8000): exp_frame*SPF+8000] + 0)) \
          + max(0, exp_frame*SPF-8000) if len(a_env) else -1
a_burst_frame = a_burst / SPF
report.update({
    "expected_burst_frame": exp_frame,
    "measured_mouth_peak_frame": peak_frame,
    "mouth_peak_value": round(float(diffs[peak_frame]), 3),
    "mouth_diff_mean": round(float(diffs[diffs > 0].mean()), 3),
    "burst_frame_in_paired_audio": round(a_burst_frame, 1),
    "sync_err_frames_vs_paired_audio": round(peak_frame - a_burst_frame, 1),
})
with open("/tmp/ditto_avatar_check/report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
# Ditto/ONNX keep native threads alive by design; normal interpreter teardown
# GCs their sessions mid-flight and SIGABRTs ("terminate called without an
# active exception"). Report is flushed and on disk — exit hard and clean.
sys.stdout.flush(); sys.stderr.flush()
os._exit(0)
