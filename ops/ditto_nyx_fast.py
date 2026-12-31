import sys, os, time, math, pickle
os.chdir("/home/legion/legionprojects/ditto-talkinghead")
sys.path.insert(0, "/home/legion/legionprojects/ditto-talkinghead")
import numpy as np, torch, librosa
from stream_pipeline_online import StreamSDK
from core.utils.tensorrt_utils import TRTWrapper
from core.models.modules import WarpingNetwork

CK = "./checkpoints"
FAST_CFG = f"{CK}/ditto_cfg/v0.4_hubert_cfg_nyx_fast.pkl"

# ---- fast decode: FP8 engine, setup hoisted, buffers cached ----
class FastDecode:
    def __init__(self):
        self.model = TRTWrapper(f"{CK}/ditto_trt_nyx/decoder_fp8.engine")
        self.ready = False
    def __call__(self, f_3d):
        feat = (f_3d.detach().float().cpu().numpy() if torch.is_tensor(f_3d) else np.asarray(f_3d)).astype(np.float32)
        if not self.ready:
            self.model.setup({"feature": np.ascontiguousarray(feat)})
            self.ready = True
        else:
            np.copyto(self.model.buffer["feature"][0], feat)
        self.model.infer()
        pred = self.model.buffer["output"][0]
        return np.transpose(pred[0], [1, 2, 0]).clip(0, 1) * 255

# ---- fast warp: torch fp16 native 5D grid_sample ----
class FastWarp:
    def __init__(self):
        self.net = WarpingNetwork(); self.net.load_model(f"{CK}/ditto_pytorch/models/warp_network.pth").to("cuda").eval().requires_grad_(False)
    def __call__(self, f_s, x_s, x_d):
        dev = "cuda"
        t = lambda v: torch.as_tensor(v, device=dev, dtype=torch.float32)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            return self.net(t(f_s), t(x_s), t(x_d))

# ---- cfg: hybrid, decoder → fp8 engine ----
cfg = pickle.load(open(f"{CK}/ditto_cfg/v0.4_hubert_cfg_nyx_hybrid.pkl", "rb"))
cfg["base_cfg"]["decoder_cfg"] = {"model_path": "decoder_fp8.engine", "device": "cuda"}
pickle.dump(cfg, open(FAST_CFG, "wb"))

frame_times = []
audio, sr = librosa.core.load("/tmp/ditto_test_voice.wav", sr=16000)
num_f = math.ceil(len(audio) / 16000 * 25)

SDK = StreamSDK(FAST_CFG, f"{CK}/ditto_trt_nyx")
SDK.warp_f3d = FastWarp()
SDK.decode_f3d = FastDecode()

_orig_writer = SDK.__dict__.get("writer", None)  # created inside setup
t0 = None
def instrument():
    global t0
    orig = SDK.writer
    def stamped(rgb, fmt="rgb"):
        frame_times.append(time.perf_counter())
        return orig(rgb, fmt=fmt)
    SDK.writer = stamped

setup_kwargs = dict(online_mode=True, sampling_timesteps=12, smo_k_s=25, smo_k_d=7,
                    overall_ctrl_info={"delta_pitch": 1}, template_n_frames=1)
SDK.setup("/tmp/nyx_portrait.png", "/tmp/nyx-fast-stream.mp4", **setup_kwargs)
instrument()
t0 = time.perf_counter()
SDK.setup_Nd(N_d=num_f, fade_in=5, fade_out=5)

chunksize = (3, 5, 2)
audio = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), audio], 0)
split_len = int(sum(chunksize) * 0.04 * 16000) + 80
chunk_costs = []
for i in range(0, len(audio), chunksize[1] * 640):
    c = audio[i:i + split_len]
    if len(c) < split_len: c = np.pad(c, (0, split_len - len(c)), mode="constant")
    tc = time.perf_counter(); SDK.run_chunk(c, chunksize); chunk_costs.append(time.perf_counter() - tc)

tc = time.perf_counter(); SDK.close(); close_t = time.perf_counter() - tc
wall = time.perf_counter() - t0
audio_dur = len(audio) / 16000
ft = np.diff(frame_times)
print(f"\n=== NYX FAST STREAM: {len(frame_times)} frames / {audio_dur:.2f}s audio / wall {wall:.2f}s → RTF {wall/audio_dur:.2f}")
print(f"first frame latency: {frame_times[0]-t0:.3f}s")
if len(ft): print(f"frame interval p50 {np.median(ft)*1000:.1f}ms p95 {np.percentile(ft,95)*1000:.1f}ms max {ft.max()*1000:.1f}ms")
print(f"close(flush) {close_t:.2f}s — run_chunk put costs max {max(chunk_costs)*1000:.0f}ms (queue backpressure)")
