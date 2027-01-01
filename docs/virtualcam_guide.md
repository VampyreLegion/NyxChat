# Virtual camera — complete guide

## Quick start

### 1. start the service

```bash
python app.py --transport virtualcam --model wav2lip --avatar_id wav2lip256_avatar1
```

**OBS Studio**: add a video capture device → OBS Virtual Camera

requires downloading and launching OBS Studio

### 2. open the control page

Open in a browser: **http://localhost:8010/virtualcam.html**

### 3. Controlavatar

- enter text and click "Send Text" to make the avatar speak
- click"Interrupt playback"stopcurrentspeaking
- or the shortcuts: `Ctrl+Enter` to send, `Escape` to interrupt

### 4. Use in other applications

- **Zoom/Teams**: selectcamera"OBS Virtual Camera"
- In WeChat Meeting, use the new virtual camera as follows:

![1782554830929](image/virtualcam_guide/1782554830929.png)

---

## Overview

### Key features

✅ Headless rendering — no browser page required
✅ Automatic audio device — auto-detects the system default speakers
✅ Colour fix — BGR converted to RGB automatically
✅ Web control panel — complete HTTP API and page controls
✅ Live monitoring — speaking status and device info shown in real time

### Run modes

| Mode       | Command                      | Notes                                |
| ---------- | -------------------------- | ----------------------------------- |
| virtual camera | `--transport virtualcam` | headless run, streaming to OBS Virtual Camera |
| WebRTC     | `--transport webrtc`     | classic mode, accessed from a browser |

---


## Usage guide

### OBS Studio installation and configuration

#### How OBS and pyvirtualcam relate

- **OBS Studio**: provides the virtual-camera device driver
- **pyvirtualcam**: Python library that pushes the video stream to the virtual camera
- **Zoom/Teams/WeChat Meeting**: read video from the virtual camera

**Workflow**: OBS creates the device → pyvirtualcam streams → other apps read it

#### installsteps

1. **Download and install OBS Studio**

   - official site: https://obsproject.com/
2. **On first use, launch OBS Studio once**

   - launch OBS Studio (first time)
   - this activates the virtual-camera device
   - close OBS (the device is registered with the system)
3. **Verify the virtual camera is registered**

   ```python
   import pyvirtualcam

   try:
       cam = pyvirtualcam.Camera(width=640, height=480, fps=30)
       print(f"succeeds: {cam.device}")  # expected output: OBS Virtual Camera
       cam.close()
   except Exception as e:
       print(f"fails: {e}")
   ```

**Important**:

- ✅ on first use OBS must be launched once
- ✅ After that OBS need not be opened — the device stays available
- ✅ the device survives a system reboot

### Prerequisites

```bash
# install OBS Studio, then the Python dependencies
pip install pyvirtualcam pyaudio
```

### Basic usage

#### Automatic audio device (recommended)

```bash
python app.py --transport virtualcam --model wav2lip --avatar_id wav2lip256_avatar1
```

#### Manually specifying the audio device

```bash
# 1. listaudiodevice list
python list_audio_devices.py

# 2. usespecifydevice index
python app.py --transport virtualcam --audio_output_device 25
```

#### use YAML config

```yaml
# config.yaml
transport: virtualcam
model: wav2lip
avatar_id: wav2lip256_avatar1
audio_output_device: 25  # optional
```

```bash
python app.py  # auto-loads config.yaml
```

---

## ControlpageFunction

Open: **http://localhost:8010/virtualcam.html**

### Feature modules

| Module             | Function                                        |
| ------------------ | ------------------------------------------- |
| **status display** | live speaking status, virtual-camera info, audio-device info  |
| **Speech output** | text entry, send text, interrupt playback, quick phrases      |
| **run config** | read-only view of current runtime params (Avatar, TTS, voice etc.) |
| **History** | keeps the last 20 sends; click to replay            |

### Keyboard shortcuts

| Shortcut       | Action       |
| ---------------- | -------- |
| `Ctrl + Enter` | sendtext |
| `Escape`       | Interrupt playback |

### HTTP API

```bash
# sendtext
curl -X POST http://localhost:8010/human \
  -H "Content-Type: application/json" \
  -d '{"sessionid":"0","type":"echo","text":"hello"}'

# Interrupt speech
curl -X POST http://localhost:8010/interrupt_talk \
  -H "Content-Type: application/json" \
  -d '{"sessionid":"0"}'

# Querystatus
curl -X POST http://localhost:8010/is_speaking \
  -H "Content-Type: application/json" \
  -d '{"sessionid":"0"}'

# get the full config
curl http://localhost:8010/api/virtualcam/status
```

---

## audiodeviceconfig

### listdevice list

```bash
python list_audio_devices.py
```

outputexample:

```
[Output Devices]:

Device Index: 5
  Name: Speakers (2- Realtek(R) Audio)
  Output Channels: 2

Device Index: 25
  Name: Speakers (2- Realtek(R) Audio)
  Host API: Windows WASAPI
```

### Device selection advice

1. **Prefer WASAPI devices** (indices usually 22-27) — low latency
2. **DirectSound devices** (indices usually 15-21) — better compatibility
3. **Leave blank to use the system default** — auto-selects, least hassle

---

## Common issues

### Q1: no audio

**Troubleshooting steps**:

1. check the startup log:

   ```
   [VirtualCam Audio] Using default output device: Speakers (index 25)
   ```
2. Check whether the device index is an output device:

   ```bash
   python list_audio_devices.py
   ```
3. Manually specify the audio device:

   ```bash
   python app.py --transport virtualcam --audio_output_device 25
   ```
4. verify TTS works (the log shows `doubao tts Time to first chunk`)

### Q2: videolooks blue

**Fixed**: the code converts BGR → RGB automatically

### Q3: RuntimeError: virtual camera output could not be started

**Cause**: the virtual-camera device is not registered or not activated

**fixsteps**:

1. Confirm OBS Studio is installed: https://obsproject.com/
2. **On first use, launch OBS Studio once**
   - open OBS Studio
   - close OBS (the device is activated)
3. Verify the device is registered:
   ```python
   import pyvirtualcam
   cam = pyvirtualcam.Camera(width=640, height=480, fps=30)
   print(cam.device)  # expected output: OBS Virtual Camera
   ```
4. After that OBS need not be opened — the device stays available

### Q4: ModuleNotFoundError: No module named 'pyaudio'

```bash
pip install pyaudio
# or
pip install pipwin && pipwin install pyaudio
```

### Q5: ModuleNotFoundError: No module named 'pyvirtualcam'

```bash
pip install pyvirtualcam
```

### Q6: How do I confirm the virtual camera works?

1. check the startup log:

   ```
   VirtualCam output started: OBS Virtual Camera with resolution 1280x720
   ```
2. OBS verify in:

   - add a "video capture device"
   - select"OBS Virtual Camera"
   - you should see the avatar video
3. sendtest:

   ```bash
   curl -X POST http://localhost:8010/human -H "Content-Type: application/json" -d '{"sessionid":"0","type":"echo","text":"test"}'
   ```

### Q7: Audio latency is high

**Optimisation**:

1. use WASAPI device (low latency)
2. Close other audio applications
3. check CPU usage

---

## Architecture

### Render flow

```
app.py
  └─> create Session 0
      └─> render() thread
          └─> inference() produces frames
              └─> process_frames() pushframes
                  └─> virtualcam.py
                      ├─> video: BGR→RGB → pyvirtualcam
                      └─> audio: PyAudio → Speakers
```

### API endpoint

| endpoint                       | method | Function         |
| -------------------------- | ---- | ------------ |
| `/human`                 | POST | sendtext     |
| `/interrupt_talk`        | POST | Interrupt speech     |
| `/is_speaking`           | POST | Queryspeakingstatus |

### Key files

| file                        | Purpose             |
| --------------------------- | ---------------- |
| `config.py`               | CLI argument definitions   |
| `app.py`                  | startup logic         |
| `base_avatar.py`          | render thread         |
| `streamout/virtualcam.py` | virtual-camera output   |
| `web/virtualcam.html`     | Web Controlpage     |
| `list_audio_devices.py`   | audio device listing tool |

---

## Summary

The virtual camera feature is fully implemented and supports:

✅ **Core features** — automatic audio detection, colour fixes, headless rendering
✅ **Ease of use** — web control panel, HTTP API, interactive controls
✅ **Stability** — dedicated threads, exception handling, resource management

You can now stream the avatar to Zoom, Teams, OBS and similar apps with ease!
