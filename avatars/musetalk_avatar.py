###############################################################################
#  Copyright (C) 2024 LiveTalking@lipku https://github.com/lipku/LiveTalking
#  email: lipku@foxmail.com
# 
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  
#       http://www.apache.org/licenses/LICENSE-2.0
# 
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
###############################################################################
#
#  MuseTalk avatar — ported from musereal.py + museasr.py
#

import math
import torch
import numpy as np

import subprocess
import os
import time
import torch.nn.functional as F
import cv2
import glob
import pickle

import queue
from queue import Queue
from threading import Thread, Event
import torch.multiprocessing as mp

from avatars.musetalk.utils.utils import get_file_type,get_video_fps,datagen
from avatars.musetalk.myutil import get_image_blending
from avatars.musetalk.utils.utils import load_all_model
from avatars.musetalk.whisper.audio2feature import Audio2Feature

from avatars.audio_features.whisper import WhisperASR
import asyncio
from av import AudioFrame, VideoFrame
from avatars.base_avatar import BaseAvatar

from tqdm import tqdm
from utils.logger import logger
from utils.safety import validate_safe_id, resolve_child_path
from utils.image import read_imgs, mirror_index
from utils.device import initialize_device
from registry import register

device = initialize_device()
logger.info('Using {} for inference.'.format(device))

def load_model():
    # load model weights
    vae, unet, pe = load_all_model()
    #device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"))
    timesteps = torch.tensor([0], device=device)
    pe = pe.half().to(device)
    vae.vae = vae.vae.half().to(device)
    unet.model = unet.model.half().to(device)
    # Initialize audio processor and Whisper model
    audio_processor = Audio2Feature(model_path="./models/whisper")
    return vae, unet, pe, timesteps, audio_processor

def load_avatar(avatar_id):
    avatar_id = validate_safe_id(avatar_id, "avatar_id")
    avatar_path = resolve_child_path("./data/avatars", avatar_id)
    full_imgs_path = f"{avatar_path}/full_imgs" 
    coords_path = f"{avatar_path}/coords.pkl"
    latents_out_path= f"{avatar_path}/latents.pt"
    video_out_path = f"{avatar_path}/vid_output/"
    mask_out_path =f"{avatar_path}/mask"
    mask_coords_path =f"{avatar_path}/mask_coords.pkl"
    avatar_info_path = f"{avatar_path}/avator_info.json"

    input_latent_list_cycle = torch.load(latents_out_path, weights_only=True)
    with open(coords_path, 'rb') as f:
        coord_list_cycle = pickle.load(f)
    frame_list_cycle = None
    input_img_list = glob.glob(os.path.join(full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
    input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    frame_list_cycle = read_imgs(input_img_list)
    with open(mask_coords_path, 'rb') as f:
        mask_coords_list_cycle = pickle.load(f)
    input_mask_list = glob.glob(os.path.join(mask_out_path, '*.[jpJP][pnPN]*[gG]'))
    input_mask_list = sorted(input_mask_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    mask_list_cycle = read_imgs(input_mask_list)
    return frame_list_cycle,mask_list_cycle,coord_list_cycle,mask_coords_list_cycle,input_latent_list_cycle

@torch.no_grad()
def warm_up(batch_size,model):
    # warmup function
    print('warmup model...')
    vae, unet, pe, timesteps, audio_processor = model
    whisper_batch = np.ones((batch_size, 50, 384), dtype=np.uint8)
    latent_batch = torch.ones(batch_size, 8, 32, 32).to(unet.device)

    audio_feature_batch = torch.from_numpy(whisper_batch)
    audio_feature_batch = audio_feature_batch.to(device=unet.device, dtype=unet.model.dtype)
    audio_feature_batch = pe(audio_feature_batch)
    latent_batch = latent_batch.to(dtype=unet.model.dtype)
    pred_latents = unet.model(latent_batch,
                              timesteps,
                              encoder_hidden_states=audio_feature_batch).sample
    vae.decode_latents(pred_latents)    

@register("avatar", "musetalk")
class MuseReal(BaseAvatar):
    @torch.no_grad()
    def __init__(self, opt, model, avatar):
        super().__init__(opt)

        #self.fps = opt.fps # 20 ms per frame

        # self.batch_size = opt.batch_size
        # self.idx = 0
        # self.res_frame_queue = mp.Queue(self.batch_size*2)

        self.vae, self.unet, self.pe, self.timesteps, self.audio_processor = model

        self.frame_list_cycle,self.mask_list_cycle,self.coord_list_cycle,self.mask_coords_list_cycle, self.input_latent_list_cycle = avatar

        self.asr = WhisperASR(opt,self,self.audio_processor)
        self.asr.warm_up()
        # [NYX-SYNC v1.7.0] Pre-load the mouth pipeline: one real silent batch
        # through whisper -> pe -> unet -> vae -> paste_back -> eyes at session
        # start, so the FIRST utterance never pays first-call costs (the lips
        # used to be a beat behind on word one, perfect after). Also warms the
        # eye-landmark bake out of the critical path.
        try:
            import time as _t
            _t0 = _t.time()
            silent = np.zeros(16000, np.float32)
            feat = self.audio_processor.audio2feat(silent)
            feats = []
            for i in range(self.batch_size):
                sel, _ = self.asr._get_sliced_feature(
                    feature_array=feat, vid_idx=i + self.asr.stride_left_size // 2,
                    audio_feat_win=[2, 3], feature_idx_multiplier=2)
                feats.append(sel.reshape(-1, 384))
            preds = self.inference_batch(len(self.input_latent_list_cycle) // 2, feats)
            self.paste_back_frame(preds[0], len(self.input_latent_list_cycle) // 2)
            logger.info("[nyx-sync] mouth pipeline primed in %.2fs (first-word sync warm)",
                        _t.time() - _t0)
        except Exception as e:
            logger.warning(f"[nyx-sync] pre-prime skipped: {e}")
    

    @torch.no_grad()
    def inference_batch(self, index, audiofeat_batch):
        # the index are scoped to the current avatar  indices
        # return one batch of inference results (self.batch_size)
        length = len(self.input_latent_list_cycle)
        whisper_batch = np.stack(audiofeat_batch)
        latent_batch = []
        for i in range(self.batch_size):
            idx = mirror_index(length, index + i)
            latent = self.input_latent_list_cycle[idx]
            latent_batch.append(latent)
        latent_batch = torch.cat(latent_batch, dim=0)
        
        audio_feature_batch = torch.from_numpy(whisper_batch)
        audio_feature_batch = audio_feature_batch.to(device=self.unet.device,
                                                        dtype=self.unet.model.dtype)
        audio_feature_batch = self.pe(audio_feature_batch)
        latent_batch = latent_batch.to(device=self.unet.device, dtype=self.unet.model.dtype)

        pred_latents = self.unet.model(latent_batch, 
                                    self.timesteps, 
                                    encoder_hidden_states=audio_feature_batch).sample
        pred = self.vae.decode_latents(pred_latents)
        return pred

    def paste_back_frame(self,pred_frame,idx:int):
        bbox = self.coord_list_cycle[idx]
        ori_frame = self.frame_list_cycle[idx].copy()
        x1, y1, x2, y2 = bbox

        res_frame = cv2.resize(pred_frame.astype(np.uint8),(x2-x1,y2-y1))
        # [NYX-LIPC v2] v1.8.3's whole-crop Reinhard failed (Legion: lips still
        # pink when talking): lips are ~5% of the crop, so SKIN stats dominated
        # the transform. Now: find the RED LIPS in both images (reddish pixels
        # in the lower crop), and remap the generated lip colour to the
        # portrait's lip colour per-channel, feathered, inside the lip region
        # only. The dark red now survives every speaking frame and every
        # idle<->speak transition.
        try:
            tgt = ori_frame[y1:y2, x1:x2].astype(np.float32)
            src = res_frame.astype(np.float32)

            def _lips(im):
                h, w = im.shape[:2]
                low = np.zeros((h, w), bool)
                low[int(h * 0.55):, :] = True
                # [NYX-LIPC v3] v1.8.4's R<190 gate EXCLUDED pink lips
                # entirely — the remap silently never fired on talking frames
                # (Legion: "lips still the same"). Detect lip REDness
                # (R dominates both channels), any brightness.
                return (low & ((im[..., 2] - im[..., 1]) > 30)
                        & ((im[..., 2] - im[..., 0]) > 20) & (im[..., 2] > 110))

            lm_s, lm_t = _lips(src), _lips(tgt)
            if lm_s.sum() >= 40 and lm_t.sum() >= 40:
                wgt = cv2.GaussianBlur(lm_s.astype(np.float32), (0, 0), 2.0)[..., None]
                sm = src[lm_s].mean(0)
                ss = np.maximum(src[lm_s].std(0), 4.0)
                tm = tgt[lm_t].mean(0); ts = tgt[lm_t].std(0)
                scale = np.clip(ts / ss, 0.55, 1.45)
                mapped = (src - sm) * scale + tm
                res_frame = np.clip(src * (1 - wgt) + mapped * wgt, 0, 255).astype(np.uint8)
        except Exception as e:
            logger.debug(f"[nyx-lipc] lip colour match skipped: {e}")
        mask = self.mask_list_cycle[idx]
        mask_crop_box = self.mask_coords_list_cycle[idx]

        combine_frame = get_image_blending(ori_frame,res_frame,bbox,mask,mask_crop_box)
        # [NYX-EYES v1.6.0] eyes are OUTSIDE MuseTalk's mouth-only blend mask,
        # so paint them on the FINAL composited frame (correct lighting/colour).
        brain = getattr(self, "eye_brain", None)
        if brain is not None and brain.mode != "off":
            try:
                if getattr(self, "eye_renderer", None) is None:
                    from nyx_eyes import MuseEyeRenderer
                    self.eye_renderer = MuseEyeRenderer(self.frame_list_cycle, brain)
                before = None if getattr(self, "_eye_probe", False) else combine_frame.copy()
                combine_frame = self.eye_renderer.render(combine_frame, idx)
            except Exception as e:
                logger.debug(f"[nyx-eyes] muse render skipped: {e}")
            else:
                if before is not None:
                    self._eye_probe = True
                    logger.info("[nyx-eyes] muse hook fired: idx=%d altered=%s",
                                idx, not np.array_equal(combine_frame, before))
        return combine_frame
            
