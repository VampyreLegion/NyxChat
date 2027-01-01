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

# server.py
import base64
import json
#import gevent
#from gevent import pywsgi
#from geventwebsocket.handler import WebSocketHandler
import re
import os
import numpy as np
from threading import Thread,Event
#import multiprocessing
import torch.multiprocessing as mp

from aiohttp import web
import aiohttp
import aiohttp_cors
from aiortc import RTCPeerConnection, RTCSessionDescription,RTCIceServer,RTCConfiguration
from aiortc.rtcrtpsender import RTCRtpSender
from server.webrtc import HumanPlayer
from avatars.base_avatar import BaseAvatar
from utils.safety import validate_safe_id, resolve_child_path
from llm import llm_response
import registry
from server.routes import setup_routes
from server.rtc_manager import RTCManager
from server.session_manager import session_manager

import argparse
import random
import shutil
import asyncio
import torch
from io import BytesIO
from typing import Dict
from utils.logger import logger
import copy
import gc
from dotenv import load_dotenv


opt = None
model = None
global_avatars = {} # avatar_id: payload
        

#####webrtc###############################
# rtc_manager replaces the old pcs set and duplicate offer handlers.
rtc_manager = None

def randN(N)->int:
    '''Generate a random string of length N'''
    min = pow(10, N - 1)
    max = pow(10, N)
    return random.randint(min, max - 1)

def build_avatar_session(sessionid:str, params:dict)->BaseAvatar:
    opt_this = copy.deepcopy(opt)
    opt_this.sessionid = sessionid

    avatar_id = params.get('avatar',opt.avatar_id) 
    if avatar_id:
        avatar_id = validate_safe_id(avatar_id, "avatar_id")   # [NYX-SEC r2] offer param → filesystem
    opt_this.avatar_id = avatar_id
    ref_audio = params.get('refaudio','') #voice
    ref_text = params.get('reftext','')
    if (avatar_id and avatar_id != opt.avatar_id):
        # Avoid reloading if already cached globally
        if avatar_id not in global_avatars:
            global_avatars[avatar_id] = load_avatar(avatar_id)
        avatar_this = global_avatars[avatar_id]
    else:
        # Default avatar loaded at startup
        avatar_this = global_avatars.get(opt.avatar_id)
    if ref_audio: # request params supplied a reference audio
        opt_this.REF_FILE = ref_audio
        opt_this.REF_TEXT = ref_text
    custom_config=params.get('custom_config','') #action choreography config
    if custom_config:
        try:
            parsed = json.loads(custom_config)
            data_root = os.path.realpath(getattr(opt, 'data_path', './data'))
            sanitized = []
            if isinstance(parsed, list):
                for item in parsed:
                    if not isinstance(item, dict) or not item.get('imgpath'):
                        continue
                    item_copy = dict(item)
                    item_copy['imgpath'] = resolve_child_path(data_root, str(item['imgpath']))
                    if item.get('audiopath'):
                        item_copy['audiopath'] = resolve_child_path(data_root, str(item['audiopath']))
                    sanitized.append(item_copy)
            opt_this.customopt = sanitized
        except (ValueError, TypeError) as e:   # [NYX-SEC r2] bad JSON / path escape ignored
            logger.warning(f"invalid custom_config ignored: {e}")

    avatar_session = registry.create("avatar", opt.model, opt=opt_this, model=model, avatar=avatar_this)
    return avatar_session

async def offer(request):
    return await rtc_manager.handle_offer(request)

async def whep(request):
    return await rtc_manager.handle_whep(request)

async def on_shutdown(app):
    await rtc_manager.shutdown()

async def download_record(request):
    sessionid = request.match_info.get('sessionid')
    if not sessionid:
        return web.Response(status=400, text="sessionid is required")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", sessionid):   # [NYX-SEC] no path injection
        return web.Response(status=400, text="invalid sessionid")
    
    record_file = os.path.join('data', 'record', f"{sessionid}.mp4")
    
    if os.path.exists(record_file):
        return web.FileResponse(record_file)
    else:
        return web.Response(status=404, text="Record not found")


def cleanup_stale_record_temps(base_dir: str = ".") -> int:
    """[NYX-FEAT v1.4.0] Remove leftover temp<sessionid>.mp4/.aac from interrupted recordings."""
    removed = 0
    try:
        for name in os.listdir(base_dir):
            if re.fullmatch(r"temp[A-Za-z0-9_-]+\.(mp4|aac)", name):
                full = os.path.join(base_dir, name)
                if os.path.isfile(full):
                    try:
                        os.remove(full)
                        removed += 1
                    except OSError as e:
                        logger.warning(f"failed removing stale temp file {name}: {e}")
    except OSError:
        pass
    if removed:
        logger.info(f"cleaned {removed} stale temp recording file(s)")
    return removed


def main():
    global rtc_manager, opt, model,load_avatar
    # parse CLI arguments
    from config import parse_args
    opt = parse_args()

    # initialise the avatar-management database
    from server import admin_db
    admin_db.init_db(os.path.join(getattr(opt, 'data_path', './data'), 'admin.db'))
    cleanup_stale_record_temps('.')   # [NYX-FEAT v1.4.0]

    # ─── Load avatar plugins (triggers @register) ──────────────────────
    _avatar_modules = {
        'musetalk':   'avatars.musetalk_avatar',
        'wav2lip':    'avatars.wav2lip_avatar',
        'ultralight': 'avatars.ultralight_avatar',
        'ditto':      'avatars.ditto_avatar',   # [NYX-DITTO] Ant Group talkinghead
    }
    import importlib
    avatar_mod = importlib.import_module(_avatar_modules[opt.model])
    load_model = avatar_mod.load_model
    load_avatar = avatar_mod.load_avatar
    warm_up = avatar_mod.warm_up
    logger.info(opt)

    if opt.model == 'musetalk':
        model = load_model()
        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id) 
        warm_up(opt.batch_size,model)      
    elif opt.model == 'wav2lip':
        model = load_model("./models/wav2lip.pth")
        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id)
        warm_up(opt.batch_size,model,256)
    elif opt.model == 'ultralight':
        model = load_model(opt)
        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id)
        warm_up(opt.batch_size,global_avatars[opt.avatar_id],160)
    elif opt.model == 'ditto':   # [NYX-DITTO] heavy SDK builds per session in DittoReal.render
        model = load_model(opt)
        global_avatars[opt.avatar_id] = load_avatar(opt.avatar_id)
        warm_up()

    # init rtc manager
    session_manager.set_max_session(opt.max_session)
    session_manager.init_builder(build_avatar_session)
    rtc_manager = RTCManager(opt)
    # share avatar_sessions (RTCManager handles it but routes.py expects it)

    # virtual-cam or RTMP mode: start the background render thread
    if opt.transport == 'virtualcam' or opt.transport == 'rtmp':
        thread_quit = Event()
        params = {}
        # session 0 for virtualcam
        session_manager.add_session('0', build_avatar_session('0', params))
        rendthrd = Thread(target=session_manager.get_session('0').render, args=(thread_quit,))
        rendthrd.start()
        if opt.transport == 'virtualcam':
            logger.info("[VirtualCam] Virtual camera output enabled - digital human will be rendered to virtual camera")

    #############################################################################
    appasync = web.Application(client_max_size=1024**2*100)
    appasync["llm_response"] = llm_response
    appasync["opt"] = opt
    appasync["rtc_manager"] = rtc_manager

    appasync.on_shutdown.append(on_shutdown)
    appasync.router.add_post("/offer", offer)
    appasync.router.add_get("/record/{sessionid}", download_record)

    # register common API routes from server/routes.py
    setup_routes(appasync)

    # Configure default CORS settings.
    cors = aiohttp_cors.setup(appasync, defaults={
            "*": aiohttp_cors.ResourceOptions(
                allow_credentials=False,   # [NYX-SEC] "*" + credentials is invalid per CORS spec; nothing sends cookies
                expose_headers="*",
                allow_headers="*",
            )
        })
    # Configure CORS on all routes.
    for route in list(appasync.router.routes()):
        cors.add(route)

    # /whep is registered after CORS: it handles OPTIONS itself to avoid clashing with aiohttp_cors
    whep_resource = appasync.router.add_resource('/whep')
    whep_resource.add_route('POST', whep)
    whep_resource.add_route('OPTIONS', lambda _: web.Response(status=200))

    try:  # [NYXCHAT] release banner — logs exactly which build is live
        import subprocess as _sp
        _ver = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "VERSION")).read().strip()
        try: _tag = _sp.check_output(["git", "-C", os.path.dirname(os.path.abspath(__file__)),
                                      "describe", "--tags"], text=True, stderr=_sp.DEVNULL).strip()
        except Exception: _tag = f"v{_ver}-untagged"
        logger.info(f"NyxChat {_tag} (VERSION file v{_ver}) — avatar={opt.avatar_id} engine={opt.model}")
        from server.routes import set_build_info   # [NYXCHAT] expose same truth at GET /version + UI badge
        set_build_info(_ver, _tag)
    except Exception as _e:
        logger.warning(f"NyxChat version banner failed: {_e}")
    logger.info('start http server; http://<serverip>:'+str(opt.listenport))
    # logger.info('for webrtc, prefer the integrated frontend at http://<serverip>:'+str(opt.listenport)+'/dashboard.html')
    def run_server(runner):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, '0.0.0.0', opt.listenport)
        loop.run_until_complete(site.start())
        if opt.transport=='rtcpush':
            for k in range(opt.max_session):
                push_url = opt.push_url
                if k!=0:
                    push_url = opt.push_url+str(k)
                loop.run_until_complete(rtc_manager.handle_rtcpush(push_url, str(k)))
        loop.run_forever()    
    #Thread(target=run_server, args=(web.AppRunner(appasync),)).start()
    run_server(web.AppRunner(appasync))

    #app.on_shutdown.append(on_shutdown)
    #app.router.add_post("/offer", offer)

    # print('start websocket server')
    # server = pywsgi.WSGIServer(('0.0.0.0', 8000), app, handler_class=WebSocketHandler)
    # server.serve_forever()


# os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
# os.environ['MULTIPROCESSING_METHOD'] = 'forkserver'                                                    
if __name__ == '__main__':
    mp.set_start_method('spawn')
    load_dotenv()  # Load environment variables from .env file, if it exists
    main()
    
    
    
