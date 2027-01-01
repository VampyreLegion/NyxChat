###############################################################################
#  WebRTC connection management + RTC audio/video reception
###############################################################################

import json
import asyncio
import random
import copy
from typing import Dict, Optional
import queue

from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCIceServer, RTCConfiguration
from aiortc.rtcrtpsender import RTCRtpSender

from utils.logger import logger


# def _rand_session_id(n: int = 6) -> int:
#     """Generate an N-char random session ID"""
#     return random.randint(10 ** (n - 1), 10 ** n - 1)


from server.session_manager import session_manager
from server.session_manager import MaxSessionError

class RTCManager:
    """
    WebRTC connection manager.

    Manages PeerConnection lifecycle, A/V track send/receive, and DataChannels.
    """

    def __init__(self, opt):
        """
        Args:
            opt: global config
        """
        self.opt = opt
        self.pcs: set = set()

    async def _create_pc_and_answer(self, avatar_session, sessionid, offer):
        """Create a PeerConnection, add tracks, swap SDP; return the answered pc"""
        # empty stun -> empty list (STUN disabled), otherwise pass the given STUN
        ice_servers = [RTCIceServer(urls=self.opt.stun)] if self.opt.stun else []
        pc = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=ice_servers)
        )
        self.pcs.add(pc)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info("Connection state is %s", pc.connectionState)
            if pc.connectionState in ("failed", "closed"):
                await pc.close()
                self.pcs.discard(pc)
                session_manager.remove_session(sessionid)

        # add outgoing tracks
        from server.webrtc import HumanPlayer
        player = HumanPlayer(avatar_session)
        pc.addTrack(player.audio)
        pc.addTrack(player.video)

        # set codec preference
        capabilities = RTCRtpSender.getCapabilities("video")
        preferences = list(filter(lambda x: x.name == "H264", capabilities.codecs))
        preferences += list(filter(lambda x: x.name == "VP8", capabilities.codecs))
        preferences += list(filter(lambda x: x.name == "rtx", capabilities.codecs))
        transceiver = next((t for t in pc.getTransceivers() if t.kind == "video"), None)   # [NYX-HARD r2] by kind, not index
        if transceiver is not None:
            transceiver.setCodecPreferences(preferences)

        # DataChannel (subtitles etc.)
        self._setup_datachannel(pc, avatar_session)

        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return pc

    async def handle_offer(self, request):
        """Handle a WebRTC offer signal"""
        params = await request.json()
        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

        try:
            sessionid = await session_manager.create_session(params)
        except MaxSessionError as e:
            logger.warning("Rejecting offer: %s", e)
            return web.Response(
                content_type="application/json",
                text=json.dumps({"code": -1, "msg": str(e)}),
            )
        except ValueError as e:  # [NYX-SEC r2] invalid avatar/session params → 400, not 500
            logger.warning("Rejecting offer: invalid params: %s", e)
            return web.Response(
                status=400,
                content_type="application/json",
                text=json.dumps({"code": -1, "msg": str(e)}),
            )
        logger.info('offer sessionid=%s', sessionid)

        try:
            pc = await self._create_pc_and_answer(
                session_manager.get_session(sessionid), sessionid, offer
            )
        except Exception:  # [NYX-HARD r2] no zombie session when the answer fails
            session_manager.remove_session(sessionid)
            raise

        return web.Response(
            content_type="application/json",
            text=json.dumps({
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
                "sessionid": sessionid,
            }),
        )

    def _setup_datachannel(self, pc, avatar_session):
        """Attach a DataChannel: pump avatar_session message queues to the client"""
        async def send_msg(channel, msgqueue):
            try:
                while True:
                    try:
                        msg = msgqueue.get_nowait()
                        channel.send(msg)
                    except queue.Empty:
                        await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                logger.info('send_msg was cancelled')
            except Exception as e:  # [NYX-HARD r2] closed channel mid-send ends the loop
                logger.info('send_msg stopped: %s', e)
            finally:
                logger.info('datachannel close')
                avatar_session.remove_msgqueue(msgqueue)

        @pc.on("datachannel")
        async def on_datachannel(channel):
            logger.info("datachannel open: %s", channel.label)
            msgqueue = queue.Queue()
            avatar_session.add_msgqueue(msgqueue)
            task = asyncio.ensure_future(send_msg(channel, msgqueue))

            @channel.on("close")
            async def on_close():
                task.cancel()
                avatar_session.remove_msgqueue(msgqueue)   # [NYX-HARD r2] locked removal

            @channel.on("message")
            async def on_message(message):
                if isinstance(message, str) and message.startswith("ping"):
                    channel.send("pong" + message[4:])

    async def handle_whep(self, request):
        """
        Handle WHEP signalling (WebRTC-HTTP Egress Protocol)

        - request body is a raw SDP offer (Content-Type: application/sdp)
        - extra params via query string (avatar, tts, tts_server etc.)
        - return SDP answer (Content-Type: application/sdp)
        - sessionid is returned via the X-Session-ID response header
        """
        params = dict(request.query)
        # clients may set sessionid via query param; auto-generated otherwise
        client_sid = params.pop("sessionid", None)

        offer_sdp = await request.text()
        offer = RTCSessionDescription(sdp=offer_sdp, type="offer")

        try:
            sessionid = await session_manager.create_session(params, sessionid=client_sid)
        except MaxSessionError as e:
            logger.warning("Rejecting whep: %s", e)
            return web.Response(
                status=503,
                content_type="text/plain",
                text=str(e),
            )
        except ValueError as e:  # [NYX-SEC r2] invalid params → 400
            logger.warning("Rejecting whep: invalid params: %s", e)
            return web.Response(status=400, content_type="text/plain", text=str(e))
        logger.info("whep sessionid=%s", sessionid)

        try:
            pc = await self._create_pc_and_answer(
                session_manager.get_session(sessionid), sessionid, offer
            )
        except Exception:  # [NYX-HARD r2] no zombie session when the answer fails
            session_manager.remove_session(sessionid)
            raise

        return web.Response(
            status=201,
            content_type="application/sdp",
            text=pc.localDescription.sdp,
            headers={"X-Session-ID": sessionid},
        )

    async def handle_rtcpush(self, push_url, sessionid: str):
        """RTCPush mode: active stream push"""
        import aiohttp
        await session_manager.create_session({}, sessionid)
        avatar_session = session_manager.get_session(sessionid)

        pc = RTCPeerConnection()
        self.pcs.add(pc)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info("Connection state is %s", pc.connectionState)
            if pc.connectionState == "failed":
                await pc.close()
                self.pcs.discard(pc)
                session_manager.remove_session(sessionid)   # [NYX-HARD r2] free the rtcpush session

        from server.webrtc import HumanPlayer
        player = HumanPlayer(avatar_session)
        pc.addTrack(player.audio)
        pc.addTrack(player.video)

        await pc.setLocalDescription(await pc.createOffer())

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:  # [NYX-HARD r5] rtcpush handshake must not hang forever
            async with session.post(push_url, data=pc.localDescription.sdp) as response:
                answer_sdp = await response.text()

        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=answer_sdp, type='answer')
        )

    async def shutdown(self):
        """Close all PeerConnections"""
        coros = [pc.close() for pc in self.pcs]
        await asyncio.gather(*coros)
        self.pcs.clear()
