import logging
import os
 
# configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
os.makedirs('logs', exist_ok=True)
# [NYX-OPS r4] own file: systemd's StandardOutput=append owns logs/nyxchat.log —
# two independent appenders on one file interleave under copytruncate.
fhandler = logging.FileHandler('logs/app.log', encoding="utf-8")  # swap for StreamHandler or multiple handlers as needed
fhandler.setFormatter(formatter)
fhandler.setLevel(logging.INFO)
logger.addHandler(fhandler)

# handler = logging.StreamHandler()
# handler.setLevel(logging.DEBUG)
# sformatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
# handler.setFormatter(sformatter)
# logger.addHandler(handler)