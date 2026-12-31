#!/bin/bash
# [NYXCHAT] ops/install.sh r1 — provision NyxChat host services (idempotent).
set -euo pipefail
REPO=/home/legion/legionprojects/NyxChat
mkdir -p "$REPO/logs"
sudo -n cp "$REPO/ops/systemd/nyxchat.service" "$REPO/ops/systemd/nyxchat-ctl.service" /etc/systemd/system/
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now nyxchat-ctl.service
# nyxchat.service stays DISABLED on purpose (launch-panel starts it)
sudo -n ufw allow from 192.168.1.109 to any port 8014 proto tcp comment 'nyxchat-ctl tunnel origin' || true
echo "installed. nyxchat: $(systemctl is-enabled nyxchat.service) | nyxchat-ctl: $(systemctl is-active nyxchat-ctl.service)"
