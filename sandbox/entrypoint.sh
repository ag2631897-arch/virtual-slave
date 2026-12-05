#!/bin/sh
set -eu

Xvfb :99 -screen 0 1280x720x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
sleep 0.5
openbox >/tmp/openbox.log 2>&1 &

exec tail -f /dev/null
