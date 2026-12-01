#!/usr/bin/env bash
set -euo pipefail

v4l2-ctl -d /dev/video0 \
    --set-fmt-video=width=640,height=480,pixelformat=MJPG \
    --set-parm=30

python3 calibrate_camera_realtime.py \
    --camera usb \
    --device 0 \
    --fourcc MJPG \
    --width 640 \
    --height 480 \
    --fps 30 \
    --cols 10 \
    --rows 7 \
    --square-size 0.021 \
    --min-views 15 \
    --target-views 25 \
    --output camera_params.npz "$@"
