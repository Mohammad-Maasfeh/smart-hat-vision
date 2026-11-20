#!/usr/bin/env bash
# Smart Hat on Linux (or a Raspberry Pi): start the live app with the hat camera and the voice.
#   ./app-run.sh            the hat camera (camera_index in config/app.yaml)
#   ./app-run.sh --video    the backup: the test video data/demo/demo_walk.mp4 instead of the camera
# It runs from the project folder with the project's own Python (.venv). Closing the app window stops everything
# (the models, the camera, the voice). If something goes wrong, it waits with the reason until a key is pressed.

cd "$(dirname "$0")" || exit 1

# show a problem and wait for a key, so the message can be read
fail() {
    echo
    echo "  $1"
    echo
    read -n 1 -s -r -p "Press any key to close..."
    echo
    exit 1
}

# 1. the project's Python environment must exist
if [ ! -x .venv/bin/python ]; then
    fail "Cannot start: the project's Python environment .venv is missing. Make it once, in this folder:
      sudo apt install python3-venv python3-tk espeak-ng alsa-utils
      python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
      .venv/bin/python scripts/2_training/13_export_models.py"
fi

# 2. the camera, or the test video
if [ "$1" = "--video" ]; then
    [ -f data/demo/demo_walk.mp4 ] || fail "Cannot start: data/demo/demo_walk.mp4 is missing.
  Make it once:  .venv/bin/python scripts/4_demo_and_tools/26_demo_video.py"
    .venv/bin/python app.py --video data/demo/demo_walk.mp4 \
        || fail "The Smart Hat stopped with a problem: read the message above (a model missing? README.md)."
else
    .venv/bin/python app.py --camera \
        || fail "The Smart Hat stopped with a problem: read the message above (camera plugged in? README.md)."
fi
