#!/bin/bash
# macOS/Linux wrapper around demo.py. On Windows run demo.py directly (see README).
set -e

if [ -z "$1" ]; then
    echo "Usage: ./demo.sh <video_file.mp4> [chunk_seconds]"
    exit 1
fi

# Activate the project's virtual environment if none is active
if [ -z "$VIRTUAL_ENV" ]; then
    if [ -f .venv312/bin/activate ]; then
        source .venv312/bin/activate
    else
        source .venv/bin/activate
    fi
fi

python demo.py "$1" --chunk-seconds "${2:-12}"
