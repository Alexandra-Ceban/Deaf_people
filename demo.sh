#!/bin/bash
# macOS/Linux wrapper around demo.py. On Windows run demo.py directly (see README).
set -e

if [ -z "$1" ]; then
    echo "Usage: ./demo.sh <video_file.mp4> [chunk_seconds] [more demo.py options, e.g. --beam-size 10]"
    exit 1
fi

VIDEO="$1"
shift
CHUNK_SECONDS=12
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
    CHUNK_SECONDS="$1"
    shift
fi
# The remaining arguments go to demo.py.

# Activate the project's virtual environment if none is active.
# .venv is the name the README uses; .venv312 is also accepted.
if [ -z "$VIRTUAL_ENV" ]; then
    HERE="$(cd "$(dirname "$0")" && pwd)"
    for venv in "$HERE/.venv" "$HERE/.venv312"; do
        if [ -f "$venv/bin/activate" ]; then
            source "$venv/bin/activate"
            break
        fi
    done
    if [ -z "$VIRTUAL_ENV" ]; then
        echo "Error: no virtual environment found (.venv or .venv312). See requirements-mac.txt to make one." >&2
        exit 1
    fi
fi

python "$(dirname "$0")/demo.py" "$VIDEO" --chunk-seconds "$CHUNK_SECONDS" "$@"
