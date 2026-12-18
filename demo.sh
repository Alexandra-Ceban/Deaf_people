#!/bin/bash
set -e

if [ -z "$1" ]; then
    echo "Usage: ./demo.sh <video_file.mp4> [chunk_seconds]"
    exit 1
fi

VIDEO="$1"
CHUNK_SEC="${2:-12}"
BASENAME=$(basename "$VIDEO" | sed 's/\.[^.]*$//')
CHUNK_DIR="demo_chunks_${BASENAME}"
OUT_FILE="${BASENAME}_transcript.txt"

# Activate Python 3.12 environment if not already active
if [ -z "$VIRTUAL_ENV" ]; then
    if [ -d .venv ]; then source .venv/bin/activate; else source .venv312/bin/activate; fi
fi

echo "Splitting '$VIDEO' into ${CHUNK_SEC}-second chunks..."
rm -rf "$CHUNK_DIR"
mkdir -p "$CHUNK_DIR"

ffmpeg -loglevel error -y -i "$VIDEO" \
    -c:v libx264 -preset veryfast -an \
    -force_key_frames "expr:gte(t,n_forced*${CHUNK_SEC})" \
    -f segment -segment_time "$CHUNK_SEC" -reset_timestamps 1 \
    "$CHUNK_DIR/part_%03d.mp4"

> "$OUT_FILE"
echo "Running Lipreader VSR inference..."
echo "=========================================="

FULL_TEXT=""
for f in "$CHUNK_DIR"/part_*.mp4; do
    echo "Processing $(basename "$f")..."
    TTEXT=$(python infer.py "$f" --ckpt weights/vsr_trlrs2lrs3vox2avsp_base.pth 2>>"${BASENAME}_errors.log")
    echo "-> $TEXT"
    echo "$TEXT" >> "$OUT_FILE"
    FULL_TEXT="${FULL_TEXT} ${TEXT}"
done

echo "=========================================="
echo "FULL TRANSCRIPT:"
echo "$FULL_TEXT" | xargs
echo ""
echo "Saved to: $OUT_FILE"
