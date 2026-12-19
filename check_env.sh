#!/usr/bin/env bash
set -euo pipefail

echo "Checking Python..."
python3 --version

echo "Checking ffmpeg..."
if command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg -version | head -n 1
else
  echo "Missing ffmpeg. Install on macOS with: brew install ffmpeg"
  exit 1
fi

echo "Checking requirements-mac.txt..."
if [ -f "requirements-mac.txt" ]; then
  echo "Found requirements-mac.txt"
else
  echo "Missing requirements-mac.txt"
  exit 1
fi

echo "Environment looks ready."