#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
rm -rf build dist
pyinstaller --noconfirm --clean --windowed --name HelmetDetectionClient \
  --paths . \
  --collect-all PySide6 \
  --hidden-import=cv2 \
  scripts/start_client.py
