#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
rm -rf build dist
pyinstaller --noconfirm --clean --console --name HelmetDetectionServer \
  --paths . \
  --hidden-import=uvicorn.logging \
  --hidden-import=uvicorn.loops.auto \
  --hidden-import=uvicorn.protocols.http.auto \
  --hidden-import=uvicorn.protocols.websockets.auto \
  scripts/start_server.py
