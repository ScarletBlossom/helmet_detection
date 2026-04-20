@echo off
setlocal
cd /d %~dp0\..
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
pyinstaller --noconfirm --clean --windowed --name HelmetDetectionClient ^
  --paths . ^
  --collect-all PySide6 ^
  --hidden-import=cv2 ^
  scripts\start_client.py
endlocal
