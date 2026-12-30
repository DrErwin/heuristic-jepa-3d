@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "MUJOCO_GL="
set "PYTHONPATH=%cd%"

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo Starting Heuristic-JEPA 3D Pure-Vision Dual-Arm Playground...
"%PY%" -m mj_demo.playground_server --open-browser %*
pause
