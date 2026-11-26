@echo off
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
    echo 실행 환경이 없습니다. setup.bat을 먼저 실행하세요.
    pause
    exit /b 1
)
if not exist "models\big-lama.pt" (
    echo 배경 복원 모델이 없습니다. setup.bat을 먼저 실행하세요.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" main.py
if errorlevel 1 pause
