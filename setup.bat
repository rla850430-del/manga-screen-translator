@echo off
cd /d "%~dp0"
chcp 65001 >nul
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3.12와 Python Launcher를 먼저 설치하세요.
    pause
    exit /b 1
)
py -3.12 setup-source.py
pause
