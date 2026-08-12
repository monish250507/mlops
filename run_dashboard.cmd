@echo off
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
call stop_dashboard.cmd >nul 2>&1
python launch_dashboard.py
