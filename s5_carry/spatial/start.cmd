@echo off
cd /d "%~dp0..\.."
python -B -X utf8 -m s5_carry.spatial.host --open
if errorlevel 1 pause
