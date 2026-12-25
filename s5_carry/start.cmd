@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0.." || exit /b 1
set "OPENBLAS_NUM_THREADS=1"
python -X utf8 -B -u -m s5_carry.launch %*
set "ec=%ERRORLEVEL%"
popd
if not "%ec%"=="0" pause
exit /b %ec%
