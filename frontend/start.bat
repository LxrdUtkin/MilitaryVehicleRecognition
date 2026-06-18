@echo off
echo Installing dependencies...
call "C:\Program Files\nodejs\npm.cmd" install
echo.
echo Starting dev server...
call "C:\Program Files\nodejs\npm.cmd" run dev

