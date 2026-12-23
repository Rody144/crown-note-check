@echo off
title Crown note check
cd /d "%~dp0"
py app.py
if errorlevel 1 pause
