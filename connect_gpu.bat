@echo off
setlocal enabledelayedexpansion

set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"

set "PYTHON_BIN="
if exist "%PROJECT_DIR%\venv\Scripts\python.exe" set "PYTHON_BIN=%PROJECT_DIR%\venv\Scripts\python.exe"
if not defined PYTHON_BIN if exist "%PROJECT_DIR%\.venv\Scripts\python.exe" set "PYTHON_BIN=%PROJECT_DIR%\.venv\Scripts\python.exe"

if defined PYTHON_BIN (
  "%PYTHON_BIN%" -c "import uvicorn, fastapi, torch" >nul 2>nul
  if errorlevel 1 set "PYTHON_BIN="
)

if not defined PYTHON_BIN (
  for /f "delims=" %%P in ('where python 2^>nul') do (
    if not defined PYTHON_BIN (
      "%%P" -c "import uvicorn, fastapi, torch" >nul 2>nul
      if not errorlevel 1 set "PYTHON_BIN=%%P"
    )
  )
)

if not defined PYTHON_BIN (
  echo [ERROR] Python с установленными uvicorn, fastapi и torch не найден.
  echo Выполните в корне проекта:
  echo   python -m venv venv ^&^& venv\Scripts\activate ^&^& pip install --force-reinstall torch ^&^& pip install -e ".[web]"
  pause
  exit /b 1
)

cd /d "%PROJECT_DIR%"
"%PYTHON_BIN%" -m web.connect_gpu %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
