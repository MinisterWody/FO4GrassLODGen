@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title FO4GrassLODGen

if not exist "Output" mkdir "Output"

rem First-run / repair check. A healthy existing environment starts immediately.
rem envcheck also catches an old Pillow or NumPy left in the venv: DXT5 writing needs Pillow 12.
set "NEED_INSTALL=0"
if not exist ".venv\Scripts\python.exe" set "NEED_INSTALL=1"
if "%NEED_INSTALL%"=="0" (
    ".venv\Scripts\python.exe" -m fo4grasslod.envcheck >nul 2>&1
    if errorlevel 1 set "NEED_INSTALL=1"
)

if "%NEED_INSTALL%"=="1" goto :install
call :optional_gpu
goto :start

:install
title FO4GrassLODGen - First-time Setup
echo ============================================================
echo   FO4GrassLODGen - First-time Setup
echo ============================================================
echo.
echo The local environment is missing or incomplete.
echo Installing it now...
echo.

set "PY_CMD="
where py >nul 2>&1
if not errorlevel 1 (
    py -3.11 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.11"
    if not defined PY_CMD set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)

if not defined PY_CMD (
    echo ERROR: Python 3 was not found.
    echo Install Python 3.11 or newer from python.org, then run START.bat again.
    echo.
    pause
    exit /b 1
)

%PY_CMD% -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.11 or newer is required.
    %PY_CMD% --version
    echo.
    pause
    exit /b 1
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo Existing .venv uses an older Python - recreating it.
        rmdir /s /q ".venv"
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/6] Creating isolated environment in .venv ...
    %PY_CMD% -m venv ".venv"
    if errorlevel 1 goto :install_error
) else (
    echo [1/6] Existing .venv found - repairing it.
)

echo [2/6] Updating pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :install_error

echo [3/6] Installing runtime requirements into the venv ...
rem (the versions this release is tested with; the newest when those do not install)
".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r "Documents\requirements.txt" -c "Documents\constraints.txt"
if errorlevel 1 (
    echo   The tested versions did not install: installing the newest instead.
    ".venv\Scripts\python.exe" -m pip install -r "Documents\requirements.txt"
    if errorlevel 1 goto :install_error
)

call :optional_gpu

echo [4/6] Installing FO4GrassLODGen into the venv ...
".venv\Scripts\python.exe" -m pip install --no-deps -e .
if errorlevel 1 goto :install_error

echo [5/6] Verifying installation ...
".venv\Scripts\python.exe" -m fo4grasslod.envcheck --verbose
if errorlevel 1 goto :install_error
".venv\Scripts\python.exe" -m py_compile webui.py fo4grasslod\cli.py fo4grasslod\pipeline.py fo4grasslod\workers.py fo4grasslod\postbuild.py fo4grasslod\tool_paths.py fo4grasslod\texconv.py fo4grasslod\envcheck.py
if errorlevel 1 goto :install_error

echo [6/6] Looking for 64-bit FO4Edit, xLODGen and texconv ...
".venv\Scripts\python.exe" -m fo4grasslod.tool_paths --settings "webui_settings.json" --app-dir "."
if errorlevel 1 echo   Automatic tool discovery was skipped; paths can still be selected in the WebUI.

echo.
echo ============================================================
echo   Installation complete. Starting FO4GrassLODGen...
echo ============================================================
echo.

goto :start

:optional_gpu
rem wgpu for the GPU renderer (the default). Builds run without it too, on the CPU.
rem Tried on up to three starts of this environment (a failed download is often a passing
rem network problem); .venv\wgpu_tried.txt counts the failed tries. Delete it to try again.
".venv\Scripts\python.exe" -c "import wgpu" >nul 2>&1
if not errorlevel 1 exit /b 0
set "WGPU_TRIES=0"
if exist ".venv\wgpu_tried.txt" set /p WGPU_TRIES=<".venv\wgpu_tried.txt"
rem (0.2.9.67 and earlier wrote "tried" after one try)
if /i "%WGPU_TRIES%"=="tried" set "WGPU_TRIES=1"
if %WGPU_TRIES% GEQ 3 (
    echo The GPU renderer is not available: wgpu did not install in 3 tries. Builds render on the CPU.
    echo   To try again, delete .venv\wgpu_tried.txt and run START.bat.
    exit /b 0
)
set /a WGPU_TRIES+=1
echo Installing wgpu for the GPU renderer (try %WGPU_TRIES% of 3) ...
".venv\Scripts\python.exe" -m pip install wgpu -c "Documents\constraints.txt"
if errorlevel 1 (
    echo   wgpu could not be installed: builds render on the CPU. START.bat tries again next time.
    >".venv\wgpu_tried.txt" echo %WGPU_TRIES%
    exit /b 0
)
if exist ".venv\wgpu_tried.txt" del ".venv\wgpu_tried.txt"
exit /b 0

:install_error
echo.
echo ERROR: Installation failed. Read the messages above.
echo You can safely run START.bat again after fixing the problem.
echo.
pause
exit /b 1

:start
title FO4GrassLODGen - WebUI
".venv\Scripts\python.exe" webui.py
set "WEBUI_EXIT=%ERRORLEVEL%"
if not "%WEBUI_EXIT%"=="0" (
    echo.
    echo The WebUI stopped with an error.
    pause
)
exit /b %WEBUI_EXIT%
