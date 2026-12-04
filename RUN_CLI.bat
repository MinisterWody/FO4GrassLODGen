@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title FO4GrassLODGen - CLI Environment
if not exist ".venv\Scripts\activate.bat" (
    echo The local Python environment is not installed yet.
    echo Run START.bat once first.
    echo.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo FO4GrassLODGen virtual environment activated.
echo.
echo Example:
echo   python -m fo4grasslod --fo4edit "C:\Tools\xEdit\FO4Edit.exe" --gids "D:\GrassCache\Grass" --workers auto
echo   Output is written to: %CD%\Output
echo.
cmd /k
