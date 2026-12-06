@echo off
setlocal
cd /d "%~dp0"

set "BLENDER=C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"

if not exist "%BLENDER%" (
    echo [ERROR] Blender not found at: "%BLENDER%"
    pause
    exit /b 1
)

echo Building CADReToPoly extension...
"%BLENDER%" --factory-startup --command extension build

if %ERRORLEVEL% neq 0 (
    echo.
    echo [FAILED] Build exited with code %ERRORLEVEL%.
) else (
    echo.
    echo [SUCCESS] Extension built!
)

pause
