@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto install

py -3.11 -c "import tkinter, struct; assert struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 (
    set "TRACKER_PYTHON=py -3.11"
    goto create
)
py -3 -c "import tkinter, struct, sys; assert struct.calcsize('P') == 8 and (3, 11) <= sys.version_info[:2] <= (3, 14)" >nul 2>&1
if not errorlevel 1 (
    set "TRACKER_PYTHON=py -3"
    goto create
)
python -c "import tkinter, struct, sys; assert struct.calcsize('P') == 8 and (3, 11) <= sys.version_info[:2] <= (3, 14)" >nul 2>&1
if not errorlevel 1 (
    set "TRACKER_PYTHON=python"
    goto create
)

echo Install 64-bit Python 3.11 or 3.12 with Tcl/Tk from https://www.python.org/downloads/windows/
goto failure

:create
echo Creating the tracker environment...
%TRACKER_PYTHON% -m venv ".venv"
if errorlevel 1 goto failure

:install
if not exist ".venv\full-body-tracker-v030" (
    echo Installing Full-Body Tracker...
    ".venv\Scripts\python.exe" -m pip install --editable .
    if errorlevel 1 goto failure
    type nul > ".venv\full-body-tracker-v030"
)

".venv\Scripts\python.exe" -m full_body_tracker %*
if errorlevel 1 goto failure
popd
exit /b 0

:failure
echo.
echo Full-Body Tracker could not start. See the message above.
popd
pause
exit /b 1
