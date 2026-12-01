@echo off
setlocal EnableDelayedExpansion
title HFWToolkit - Material, Rig ^& Shader Studio
cd /d "%~dp0"

set "REBUILD_VENV=0"
set "DO_UPDATE=0"
set "PASSTHROUGH="
for %%A in (%*) do (
    if /I "%%~A"=="--upgrade-python" (
        set "REBUILD_VENV=1"
    ) else if /I "%%~A"=="--repair" (
        set "REBUILD_VENV=1"
    ) else if /I "%%~A"=="--reinstall" (
        set "REBUILD_VENV=1"
    ) else if /I "%%~A"=="--update" (
        set "DO_UPDATE=1"
    ) else (
        set "PASSTHROUGH=!PASSTHROUGH! %%A"
    )
)

call :ENSURE_VENV
if not "!VENV_READY!"=="1" (
    pause
    exit /b 1
)

if "%DO_UPDATE%"=="1" (
    ".venv\Scripts\python.exe" -m hfw_toolkit.cli update --apply
)

echo.
echo ========================================================================
echo  Starting HFWToolkit Studio ^(http://127.0.0.1:8420^)
echo  Keep this window open while using the Web Studio. Press Ctrl+C to stop.
echo ========================================================================
echo.
".venv\Scripts\python.exe" -m hfw_toolkit.cli web !PASSTHROUGH!
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] HFWToolkit Studio exited with code %RC%.
)
pause
exit /b %RC%

:ENSURE_VENV
set "VENV_READY=0"
call :FIND_NEWEST_PYTHON

if "%REBUILD_VENV%"=="1" (
    if exist ".venv" (
        if defined BEST_PY (
            echo [HFWToolkit] Rebuilding local Python environment ^(.venv^) using Python !BEST_PY_VER! - !BEST_PY!
            rmdir /s /q ".venv"
        ) else (
            echo [WARN] Cannot rebuild .venv: no system Python 3.11+ found. Keeping existing .venv.
        )
    )
)

if not exist ".venv\Scripts\python.exe" (
    if not defined BEST_PY (
        echo.
        echo ========================================================================
        echo  [ERROR] Could not find Python 3.11+ ^(64-bit^) on this PC.
        echo ========================================================================
        echo  Please install Python 3.13 or 3.14 ^(64-bit^) from:
        echo    https://www.python.org/downloads/
        echo  Tip: In the installer, check "Add python.exe to PATH" and
        echo       "Install py launcher", then re-run this script.
        echo ========================================================================
        exit /b 1
    )
    call :CREATE_VENV
    if errorlevel 1 exit /b 1
    call :INSTALL_DEPS
    call :CHECK_VENV_HEALTH
    if "!VENV_OK!"=="1" (
        set "VENV_READY=1"
        exit /b 0
    )
    call :PRINT_DEP_FAIL_HELP
    exit /b 1
)

call :CHECK_VENV_HEALTH
if "!VENV_OK!"=="1" (
    set "VENV_READY=1"
    if "!BEST_TIER!"=="2" (
        for /f "delims=" %%V in ('call ".venv\Scripts\python.exe" -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')" 2^>nul') do set "VENV_PY_VER=%%V"
        if defined BEST_PY_VER if defined VENV_PY_VER (
            ".venv\Scripts\python.exe" -c "import sys; b=tuple(map(int, '!BEST_PY_VER!'.split('.'))); sys.exit(0 if b > sys.version_info[:3] else 1)" 2>nul
            if not errorlevel 1 (
                echo [HFWToolkit] Note: Local .venv uses Python !VENV_PY_VER!, while Python !BEST_PY_VER! is installed on your system.
                echo              Run "Setup_And_Doctor.bat --upgrade-python" anytime to upgrade .venv cleanly.
            )
        )
    )
    exit /b 0
)

echo.
echo [HFWToolkit] Local Python environment ^(.venv^) is missing packages or needs repair.
echo              Repairing dependencies automatically ^(no manual pip needed^)...
set "VENV_PY_OK=0"
for %%Z in (".venv\Scripts\python.exe") do if %%~zZ GEQ 1024 (
    ".venv\Scripts\python.exe" -c "import sys; assert sys.version_info[0]==3 and sys.version_info[1] in range(11,99)" >nul 2>&1
    if not errorlevel 1 set "VENV_PY_OK=1"
)
if "!VENV_PY_OK!"=="1" (
    call :INSTALL_DEPS
    call :CHECK_VENV_HEALTH
    if "!VENV_OK!"=="1" (
        echo [HFWToolkit] Local environment ^(.venv^) repaired successfully.
        set "VENV_READY=1"
        exit /b 0
    )
)

if defined BEST_PY (
    echo.
    echo [HFWToolkit] Rebuilding broken .venv from scratch using Python !BEST_PY_VER! - !BEST_PY!
    if exist ".venv" rmdir /s /q ".venv"
    call :CREATE_VENV
    if errorlevel 1 exit /b 1
    call :INSTALL_DEPS
    call :CHECK_VENV_HEALTH
    if "!VENV_OK!"=="1" (
        echo [HFWToolkit] Rebuilt local environment ^(.venv^) successfully.
        set "VENV_READY=1"
        exit /b 0
    )
)

call :PRINT_DEP_FAIL_HELP
exit /b 1

:CREATE_VENV
echo [HFWToolkit] Creating private Python environment ^(.venv^) with Python !BEST_PY_VER!:
echo              !BEST_PY!
call "!BEST_PY!" -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create .venv using !BEST_PY!.
    if exist ".venv" rmdir /s /q ".venv"
    exit /b 1
)
exit /b 0

:INSTALL_DEPS
".venv\Scripts\python.exe" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo [HFWToolkit] Bootstrapping pip inside .venv...
    ".venv\Scripts\python.exe" -m ensurepip --upgrade
)
echo [HFWToolkit] Installing HFWToolkit dependencies ^(prebuilt binary wheels^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet 2>nul
".venv\Scripts\python.exe" -m pip install --prefer-binary -e .
exit /b 0

:CHECK_VENV_HEALTH
set "VENV_OK=0"
if not exist ".venv\Scripts\python.exe" exit /b 0
for %%Z in (".venv\Scripts\python.exe") do if %%~zZ LSS 1024 exit /b 0
".venv\Scripts\python.exe" -c "import sys, pathlib, importlib.util; assert sys.version_info[0]==3 and sys.version_info[1] in range(11,99); import numpy, PIL, mmh3, texture2ddecoder, av, fastapi, uvicorn, hfw_toolkit; assert (importlib.util.find_spec('cramjam') or importlib.util.find_spec('lz4')); assert pathlib.Path(hfw_toolkit.__file__).resolve().is_relative_to(pathlib.Path.cwd().resolve())" >nul 2>&1
if not errorlevel 1 set "VENV_OK=1"
exit /b 0

:PRINT_DEP_FAIL_HELP
echo.
echo ========================================================================
echo  [ERROR] Failed to install HFWToolkit Python dependencies into .venv
echo ========================================================================
echo  Note: HFWToolkit uses its own private ".venv" folder inside this
echo        directory. Installing packages globally ^(e.g. "pip install numpy"^)
echo        will NOT fix ".venv" - dependencies must install inside ".venv".
echo.
echo  Common fixes:
echo    1. Check your internet connection / firewall / antivirus ^(pip needs
echo       access to https://pypi.org to download prebuilt packages^).
echo    2. Install 64-bit Python 3.13 or 3.14 from https://www.python.org/downloads/
echo       ^(check "Add python.exe to PATH"^), then run:
echo         Setup_And_Doctor.bat --repair
echo ========================================================================
goto :eof

:FIND_NEWEST_PYTHON
set "BEST_PY="
set "BEST_PY_VER="
set "BEST_SCORE=0"
set "BEST_RANK=0"
set "BEST_TIER=0"

REM 1. Probe Windows Python Launcher (py.exe: classic + PEP 773 Python Install Manager)
set "PY_LAUNCHER="
for /f "delims=" %%L in ('where py 2^>nul') do if not defined PY_LAUNCHER set "PY_LAUNCHER=%%L"
if not defined PY_LAUNCHER if exist "%SystemRoot%\py.exe" set "PY_LAUNCHER=%SystemRoot%\py.exe"
if not defined PY_LAUNCHER if exist "%LOCALAPPDATA%\Python\bin\py.exe" set "PY_LAUNCHER=%LOCALAPPDATA%\Python\bin\py.exe"
if defined PY_LAUNCHER (
    for /f "tokens=1,*" %%A in ('call "!PY_LAUNCHER!" -0p 2^>nul') do (
        set "RAW_P=%%B"
        if defined RAW_P (
            if "!RAW_P:~0,1!"=="*" set "RAW_P=!RAW_P:~1!"
            for /f "tokens=*" %%Q in ("!RAW_P!") do call :CONSIDER_PYTHON "%%Q"
        )
    )
    for /f "delims=" %%P in ('call "!PY_LAUNCHER!" -3 -c "import sys; print(sys.executable)" 2^>nul') do (
        call :CONSIDER_PYTHON "%%P"
    )
)

REM 2. Probe Windows Registry (HKCU / HKLM PythonCore - catches custom install paths)
for %%H in ("HKCU\Software\Python\PythonCore" "HKLM\Software\Python\PythonCore" "HKLM\Software\WOW6432Node\Python\PythonCore") do (
    for /f "tokens=2,*" %%A in ('reg query %%H /s /v ExecutablePath 2^>nul ^| findstr /I "ExecutablePath"') do (
        call :CONSIDER_PYTHON "%%B"
    )
    for /f "tokens=2,*" %%A in ('reg query %%H /s /ve 2^>nul ^| findstr /I "REG_SZ"') do (
        if exist "%%B\python.exe" call :CONSIDER_PYTHON "%%B\python.exe"
    )
)

REM 3. Probe PEP 773 Python Install Manager (%LOCALAPPDATA%\Python\pythoncore-*) and classic folders
if exist "%LOCALAPPDATA%\Python" (
    if exist "%LOCALAPPDATA%\Python\bin\python.exe" call :CONSIDER_PYTHON "%LOCALAPPDATA%\Python\bin\python.exe"
    for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-3*" "%LOCALAPPDATA%\Python\python-3*") do (
        if exist "%%~D\python.exe" call :CONSIDER_PYTHON "%%~D\python.exe"
    )
)
for %%R in ("%LOCALAPPDATA%\Programs\Python" "%ProgramFiles%" "%ProgramFiles(x86)%" "C:") do (
    if exist "%%~R" (
        for /d %%D in ("%%~R\Python3*") do (
            if exist "%%~D\python.exe" call :CONSIDER_PYTHON "%%~D\python.exe"
        )
    )
)
for %%E in ("%USERPROFILE%\scoop\apps\python\current\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%USERPROFILE%\anaconda3\python.exe" "C:\ProgramData\miniconda3\python.exe") do (
    if exist "%%~E" call :CONSIDER_PYTHON "%%~E"
)

REM 4. Probe PATH (python & python3; real Store/MSIX Python succeeds, fake Store stubs return nothing)
for /f "delims=" %%P in ('where python 2^>nul') do call :CONSIDER_PYTHON "%%P"
for /f "delims=" %%P in ('where python3 2^>nul') do call :CONSIDER_PYTHON "%%P"
exit /b 0

:CONSIDER_PYTHON
set "CAND=%~1"
if not defined CAND exit /b 0
if not exist "%CAND%" exit /b 0
REM Prefer verified binary-wheel 64-bit Python 3.11-3.15 (tier 2) over untested future 3.16+ (tier 1) and 32-bit; skip <3.11.
for /f "tokens=1,2,3,4,5,6 delims=|" %%A in ('call "%CAND%" -c "import sys; v=sys.version_info; sc=v[0]*10000+v[1]*100+v[2]; is64=int(sys.maxsize.bit_length() in range(33,129)); tier=2 if (v[0]==3 and v[1] in range(11,16)) else (1 if (v[0]==3 and v[1] in range(16,99)) else 0); rk=(tier*1000000)+(is64*100000)+sc if tier else 0; print(f'HFWPY|{rk}|{sc}|{v[0]}.{v[1]}.{v[2]}|{tier}|{sys.executable}')" 2^>nul') do (
    if "%%A"=="HFWPY" (
        set "RK=%%B"
        set "SC=%%C"
        set "VR=%%D"
        set "TR=%%E"
        set "EX=%%F"
        if not defined EX set "EX=!CAND!"
        if !RK! GTR !BEST_RANK! (
            set "BEST_RANK=!RK!"
            set "BEST_SCORE=!SC!"
            set "BEST_PY=!EX!"
            set "BEST_PY_VER=!VR!"
            set "BEST_TIER=!TR!"
        )
    )
)
exit /b 0
