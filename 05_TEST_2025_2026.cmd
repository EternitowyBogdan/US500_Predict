@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto install
if not exist "inputs\legacy_slots.json" goto data
if exist "SHA256.json" (
    "%PY%" -m scripts.integrity --manifest SHA256.json || goto error
)
"%PY%" -u -m scripts.fixed_pipeline inputs badanie_24 raport_24 --jobs 3 || goto error
echo Raport zapisano w raport_24\US500_test_2025_2026.html
pause
exit /b 0
:install
echo Uruchom najpierw 01_INSTALUJ.cmd.
goto error
:data
echo Wymagany jest folder inputs z prywatnego pakietu.
:error
echo Przerwano. Sprawdz komunikat i instrukcje w WINDOWS_PL.md. Uzyj nowego folderu dla kazdego testu.
pause
exit /b 1
