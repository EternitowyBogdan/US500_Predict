@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto install
if not exist "inputs\legacy_slots.json" goto data
if exist "badanie_mw" goto exists
if exist "raport_mw" goto exists
if exist "SHA256.json" (
    "%PY%" -m scripts.integrity --manifest SHA256.json || goto error
)
if not exist "badanie_24" (
    "%PY%" -u -m scripts.fixed_pipeline inputs badanie_24 raport_24 --jobs 3 || goto error
)
"%PY%" -u -m scripts.mw_pipeline inputs badanie_24 badanie_mw raport_mw || goto error
echo Raport zapisano w raport_mw\US500_Markow_i_falki.html
pause
exit /b 0
:exists
echo Katalog juz istnieje. Uzyj nowego folderu dla kazdego testu.
goto error
:install
echo Uruchom najpierw 01_INSTALUJ.cmd.
goto error
:data
echo Wymagany jest folder inputs z prywatnego pakietu.
:error
echo Przerwano. Sprawdz komunikat i instrukcje w WINDOWS_PL.md.
pause
exit /b 1
