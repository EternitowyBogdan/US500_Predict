@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto install
if not exist "inputs\later\rv\provenance.json" goto data
if not exist "badanie_rv\study\scored.json" goto studies
if not exist "badanie_mw\replay.json" goto studies
if exist "badanie_grudzien" goto exists
if exist "raport_grudzien" goto exists
if exist "SHA256.json" (
    "%PY%" -m scripts.integrity --manifest SHA256.json || goto error
)
"%PY%" -u -m scripts.later_pipeline inputs badanie_24 badanie_mw badanie_rv badanie_grudzien raport_grudzien || goto error
echo Raport zapisano w raport_grudzien\US500_Grudzien.html
pause
exit /b 0
:exists
echo Katalog juz istnieje. Uzyj nowego folderu dla kazdego testu.
goto error
:install
echo Uruchom najpierw 01_INSTALUJ.cmd.
goto error
:studies
echo Uruchom najpierw 06_MARKOW_FALKI.cmd i 07_ZMIENNOSC.cmd.
goto error
:data
echo Wymagany jest folder inputs z prywatnego pakietu.
:error
echo Przerwano. Sprawdz komunikat i instrukcje w WINDOWS_PL.md.
pause
exit /b 1

