@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto install
if not exist "raport_24\delivery.json" goto studies
if not exist "raport_mw\delivery.json" goto studies
if not exist "raport_rv\RV_raport.json" goto studies
if not exist "raport_rv2\RV2_raport.json" goto studies
if not exist "badanie_grudzien\scored.json" goto studies
if not exist "raport_grudzien\US500_Grudzien.html" goto studies
if exist "pulpit" goto exists
if exist "SHA256.json" (
    "%PY%" -m scripts.integrity --manifest SHA256.json || goto error
)
"%PY%" -u -m scripts.research_hub raport_24 raport_mw raport_rv raport_rv2 raport_grudzien badanie_grudzien pulpit || goto error
echo Raport zapisano w pulpit\ALPHA_FOUNDRY.html
pause
exit /b 0
:exists
echo Katalog pulpit juz istnieje. Uzyj nowego folderu dla kazdego testu.
goto error
:install
echo Uruchom najpierw 01_INSTALUJ.cmd.
goto error
:studies
echo Uruchom najpierw badania 06, 07, 08 i 09.
:error
echo Przerwano. Sprawdz komunikat i instrukcje w WINDOWS_PL.md.
pause
exit /b 1
