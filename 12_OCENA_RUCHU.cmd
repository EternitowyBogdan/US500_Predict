@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHASHSEED=0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto install
if not exist "inputs\day26\definitions.json" goto data
if not exist "inputs\later\rv\blind.csv" goto data
if exist "SHA256.json" (
    "%PY%" -m scripts.integrity --manifest SHA256.json || goto error
)
"%PY%" -u -m scripts.product24 inputs wynik_24h --jobs 3 || goto error
echo Pulpit offline zapisano w wynik_24h\US500_24H_2026.html
pause
exit /b 0
:install
echo Najpierw uruchom 01_INSTALUJ.cmd.
goto error
:data
echo Do odtworzenia badania potrzebny jest folder inputs z prywatnego wydania.
:error
echo Przerwano. Sprawdz komunikat i instrukcje w pliku WINDOWS_PL.md.
pause
exit /b 1
