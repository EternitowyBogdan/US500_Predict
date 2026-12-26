@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONHASHSEED=0"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"
set "BLIS_NUM_THREADS=1"
set "VECLIB_MAXIMUM_THREADS=1"
set "PYTHONPATH="
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto install
if not exist "lab\seed\seed.json" goto data
if exist "SHA256.json" (
    "%PY%" -m scripts.integrity --manifest SHA256.json || goto error
)
if not exist "lab\trial01\completed.json" goto data
set "DEST=kontrola\F6_%RANDOM%_%RANDOM%"
if exist "%DEST%" goto error
if /I "%~1"=="ALL" goto full
"%PY%" -u -m scripts.shadow_replay lab\seed lab\trial01 2026-12-24 "%DEST%" || goto error
goto ready
:full
echo Odtworzenie kazdej sesji z obcietymi swiecami moze trwac wiele godzin.
"%PY%" -u -m scripts.shadow_validate lab\seed lab\trial01 "%DEST%" --jobs 3 || goto error
:ready
echo Wynik w %DEST%.
pause
exit /b 0
:install
echo Uruchom najpierw 01_INSTALUJ.cmd w osobnym katalogu tej wersji.
pause
exit /b 1
:data
echo Brak prywatnej paczki danych SHADOW. Nie dodawaj danych do Git.
pause
exit /b 1
:error
echo BLOCKED - sprawdz dane, czas systemowy i integralnosc lokalnej paczki.
pause
exit /b 1
