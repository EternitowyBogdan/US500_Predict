@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONHASHSEED=0"
set "PYTHONPATH="
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto install
if not exist "lab\seed\seed.json" goto data
if exist "SHA256.json" (
    "%PY%" -m scripts.integrity --manifest SHA256.json || goto error
)
if not exist "lab\trial01\completed.json" goto data
if not exist "stan" mkdir "stan" || goto error
if not exist "stan\shadow.sqlite" if exist "start\shadow.sqlite" (
    copy /-Y /B "start\shadow.sqlite" "stan\shadow.sqlite" >nul || goto error
)
set "FEED=%~1"
if not defined FEED set "FEED=stan\quotes"
if not exist "stan\quotes" mkdir "stan\quotes" || goto error
set "EOD="
if /I "%~2"=="PUBLIC_EOD" set "EOD=--public-eod"
echo SHADOW - 6 modeli + F6. Brak zlecen. Ctrl+C zatrzymuje odczyt.
echo Otworz stan\SHADOW.html po pierwszym zapisie.
"%PY%" -u -m scripts.shadow_live lab\seed stan --trial lab\trial01 --watch --feed "%FEED%" %EOD% || goto error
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
