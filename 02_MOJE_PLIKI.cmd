@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
if not exist ".venv\Scripts\python.exe" goto setup
if exist "wyniki_moje\wynik\dashboard.html" goto done
if exist "wyniki_moje\test\receipt.json" goto report
if exist "wyniki_moje\opened.json" goto blocked
if exist "wyniki_moje\freeze.json" goto test
".venv\Scripts\python.exe" -m scripts.laboratorium --run wyniki_moje --input wejscie --phase all --jobs 3 || goto error
goto done
:test
".venv\Scripts\python.exe" -m scripts.laboratorium --run wyniki_moje --phase test --jobs 3 || goto error
goto done
:report
".venv\Scripts\python.exe" -m scripts.laboratorium --run wyniki_moje --phase report || goto error
:done
echo Obliczenia zakonczone. Raport jest w wyniki_moje\wynik\dashboard.html
pause
exit /b 0
:setup
echo Najpierw uruchom 01_INSTALUJ.cmd.
goto error
:blocked
echo Otwarto juz test, ale brak pelnego raportu. Zachowaj katalog do audytu.
:error
echo Nie dokonczono obliczen. Przeczytaj WINDOWS_PL.md.
pause
exit /b 1
