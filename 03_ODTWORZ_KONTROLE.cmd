@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "wyniki_kontrola" goto fresh
".venv\Scripts\python.exe" -m scripts.laboratorium --run wyniki_kontrola --reference --phase check || goto changed
if exist "wyniki_kontrola\wynik\dashboard.html" goto done
if exist "wyniki_kontrola\test\receipt.json" goto report
if exist "wyniki_kontrola\opened.json" goto blocked
if exist "wyniki_kontrola\freeze.json" goto test
:fresh
".venv\Scripts\python.exe" -m scripts.laboratorium --run wyniki_kontrola --reference --phase all --jobs 3 || goto error
goto done
:test
".venv\Scripts\python.exe" -m scripts.laboratorium --run wyniki_kontrola --phase test --jobs 3 || goto error
goto done
:report
".venv\Scripts\python.exe" -m scripts.laboratorium --run wyniki_kontrola --phase report || goto error
:done
echo Obliczenia zakonczone. Raport jest w wyniki_kontrola\wynik\dashboard.html
pause
exit /b 0
:setup
echo Najpierw uruchom 01_INSTALUJ.cmd.
goto error
:changed
echo Nie mozna potwierdzic danych poprzedniego przebiegu. Uzyj nowego katalogu.
goto error
:blocked
echo Otwarto juz test, ale brak pelnego raportu. Zachowaj katalog do audytu.
:error
echo Nie dokonczono obliczen. Przeczytaj WINDOWS_PL.md.
pause
exit /b 1
