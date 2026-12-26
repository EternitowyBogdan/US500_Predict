@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
if exist ".venv\Scripts\python.exe" goto verify
py -3.12 -c "import struct; assert struct.calcsize('P')==8" || goto error
py -3.12 -m venv .venv || goto error
:verify
".venv\Scripts\python.exe" -c "import sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8" || goto error
set "WHEELS="
if exist "kola\*.whl" set "WHEELS=--no-index --find-links=kola"
".venv\Scripts\python.exe" -m pip install %WHEELS% --only-binary=:all: --no-deps --require-hashes -r windows.lock -r windows-research.lock -r windows-rv.lock || goto error
".venv\Scripts\python.exe" -m pip check || goto error
".venv\Scripts\python.exe" -c "import xgboost,catboost,hmmlearn,lightgbm,pywt,arch,statsmodels,patsy; from us500.lock import env; print(env())" || goto error
".venv\Scripts\python.exe" -m pytest -q -p no:cacheprovider || goto error
echo Srodowisko gotowe.
pause
exit /b 0
:error
echo Nie udalo sie zainstalowac lub sprawdzic zaleznosci. Przeczytaj WINDOWS_PL.md.
pause
exit /b 1
