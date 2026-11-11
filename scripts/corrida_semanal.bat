@echo off
rem Corrida semanal completa del pipeline, para el Programador de tareas de Windows.
rem Deja el log en runs\<fecha>\pipeline.log y devuelve el código de salida del pipeline.
rem Antes de cada corrida, cargar el EMBI del día en config\config.yaml (prima_pais.AR).
setlocal
if not defined GF_PYTHON set "GF_PYTHON=python"
cd /d "%~dp0.."
for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set "FECHA=%%d"
if not exist "runs\%FECHA%" mkdir "runs\%FECHA%"
set "LOG=runs\%FECHA%\pipeline.log"
set "PYTHONIOENCODING=utf-8"
echo inicio %DATE% %TIME% > "%LOG%"
call "%GF_PYTHON%" -u pipeline.py --fecha %FECHA% >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
echo fin %DATE% %TIME% rc=%RC% >> "%LOG%"
exit /b %RC%
