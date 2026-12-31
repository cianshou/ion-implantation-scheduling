@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 (
    echo Could not open the DQIAM project folder.
    pause
    exit /b 1
)

set "DQIAM_OUTPUT="
set "DQIAM_STAGE=Finding Python with Matplotlib"
set "DQIAM_PYTHON=.venv\Scripts\python.exe"
"%DQIAM_PYTHON%" -c "import matplotlib" >nul 2>&1
if not errorlevel 1 goto :run
set "DQIAM_PYTHON=..\.venv\Scripts\python.exe"
"%DQIAM_PYTHON%" -c "import matplotlib" >nul 2>&1
if not errorlevel 1 goto :run
echo Set up Python and install requirements.txt using the Windows steps in README.md.
goto :failed

:run
set "DQIAM_STAGE=Creating the results folder"
for /f "delims=" %%D in ('%DQIAM_PYTHON% -c "from datetime import datetime; from pathlib import Path; from tempfile import mkdtemp; results = Path('results'); results.mkdir(exist_ok=True); timestamp = datetime.now().isoformat(timespec='seconds').replace(':', '-'); print(Path(mkdtemp(prefix='run_' + timestamp + '_', dir=results)).name)"') do set "DQIAM_OUTPUT=results\%%D"
if not defined DQIAM_OUTPUT goto :failed
echo Results: "%CD%\%DQIAM_OUTPUT%"

set "DQIAM_STAGE=Project verification"
echo.
echo Running project verification...
"%DQIAM_PYTHON%" verify_project.py
if errorlevel 1 goto :failed

set "DQIAM_STAGE=Semester experiments"
echo.
echo Running all nine methods and the weight sensitivity experiments...
"%DQIAM_PYTHON%" run_experiments.py --profile semester --output "%DQIAM_OUTPUT%\semester"
if errorlevel 1 goto :failed

set "DQIAM_STAGE=32,000-episode training"
echo.
echo Running long training for QRL, IQRL and DQIAM...
"%DQIAM_PYTHON%" run_experiments.py --profile long --methods QRL IQRL DQIAM --output "%DQIAM_OUTPUT%\long"
if errorlevel 1 goto :failed

set "DQIAM_STAGE=Semester and long-training results audit"
echo.
echo Auditing semester and long-training results...
"%DQIAM_PYTHON%" audit_results.py "%DQIAM_OUTPUT%\semester" "%DQIAM_OUTPUT%\long"
if errorlevel 1 goto :failed
if /i not "%~1"=="paper" goto :done

set "DQIAM_STAGE=Paper-budget experiments"
echo.
echo Running the expanded paper-budget experiments. This can take much longer.
"%DQIAM_PYTHON%" run_experiments.py --profile paper_budget --output "%DQIAM_OUTPUT%\paper_budget"
if errorlevel 1 goto :failed

set "DQIAM_STAGE=Paper-budget results audit"
echo.
echo Auditing the paper-budget results...
"%DQIAM_PYTHON%" audit_results.py "%DQIAM_OUTPUT%\paper_budget"
if errorlevel 1 goto :failed

:done
echo.
echo All selected experiments and audits passed.
echo Results: "%CD%\%DQIAM_OUTPUT%"
popd
pause
exit /b 0

:failed
echo.
echo Failed during: %DQIAM_STAGE%
if defined DQIAM_OUTPUT echo Results so far: "%CD%\%DQIAM_OUTPUT%"
popd
pause
exit /b 1
