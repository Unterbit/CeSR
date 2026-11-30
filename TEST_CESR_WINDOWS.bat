@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run install_windows.bat first.
  pause
  exit /b 1
)
echo Creating a public benchmark CSV. This is a software demonstration, not a clinical tool.
.venv\Scripts\python.exe scripts\make_classification_demo.py
if errorlevel 1 goto failed
.venv\Scripts\python.exe cesr.py goal --goal "classifier with 95%% sensitivity and 90%% specificity" --data benchmarks\cesr_breast_demo.csv --target diagnosis --positive-label 0 --input-kind tabular --backends adaptive,sklearn --adaptive-trials 6 --adaptive-seconds 30 --out reports\cesr_demo
if errorlevel 1 goto failed
echo Search completed. Check the output folder printed above for summary.json with validation and test results.
echo A successful program run does not guarantee that the requested performance was achieved.
pause
exit /b 0
:failed
echo The demo failed. Read the error above and consult README_CESR.md.
pause
exit /b 1
