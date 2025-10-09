@echo off
REM IP102 Pest Classification - Interactive Menu
REM Quick access to common commands

:menu
cls
echo ================================================================================
echo                    IP102 PEST CLASSIFICATION SYSTEM
echo                         Interactive Command Menu
echo ================================================================================
echo.
echo What would you like to do?
echo.
echo   [1] Verify Setup
echo   [2] Train Model
echo   [3] Evaluate Model
echo   [4] Full Pipeline (Verify + Train + Evaluate)
echo   [5] Show Configuration
echo   [6] Start TensorBoard
echo   [7] View Training Results
echo   [8] Open VS Code Workspace
echo   [9] Install/Reinstall Dependencies
echo   [0] Exit
echo.
echo ================================================================================

set /p choice="Enter your choice (0-9): "

if "%choice%"=="1" goto verify
if "%choice%"=="2" goto train
if "%choice%"=="3" goto evaluate
if "%choice%"=="4" goto full
if "%choice%"=="5" goto config
if "%choice%"=="6" goto tensorboard
if "%choice%"=="7" goto results
if "%choice%"=="8" goto vscode
if "%choice%"=="9" goto install
if "%choice%"=="0" goto exit
goto invalid

:verify
cls
echo ================================================================================
echo                           VERIFYING SETUP
echo ================================================================================
echo.
python test_setup.py
echo.
pause
goto menu

:train
cls
echo ================================================================================
echo                           TRAINING MODEL
echo ================================================================================
echo.
echo This will take 2-4 hours...
echo GPU should be at 80-90%% utilization during training.
echo.
set /p confirm="Continue? (y/n): "
if /i not "%confirm%"=="y" goto menu
echo.
python train.py
echo.
pause
goto menu

:evaluate
cls
echo ================================================================================
echo                          EVALUATING MODEL
echo ================================================================================
echo.
python evaluate.py
echo.
pause
goto menu

:full
cls
echo ================================================================================
echo                         FULL PIPELINE
echo ================================================================================
echo.
echo This will:
echo   1. Verify setup
echo   2. Train model (2-4 hours)
echo   3. Evaluate results
echo.
set /p confirm="Continue? (y/n): "
if /i not "%confirm%"=="y" goto menu
echo.
python run.py --full
echo.
pause
goto menu

:config
cls
echo ================================================================================
echo                          CONFIGURATION
echo ================================================================================
echo.
python config.py
echo.
pause
goto menu

:tensorboard
cls
echo ================================================================================
echo                          TENSORBOARD
echo ================================================================================
echo.
echo Starting TensorBoard...
echo Open your browser to: http://localhost:6006
echo.
echo Press Ctrl+C to stop TensorBoard
echo.
start "" tensorboard --logdir=D:\Thesis-I\Dataset\logs
echo.
echo TensorBoard started in new window.
echo.
pause
goto menu

:results
cls
echo ================================================================================
echo                          TRAINING RESULTS
echo ================================================================================
echo.
echo Opening results folder...
echo.
start "" explorer "D:\Thesis-I\Dataset\results"
echo.
echo Results folder opened.
echo.
if exist "D:\Thesis-I\Dataset\results\metrics.txt" (
    echo.
    echo === LATEST METRICS ===
    type "D:\Thesis-I\Dataset\results\metrics.txt"
    echo.
)
pause
goto menu

:vscode
cls
echo ================================================================================
echo                          OPENING VS CODE
echo ================================================================================
echo.
echo Opening workspace in VS Code...
echo.
code ip102-classifier.code-workspace
if errorlevel 1 (
    echo.
    echo Error: VS Code not found or not in PATH
    echo Please install VS Code or open the workspace file manually.
    echo.
) else (
    echo.
    echo Workspace opened in VS Code.
    echo.
)
pause
goto menu

:install
cls
echo ================================================================================
echo                     INSTALL/REINSTALL DEPENDENCIES
echo ================================================================================
echo.
echo This will reinstall all required packages.
echo.
set /p confirm="Continue? (y/n): "
if /i not "%confirm%"=="y" goto menu
echo.
pip install -r requirements.txt --force-reinstall
echo.
echo Installation complete!
echo.
pause
goto menu

:invalid
cls
echo.
echo Invalid choice. Please enter a number between 0 and 9.
echo.
pause
goto menu

:exit
cls
echo.
echo ================================================================================
echo                          Thank you for using
echo                    IP102 Pest Classification System
echo ================================================================================
echo.
echo For help:
echo   - Quick Start: QUICK_START.md
echo   - Setup Guide: SETUP_GUIDE.md
echo   - Full Docs: README.md
echo.
echo To run this menu again: menu.bat
echo.
pause
exit
