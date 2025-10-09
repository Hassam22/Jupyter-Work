@echo off
REM IP102 Pest Classification - Windows Installation Script
REM This script sets up the environment and installs all dependencies

echo ================================================================================
echo                    IP102 PEST CLASSIFICATION SYSTEM
echo                          Installation Script
echo ================================================================================
echo.

REM Check Python installation
echo [1/5] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

python --version
echo Python is installed!
echo.

REM Check CUDA/GPU
echo [2/5] Checking CUDA/GPU availability...
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')" 2>nul
if errorlevel 1 (
    echo PyTorch not installed yet, will install in next step...
) else (
    echo GPU check complete!
)
echo.

REM Create virtual environment (optional)
echo [3/5] Would you like to create a virtual environment? (Recommended)
set /p CREATE_VENV="Create venv? (y/n): "
if /i "%CREATE_VENV%"=="y" (
    echo Creating virtual environment...
    python -m venv venv
    call venv\Scripts\activate.bat
    echo Virtual environment created and activated!
) else (
    echo Skipping virtual environment creation...
)
echo.

REM Install PyTorch with CUDA
echo [4/5] Installing PyTorch with CUDA support...
echo This may take a few minutes...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 (
    echo ERROR: Failed to install PyTorch
    pause
    exit /b 1
)
echo PyTorch installed successfully!
echo.

REM Install other requirements
echo [5/5] Installing other dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install requirements
    pause
    exit /b 1
)
echo All dependencies installed successfully!
echo.

REM Create necessary directories
echo Creating required directories...
mkdir "D:\Thesis-I\Dataset\models" 2>nul
mkdir "D:\Thesis-I\Dataset\logs" 2>nul
mkdir "D:\Thesis-I\Dataset\results" 2>nul
echo Directories created!
echo.

REM Verify installation
echo ================================================================================
echo                          INSTALLATION COMPLETE!
echo ================================================================================
echo.
echo Running setup verification...
echo.
python test_setup.py
echo.

echo ================================================================================
echo                              NEXT STEPS
echo ================================================================================
echo.
echo 1. Verify that all checks passed above
echo 2. If you created a venv, activate it: venv\Scripts\activate
echo 3. Run training: python run.py --full
echo    OR use the menu: python run.py
echo.
echo For help: python run.py --help
echo.
echo ================================================================================
pause
