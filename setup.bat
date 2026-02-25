@echo off
:: ═══════════════════════════════════════════════════════════════
::  TARGETED ENTRANCE MONITORING SYSTEM - Setup Script (Windows)
::  Run this ONCE to install all dependencies
:: ═══════════════════════════════════════════════════════════════

echo.
echo ============================================================
echo   ENTRANCE MONITORING SYSTEM - SETUP
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.10+ from python.org
    pause
    exit /b 1
)

echo [1/6] Checking Python version...
python --version

:: Check pip
pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] pip not found.
    pause
    exit /b 1
)

echo.
echo [2/6] Installing PyTorch with CUDA 12.1 support...
echo (This may take several minutes - ~2GB download)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
if %errorlevel% neq 0 (
    echo [WARNING] GPU PyTorch install failed. Trying CPU version...
    pip install torch torchvision
)

echo.
echo [3/6] Installing core requirements...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install requirements
    pause
    exit /b 1
)

echo.
echo [4/6] Verifying GPU availability...
python -c "import torch; gpu=torch.cuda.is_available(); print('[OK] GPU CUDA available: '+str(gpu)); print('[OK] Device: '+torch.cuda.get_device_name(0) if gpu else '[WARNING] No GPU found, will use CPU')"

echo.
echo [5/6] Creating required directories...
mkdir logs 2>nul
mkdir enrolled_faces 2>nul
mkdir models 2>nul
mkdir enrolled_photos 2>nul
echo Directories created.

echo.
echo [6/6] Testing insightface model download...
python -c "from insightface.app import FaceAnalysis; app=FaceAnalysis(name='buffalo_l'); app.prepare(ctx_id=0, det_size=(640,640)); print('[OK] InsightFace model ready')" 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] InsightFace model download may have failed. Check internet connection.
)

echo.
echo ============================================================
echo   SETUP COMPLETE
echo.
echo   Next Steps:
echo   1. Edit config/settings.yaml with your camera RTSP URL
echo   2. Edit config/settings.yaml with the employee name
echo   3. Add employee photos to: enrolled_photos\
echo   4. Run: python main.py --enroll --name "John Doe" --images enrolled_photos\
echo   5. Test camera: python main.py --test-camera
echo   6. Start monitor: python main.py --run
echo ============================================================
echo.
pause
