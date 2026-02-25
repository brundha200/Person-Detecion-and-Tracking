@echo off
:: ─────────────────────────────────────────────────────────────
:: START MONITORING SERVICE
:: ─────────────────────────────────────────────────────────────
echo.
echo Starting Entrance Monitoring Service...
echo Press Ctrl+C to stop.
echo.
python main.py --run
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Service exited with error code %errorlevel%
    pause
)
