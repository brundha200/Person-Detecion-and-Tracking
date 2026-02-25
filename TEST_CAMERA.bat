@echo off
:: ─────────────────────────────────────────────────────────────
:: TEST CAMERA CONNECTION
:: ─────────────────────────────────────────────────────────────
echo.
echo Testing camera connection from config/settings.yaml...
echo.
python main.py --test-camera
echo.
pause
