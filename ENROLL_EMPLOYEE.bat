@echo off
:: ─────────────────────────────────────────────────────────────
:: ENROLL EMPLOYEE FACE
:: ─────────────────────────────────────────────────────────────
echo.
echo ============================================================
echo   EMPLOYEE FACE ENROLLMENT
echo ============================================================
echo.
echo Instructions:
echo   1. Place 5-15 clear photos of the employee in a folder
echo   2. Photos should show face from different angles
echo   3. Avoid blurry or dark photos
echo   4. Include photos taken from above (similar to camera angle)
echo.

set /p EMPLOYEE_NAME="Enter employee full name: "
set /p PHOTOS_FOLDER="Enter path to photos folder (e.g. C:\Photos\john): "

echo.
echo Enrolling: %EMPLOYEE_NAME%
echo Photos:    %PHOTOS_FOLDER%
echo.

python main.py --enroll --name "%EMPLOYEE_NAME%" --images "%PHOTOS_FOLDER%"

if %errorlevel% equ 0 (
    echo.
    echo [SUCCESS] Enrollment complete for: %EMPLOYEE_NAME%
    echo You can now start the monitoring service.
) else (
    echo.
    echo [FAILED] Enrollment failed. Check the logs for details.
)

pause
