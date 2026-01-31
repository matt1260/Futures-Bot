@echo off
title Binance Futures Trading Bot - Live Trading
color 0A

echo ========================================
echo BINANCE FUTURES TRADING BOT
echo Live Trading Mode
echo ========================================
echo.
echo Starting live trading bot...
echo Press Ctrl+C to stop the bot
echo.

REM Activate Python environment if needed (uncomment if using virtual environment)
REM call venv\Scripts\activate.bat

REM Run the live trading bot with auto-confirm
python main.py live --auto-confirm

echo.
echo Trading bot stopped.
pause
