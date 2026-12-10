@echo off
rem Local LLM Lab start menu. Uses the bundled Python if present, otherwise the system Python.
chcp 65001 >nul
cd /d "%~dp0"
if exist "runtime\python\python.exe" (
  set "LAB_PY=runtime\python\python.exe"
) else (
  set "LAB_PY=python"
)
"%LAB_PY%" -m llm_lab.menu
pause
