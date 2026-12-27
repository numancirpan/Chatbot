@echo off
rem Hakem bekcisini acar (tests\hakem_bekci.py). Ornek: hakem.cmd --deneme
cd /d "%~dp0"
".venv\Scripts\python.exe" "tests\hakem_bekci.py" %*
pause
