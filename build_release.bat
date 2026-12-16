@echo off
cd /d "%~dp0"
pip install numpy pillow pyinstaller || exit /b 1
pyinstaller --noconfirm --onedir --name engine --distpath dist --workpath build_engine engine_src\cli.py || exit /b 1
call flutter build windows --release || exit /b 1
set OUT=build\windows\x64\runner\Release
xcopy /E /I /Y dist\engine "%OUT%\engine" || exit /b 1
xcopy /E /I /Y samples "%OUT%\samples" || exit /b 1
copy /Y README.md "%OUT%" || exit /b 1
echo Done: %OUT%
