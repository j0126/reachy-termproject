@echo off
rem Reachy Cafe - Windows 시작 스크립트. 더블클릭하면 메뉴가 뜬다.
rem 명령으로도 실행: start_windows.bat 명령 [인자...]
rem   setup preflight kiosk ip mock    = 메뉴 1-5
rem   test spike calibrate sim llm     = 개발용 (README '고급 명령')
rem GStreamer는 pip 패키지(gstreamer-bundle)에 들어 있다. NVIDIA GPU가 있으면 GPU 음성 인식(cuda)을 함께 설치한다.
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "PATH=%USERPROFILE%\.local\bin;%PATH%"
if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"

if "%~1"=="" goto :menu
set "CMD=%~1"
set "ARGS="
shift
:collect
if "%~1"=="" goto :run
set ARGS=%ARGS% %1
shift
goto :collect

:run
call :dispatch %CMD%
exit /b %errorlevel%

:menu
echo.
echo  Reachy Cafe (Windows)
echo    1) 설치 (처음 한 번)
echo    2) 사전 점검 (로봇은 움직이지 않음)
echo    3) 키오스크 실행 (실제 로봇)
echo    4) IP 설정 (로봇 IP 찾기, 이 PC 주소 보기)
echo    5) 로봇 없이 실행 (화면과 대화만 체험)
echo    Enter) 끝
set "N="
set "C="
set "ARGS="
set /p N=번호:
if "%N%"=="" exit /b 0
if "%N%"=="1" set "C=setup"
if "%N%"=="2" set "C=preflight"
if "%N%"=="3" set "C=kiosk"
if "%N%"=="4" set "C=ip"
if "%N%"=="5" set "C=mock"
if not defined C (
  echo [reachy-cafe] 1-5 중에서 고르세요
  goto :menu
)
call :dispatch %C%
echo.
echo [reachy-cafe] 아무 키나 누르면 메뉴로 돌아갑니다
pause >nul
goto :menu

:dispatch
if /i "%~1"=="setup" goto :setup
if /i "%~1"=="preflight" (call :py tools\preflight.py --load-models %ARGS% & exit /b)
if /i "%~1"=="kiosk" (call :py -m reachy_cafe %ARGS% & exit /b)
if /i "%~1"=="ip" (call :py tools\ip_setup.py %ARGS% & exit /b)
if /i "%~1"=="mock" (call :py -m reachy_cafe --config config/dev_laptop.toml %ARGS% & exit /b)
if /i "%~1"=="test" (call :py -m pytest -q %ARGS% & exit /b)
if /i "%~1"=="spike" (call :py tools\spike_connection.py %ARGS% & exit /b)
if /i "%~1"=="calibrate" (call :py tools\spike_connection.py --skip audio --skip asr --skip motion --aim --calibrate %ARGS% & exit /b)
if /i "%~1"=="sim" (call :py tools\sim_check.py %ARGS% & exit /b)
if /i "%~1"=="llm" (call :py -m reachy_cafe.llm_server %ARGS% & exit /b)
echo [reachy-cafe] 모르는 명령: %~1  (setup preflight kiosk ip mock, 개발용: test spike calibrate sim llm)
exit /b 2

:py
if not exist "%PY%" (
  echo [reachy-cafe] 아직 설치하지 않았습니다. 먼저 메뉴 1^) 설치 ^(start_windows.bat setup^)
  exit /b 1
)
"%PY%" -X utf8 %*
exit /b

:setup
where uv >nul 2>nul
if errorlevel 1 (
  echo [reachy-cafe] uv^(파이썬 설치 도구^)가 없습니다. PowerShell을 열고 아래 한 줄을 붙여 넣어 설치한 뒤,
  echo [reachy-cafe] 이 창을 닫고 start_windows.bat을 다시 실행하세요:
  echo     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  exit /b 1
)
set "EXTRAS=dev,robot,speech,sim"
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  set "EXTRAS=dev,robot,speech,sim,cuda"
  echo [reachy-cafe] NVIDIA GPU 발견 - GPU 음성 인식^(cuda^) 포함
) else (
  echo [reachy-cafe] NVIDIA GPU 없음 - 음성 인식은 CPU에서 ^(자동 전환^)
)
if not exist "%PY%" (
  uv venv --python 3.12 .venv
  if errorlevel 1 (
    echo [reachy-cafe] 실패: .venv를 만들지 못했습니다
    exit /b 1
  )
)
uv pip install --python "%PY%" -e ".[%EXTRAS%]"
if errorlevel 1 (
  echo [reachy-cafe] 실패: 위 메시지를 보세요 ^(인터넷 연결, 프로젝트 폴더가 OneDrive 안인지^)
  exit /b 1
)
echo [reachy-cafe] 설치 끝. 다음: 2) 사전 점검. 로봇 IP가 192.168.0.15가 아니면 먼저 4) IP 설정
exit /b 0
