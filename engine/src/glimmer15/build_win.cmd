@echo off
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"

where cl.exe >nul 2>&1
if errorlevel 1 (
  set "VSINSTALL="
  if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
  )
  if defined VSINSTALL if exist "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" (
    call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
  ) else if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
  ) else if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
  ) else (
    echo ERROR: Could not locate Visual Studio vcvars64.bat. Run from a Developer Command Prompt.
    exit /b 1
  )
)

if not defined NVCC (
  if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" (
    set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
  ) else (
    for /f "delims=" %%i in ('where nvcc.exe 2^>nul') do if not defined NVCC set "NVCC=%%i"
  )
)
if not defined NVCC (
  echo ERROR: Could not locate nvcc.exe. Set NVCC or CUDA_PATH to your CUDA 13.x toolkit.
  exit /b 1
)
echo Using NVCC: %NVCC%

if not exist build mkdir build

set "CXXFLAGS=/nologo /c /O2 /std:c++20 /EHsc /MD /openmp /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DWIN32_LEAN_AND_MEAN /I. /Ithird_party"
set "NVCCFLAGS=-arch=sm_86 -std=c++17 -O3 -I. -Ithird_party -Xcompiler="/EHsc /MD /openmp /Zc:preprocessor /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DWIN32_LEAN_AND_MEAN""

echo === Compiling host C++20 objects ===
if not exist build\loader.obj (cl %CXXFLAGS% glimmer\weights\loader.cpp /Fobuild\loader.obj || exit /b 1)
if not exist build\repack.obj (cl %CXXFLAGS% glimmer\weights\repack.cpp /Fobuild\repack.obj || exit /b 1)
if not exist build\control.obj (cl %CXXFLAGS% runner\control.cpp /Fobuild\control.obj || exit /b 1)
if not exist build\request.obj (cl %CXXFLAGS% runner\request.cpp /Fobuild\request.obj || exit /b 1)

echo === Compiling CUDA sm_86 objects ===
if not exist build\linear.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\kernels\linear.cu -o build\linear.obj || exit /b 1)
if not exist build\attn_prep.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\kernels\attn_prep.cu -o build\attn_prep.obj || exit /b 1)
if not exist build\attn_sm86.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\kernels\attn_sm86.cu -o build\attn_sm86.obj || exit /b 1)
if not exist build\norm_quant_sm86.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\kernels\norm_quant_sm86.cu -o build\norm_quant_sm86.obj || exit /b 1)
if not exist build\attention.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\prefill\attention.cu -o build\attention.obj || exit /b 1)
if not exist build\target_engine.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\target\target_engine.cu -o build\target_engine.obj || exit /b 1)
if not exist build\dflash_engine.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\draft\dflash_engine.cu -o build\dflash_engine.obj || exit /b 1)
if not exist build\spec_commit.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\draft\spec_commit.cu -o build\spec_commit.obj || exit /b 1)
if not exist build\selector_sm86.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\selector\selector_sm86.cu -o build\selector_sm86.obj || exit /b 1)
if not exist build\tp_collectives.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\tp\tp_collectives.cu -o build\tp_collectives.obj || exit /b 1)
if not exist build\pp_linear.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\prefill\linear.cu -o build\pp_linear.obj || exit /b 1)
if not exist build\pp_transport.obj ("%NVCC%" %NVCCFLAGS% -c glimmer\prefill\transport.cu -o build\pp_transport.obj || exit /b 1)

echo === Linking glimmer_runner.exe ===
"%NVCC%" %NVCCFLAGS% runner\glimmer_runner.cu ^
  build\loader.obj build\repack.obj build\control.obj build\request.obj ^
  build\linear.obj build\attn_prep.obj build\attn_sm86.obj build\norm_quant_sm86.obj ^
  build\attention.obj build\target_engine.obj build\dflash_engine.obj build\spec_commit.obj ^
  build\selector_sm86.obj build\tp_collectives.obj build\pp_linear.obj build\pp_transport.obj ^
  -lbcrypt -o build\glimmer_runner.exe || exit /b 1

dir build\glimmer_runner.exe
echo WIN_GLIMMER_BUILD_OK
