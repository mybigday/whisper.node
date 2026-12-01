param (
  [string]$arch = "native",
  [string]$target = "default",
  [string]$toolchain = "clang-cl"
)

$ErrorActionPreference='Stop'

$hexagonSdkVersion = $env:HEXAGON_SDK_VERSION
if ($hexagonSdkVersion -eq $null) {
  $hexagonSdkVersion = "6.7.0.0"
}

$nativeArch = [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture

if ($arch -eq "native") {
  if ($nativeArch -eq "Arm64") {
    $arch = "arm64"
  } else {
    $arch = "x64"
  }
}

# install CUDA
if (($arch -eq "all" -or $arch -eq "x64") -and ($target -eq "all" -or $target -eq "cuda")) {
  if (-Not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    throw "nvcc.exe not found, please install CUDA"
  }
}

# CI runners start from an empty cache, where ccache only costs install time
if (-Not $env:CI -and -Not (Get-Command ccache -ErrorAction SilentlyContinue)) {
  choco install ccache -y
}

# Configure ccache for optimal performance
if (Get-Command ccache -ErrorAction SilentlyContinue) {
  ccache --set-config=max_size=5G
  ccache --set-config=compression=true
  ccache --set-config=compiler_check=content
  ccache -z  # Zero statistics
}

if ($toolchain -eq "mingw-clang") {
  $version = "20250528"
  if ($nativeArch -eq "X64") {
    $name = "llvm-mingw-${version}-ucrt-x86_64"
  } elseif ($nativeArch -eq "Arm64") {
    $name = "llvm-mingw-${version}-ucrt-aarch64"
  }
  Invoke-WebRequest -Uri "https://github.com/mstorsjo/llvm-mingw/releases/download/${version}/${name}.zip" -OutFile "llvm-mingw.zip"
  Expand-Archive -Path "llvm-mingw.zip" -DestinationPath .
  $env:Path += ";$(Resolve-Path $name\bin)"
  if ($env:GITHUB_PATH -ne $null) {
    Add-Content -Path $env:GITHUB_PATH -Value "$(Resolve-Path $name\bin)"
  }

  choco install ninja -y
}

if ($target -eq "snapdragon") {
  # Download Hexagon SDK
  $sdkPath = "externals/Hexagon_SDK"
  if (-Not (Test-Path $sdkPath)) {
    Write-Host "Downloading Hexagon SDK..."
    New-Item -ItemType Directory -Force -Path "externals" | Out-Null
    # Qualcomm's download site stops at 6.4.x; newer SDKs are published by snapdragon-toolchain
    Invoke-WebRequest -Uri "https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v$hexagonSdkVersion/hexagon-sdk-v$hexagonSdkVersion-arm64-wos.tar.xz" -OutFile "externals/Hexagon_SDK_wos.tar.xz"
    Write-Host "Extracting Hexagon SDK..."
    New-Item -ItemType Directory -Force -Path "externals/Hexagon_SDK/Hexagon_SDK" | Out-Null
    tar -xf "externals/Hexagon_SDK_wos.tar.xz" -C "externals/Hexagon_SDK/Hexagon_SDK"
  }

  . "externals/Hexagon_SDK/Hexagon_SDK/$hexagonSdkVersion/setup_sdk_env.ps1"
}
