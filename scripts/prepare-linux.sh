#!/bin/bash

set -e

function run_as_root() {
  if [ $UID -ne 0 ]; then
    sudo -E $@
  else
    $@
  fi
}

export DEBIAN_FRONTEND=noninteractive

ARCH=${ARCH:-$(uname -m)}
TARGET=${TARGET:-"default"}

HEXAGON_SDK_VERSION=${HEXAGON_SDK_VERSION:-"6.7.0.0"}

while [[ "$#" -gt 0 ]]; do
  case $1 in
    -a|--arch) ARCH="$2"; shift ;;
    -t|--target) TARGET="$2"; shift ;;
    *) echo "Unknown parameter passed: $1"; exit 1 ;;
  esac
  shift
done

run_as_root apt-get update

if [ $TARGET == "snapdragon" ]; then
  # Snapdragon (Hexagon NPU) is cross-compiled for arm64 with GCC; the HTP
  # skels are built by the Hexagon SDK toolchain.
  run_as_root apt-get install -qy lsb-release wget llvm clang lld cmake ninja-build libomp-dev ccache unzip gcc-aarch64-linux-gnu g++-aarch64-linux-gnu binutils-aarch64-linux-gnu

  # Download and extract Hexagon SDK
  if [ ! -d "externals/Hexagon_SDK" ]; then
    echo "Downloading Hexagon SDK..."
    mkdir -p externals
    # Qualcomm's download site stops at 6.4.x; newer SDKs (tools 21.x, needed for
    # ggml-hexagon's toolv21 / HTP v85 skels) are published by snapdragon-toolchain
    wget -O externals/Hexagon_SDK_lnx.tar.xz https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v$HEXAGON_SDK_VERSION/hexagon-sdk-v$HEXAGON_SDK_VERSION-amd64-lnx.tar.xz
    echo "Extracting Hexagon SDK..."
    mkdir -p externals/Hexagon_SDK/Hexagon_SDK
    tar -xJf externals/Hexagon_SDK_lnx.tar.xz -C externals/Hexagon_SDK/Hexagon_SDK
  fi

  # The SDK env script rebuilds qaic with `make`, which fails on SDKs that
  # ship only the prebuilt binary; don't let that abort the build
  set +e
  source externals/Hexagon_SDK/Hexagon_SDK/$HEXAGON_SDK_VERSION/setup_sdk_env.source
  set -e
else
  run_as_root apt-get install -qy lsb-release wget llvm clang lld cmake ninja-build libomp-dev ccache
fi
