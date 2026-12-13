#!/usr/bin/env bash
# Chinook one-command installer: checks the toolchain, builds the prefixed CPU ggml helper (CPU vision), configures
# CMake for this machine's GPUs, builds llama-server plus the two self-tests, runs the tests and prints the launch line.
#
# usage: ./tools/install.sh [options]
#   --cuda | --hip            backend (default: auto: CUDA when nvidia-smi works and nvcc is found, else ROCm HIP)
#   --arch <arch>             GPU arch: sm_70 / 70 / 7.0 (CUDA) or gfx1030 (HIP); several as "70;86" or "gfx1030;gfx1100"
#                             (default: auto from nvidia-smi --query-gpu=compute_cap or rocminfo)
#   --model-family <family>   qwen4 (default) | flash_next_coder | flash_next  (the core engine's FNFL_MODEL; qwen35,
#                             gemma4 and the others are dispatched at load whatever this is)
#   --build-dir <dir>         default: build-chinook-<cuda|hip>[-fn|-fn-coder]
#   --jobs <N>                parallel build jobs (default: nproc)
#   --skip-tests              skip the post-build tests
#   --dry-run                 detect and print every command, run nothing
#   -h | --help               this text
#
# Environment: ROCM_PATH (default /opt/rocm), FNFL_GGML_DIR (a prefixed ggml already built elsewhere).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BACKEND=""
ARCH=""
FAMILY="qwen4"
BUILD_DIR=""
JOBS="$(nproc 2>/dev/null || echo 4)"
SKIP_TESTS=0
DRY_RUN=0
ROCM="${ROCM_PATH:-/opt/rocm}"

c_bold=""; c_red=""; c_grn=""; c_yel=""; c_off=""
if [[ -t 1 ]]; then
    c_bold=$'\e[1m'; c_red=$'\e[31m'; c_grn=$'\e[32m'; c_yel=$'\e[33m'; c_off=$'\e[0m'
fi
step() { printf '\n%s==> %s%s\n' "$c_bold" "$*" "$c_off"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '%swarning:%s %s\n' "$c_yel" "$c_off" "$*" >&2; }
die()  { printf '%serror:%s %s\n' "$c_red" "$c_off" "$*" >&2; exit 1; }
usage() { sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

# run a command, or only print it with --dry-run
run() {
    printf '    %s+%s' "$c_bold" "$c_off"
    printf ' %q' "$@"
    printf '\n'
    if [[ "$DRY_RUN" == 0 ]]; then
        "$@"
    fi
}

need_arg() { [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 needs a value"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda) BACKEND=cuda ;;
        --hip | --rocm) BACKEND=hip ;;
        --arch) need_arg "$@"; ARCH="$2"; shift ;;
        --arch=*) ARCH="${1#*=}" ;;
        --model-family) need_arg "$@"; FAMILY="$2"; shift ;;
        --model-family=*) FAMILY="${1#*=}" ;;
        --build-dir) need_arg "$@"; BUILD_DIR="$2"; shift ;;
        --build-dir=*) BUILD_DIR="${1#*=}" ;;
        --jobs | -j) need_arg "$@"; JOBS="$2"; shift ;;
        --jobs=*) JOBS="${1#*=}" ;;
        --skip-tests) SKIP_TESTS=1 ;;
        --dry-run) DRY_RUN=1 ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
    shift
done

case "$FAMILY" in
    qwen4 | flash_next | flash_next_coder) ;;
    *) die "--model-family must be qwen4, flash_next_coder or flash_next (got: $FAMILY)" ;;
esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer (got: $JOBS)"

have() { command -v "$1" >/dev/null 2>&1; }

# Pick up standard CUDA toolkit locations even in non-login shells where /usr/local/cuda*/bin isn't in PATH.
if ! have nvcc; then
    for _cbin in /usr/local/cuda/bin /usr/local/cuda-*/bin; do
        if [[ -x "$_cbin/nvcc" ]]; then
            PATH="$_cbin:$PATH"
        fi
    done
    export PATH
fi

# ---------------------------------------------------------------------------------------------------------------
step "Detecting the GPU backend and architecture"

cuda_ok() { have nvcc && have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; }
hip_ok() { have hipcc || [[ -x "$ROCM/bin/hipcc" ]] || have rocminfo || [[ -x "$ROCM/bin/rocminfo" ]]; }
rocminfo_bin() { if have rocminfo; then echo rocminfo; else echo "$ROCM/bin/rocminfo"; fi; }

if [[ -z "$BACKEND" ]]; then
    if cuda_ok; then
        BACKEND=cuda
        info "auto: CUDA (nvidia-smi sees a GPU, nvcc found)"
    elif hip_ok; then
        BACKEND=hip
        info "auto: ROCm HIP (hipcc/rocminfo found${ROCM:+ under $ROCM})"
    else
        die "no GPU toolchain found: install the CUDA toolkit (nvcc) or ROCm (hipcc), or pass --cuda / --hip"
    fi
else
    info "backend: $BACKEND (from the command line)"
fi

# normalize an arch list: CUDA to compute capabilities "70;86", HIP to "gfx1030;gfx1100"
norm_arch() {
    local out=() a
    IFS=';, ' read -r -a parts <<<"$1"
    for a in "${parts[@]}"; do
        [[ -z "$a" ]] && continue
        if [[ "$BACKEND" == cuda ]]; then
            a="${a#sm_}"; a="${a#compute_}"; a="${a//./}"
            [[ "$a" =~ ^[0-9]{2,3}[af]?$ ]] || die "not a CUDA arch: $a (expected sm_70, 70 or 7.0)"
        else
            [[ "$a" =~ ^gfx[0-9a-f]+$ ]] || die "not a HIP arch: $a (expected e.g. gfx1030)"
        fi
        [[ " ${out[*]-} " == *" $a "* ]] || out+=("$a")
    done
    [[ ${#out[@]} -gt 0 ]] || die "empty --arch"
    local IFS=';'
    echo "${out[*]}"
}

if [[ -z "$ARCH" ]]; then
    if [[ "$BACKEND" == cuda ]]; then
        ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u | paste -sd';' || true)"
        [[ -n "$ARCH" ]] || die "could not read the compute capability from nvidia-smi; pass --arch sm_70 (or yours)"
    else
        ARCH="$("$(rocminfo_bin)" 2>/dev/null | grep -oE '^\s*Name:\s+gfx[0-9a-f]+' | grep -oE 'gfx[0-9a-f]+' | sort -u | paste -sd';' || true)"
        [[ -n "$ARCH" ]] || die "could not read the GPU arch from rocminfo; pass --arch gfx1030 (or yours)"
    fi
    ARCH="$(norm_arch "$ARCH")"
    info "auto arch: $ARCH"
else
    ARCH="$(norm_arch "$ARCH")"
    info "arch: $ARCH (from the command line)"
fi

if [[ -z "$BUILD_DIR" ]]; then
    case "$FAMILY" in
        qwen4) BUILD_DIR="build-chinook-$BACKEND" ;;
        flash_next) BUILD_DIR="build-chinook-$BACKEND-fn" ;;
        flash_next_coder) BUILD_DIR="build-chinook-$BACKEND-fn-coder" ;;
    esac
fi
[[ "$BUILD_DIR" = /* ]] || BUILD_DIR="$ROOT/$BUILD_DIR"
info "model family: $FAMILY   build dir: $BUILD_DIR   jobs: $JOBS"

# ---------------------------------------------------------------------------------------------------------------
step "Step 1/6: Checking the build tools"

DISTRO=""
if [[ -r /etc/os-release ]]; then
    DISTRO="$(. /etc/os-release && echo "${ID:-} ${ID_LIKE:-}")"
fi
# the install hint for a missing tool on this distro
hint() {
    local tool="$1" arch_pkg deb_pkg rpm_pkg
    case "$tool" in
        cmake) arch_pkg=cmake; deb_pkg=cmake; rpm_pkg=cmake ;;
        ninja/make) arch_pkg=ninja; deb_pkg=ninja-build; rpm_pkg=ninja-build ;;
        python3) arch_pkg=python; deb_pkg=python3; rpm_pkg=python3 ;;
        git) arch_pkg=git; deb_pkg=git; rpm_pkg=git ;;
        pkg-config) arch_pkg=pkgconf; deb_pkg=pkg-config; rpm_pkg=pkgconf-pkg-config ;;
        ucx) arch_pkg=openucx; deb_pkg=libucx-dev; rpm_pkg=ucx-devel ;;
        nm/objcopy) arch_pkg=binutils; deb_pkg=binutils; rpm_pkg=binutils ;;
        c++) arch_pkg=base-devel; deb_pkg=build-essential; rpm_pkg=gcc-c++ ;;
        nvcc) echo "install the CUDA toolkit 12.x (https://developer.nvidia.com/cuda-downloads) and add its bin/ to PATH"; return ;;
        hipcc) echo "install ROCm (Arch: pacman -S rocm-hip-sdk rocminfo; Ubuntu: https://rocm.docs.amd.com, amdgpu-install --usecase=rocm)"; return ;;
        *) echo "install $tool"; return ;;
    esac
    case " $DISTRO " in
        *" arch "*) echo "sudo pacman -S --needed $arch_pkg" ;;
        *" debian "* | *" ubuntu "*) echo "sudo apt install $deb_pkg" ;;
        *" fedora "* | *" rhel "*) echo "sudo dnf install $rpm_pkg" ;;
        *) echo "install the '$deb_pkg' package (Debian name) with your package manager" ;;
    esac
}

missing=()
have cmake || missing+=(cmake)
have python3 || missing+=(python3)
have git || missing+=(git)
have c++ || have g++ || missing+=(c++)
{ have nm && have objcopy; } || missing+=(nm/objcopy)
have pkg-config || have pkgconf || missing+=(pkg-config)
if have pkg-config && ! pkg-config --exists ucx 2>/dev/null; then
    missing+=(ucx)
fi
GENERATOR=""
if have ninja; then
    GENERATOR="Ninja"
elif have make; then
    GENERATOR="Unix Makefiles"
else
    missing+=(ninja/make)
fi
if [[ "$BACKEND" == cuda ]]; then
    have nvcc || missing+=(nvcc)
else
    { have hipcc || [[ -x "$ROCM/bin/hipcc" ]]; } || missing+=(hipcc)
fi

if [[ ${#missing[@]} -gt 0 ]]; then
    for t in "${missing[@]}"; do
        printf '    %smissing%s %-11s -> %s\n' "$c_red" "$c_off" "$t" "$(hint "$t")"
    done
    if [[ "$DRY_RUN" == 1 ]]; then
        warn "dry run: continuing past the missing tools above"
    else
        die "install the missing tools above and run ./tools/install.sh again"
    fi
else
    info "cmake $(cmake --version | head -1 | awk '{print $3}'), ${GENERATOR:-?}, python3, git, $([[ "$BACKEND" == cuda ]] && echo "nvcc" || echo "hipcc") ok"
fi

# a build dir configured before keeps its generator (CMake refuses to switch)
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    prev="$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' "$BUILD_DIR/CMakeCache.txt")"
    if [[ -n "$prev" && "$prev" != "$GENERATOR" ]]; then
        info "reusing $BUILD_DIR's generator: $prev"
        GENERATOR="$prev"
    fi
fi

# ---------------------------------------------------------------------------------------------------------------
step "Step 2/6: The prefixed CPU ggml helper (CPU vision)"

# the libraries and the headers (an interrupted build-ggml-cpu.sh can leave the archives without include/)
ggml_ok() { [[ -f "$1/lib/libggml.a" && -f "$1/lib/libggml-cpu.a" && -f "$1/lib/libggml-base.a" && -f "$1/include/fnflggml/ggml.h" ]]; }
GGML_DIR=""
for cand in "${FNFL_GGML_DIR:-}" "$ROOT/build-fnflggml" "$BUILD_DIR/fnflggml"; do
    if [[ -n "$cand" ]] && ggml_ok "$cand"; then
        GGML_DIR="$cand"
        break
    fi
done
if [[ -n "$GGML_DIR" ]]; then
    info "already built: $GGML_DIR"
else
    GGML_DIR="$ROOT/build-fnflggml"
    run ./tools/build-ggml-cpu.sh "$GGML_DIR"
fi

# ---------------------------------------------------------------------------------------------------------------
step "Step 3/6: Configuring CMake ($BACKEND, $ARCH, FNFL_MODEL=$FAMILY)"

cfg=(cmake -S "$ROOT" -B "$BUILD_DIR" -G "${GENERATOR:-Unix Makefiles}"
     -DCMAKE_BUILD_TYPE=Release
     -DFNFL_MODEL="$FAMILY"
     -DLLAMA_BUILD_UI=OFF
     -DLLAMA_USE_PREBUILT_UI=OFF
     -DFNFL_GGML_DIR="$GGML_DIR")
envp=()
if [[ "$BACKEND" == hip ]]; then
    # ROCM_PATH and --rocm-path keep Clang from mis-detecting /opt/rocm/lib/lib (Arch, ROCm 7.2+)
    envp=(env ROCM_PATH="$ROCM" HIP_PATH="$ROCM")
    [[ ":$PATH:" == *":$ROCM/bin:"* ]] || envp+=(PATH="$ROCM/bin:$PATH")
    cfg+=(-DFNFL_HIP=ON
          -DCMAKE_HIP_ARCHITECTURES="$ARCH"
          -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM -L$ROCM/lib")
else
    cfg+=(-DFNFL_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES="$ARCH")
    # CUDA 12.x's nvcc rejects newer host compilers: use gcc-14 when the default gcc is newer and gcc-14 is installed
    nvcc_major="$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p' | head -1 || true)"
    gcc_major="$(gcc -dumpversion 2>/dev/null | cut -d. -f1 || true)"
    if [[ "$nvcc_major" == 12 && -n "$gcc_major" && "$gcc_major" -gt 14 ]] && have gcc-14 && have g++-14; then
        info "CUDA 12.x with gcc $gcc_major: building with gcc-14/g++-14"
        cfg+=(-DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14)
    elif [[ "$nvcc_major" == 12 && -n "$gcc_major" && "$gcc_major" -gt 14 ]]; then
        warn "CUDA 12.x with gcc $gcc_major and no gcc-14: nvcc may refuse the host compiler (install gcc-14)"
    fi
fi
run ${envp[@]+"${envp[@]}"} "${cfg[@]}"

# ---------------------------------------------------------------------------------------------------------------
step "Step 4/6: Building llama-server, fnfl-adaptive-test, fnfl-host-decode-test, fnfl-lora-test, fnfl-ple-host-test, fnfl-safety"

run ${envp[@]+"${envp[@]}"} cmake --build "$BUILD_DIR" --target llama-server fnfl-adaptive-test fnfl-host-decode-test fnfl-lora-test fnfl-ple-host-test fnfl-safety -j "$JOBS"

# ---------------------------------------------------------------------------------------------------------------
step "Step 5/6: Self-tests"

if [[ "$SKIP_TESTS" == 1 ]]; then
    info "skipped (--skip-tests)"
else
    run "$BUILD_DIR/bin/fnfl-adaptive-test"
    run "$BUILD_DIR/bin/fnfl-host-decode-test"
    run "$BUILD_DIR/bin/fnfl-lora-test"
    run "$BUILD_DIR/bin/fnfl-ple-host-test"
    run "$BUILD_DIR/bin/fnfl-safety" state-blob-test
fi

# ---------------------------------------------------------------------------------------------------------------
step "Step 6/6: Ready"

SERVER="$BUILD_DIR/bin/llama-server"
REL="${SERVER#"$ROOT"/}"
[[ "$REL" == "$SERVER" ]] || REL="./$REL"
envline=""
[[ "$BACKEND" == hip ]] && envline="HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0 "

if [[ "$DRY_RUN" == 1 ]]; then
    printf '%sDry run done%s: nothing was built. Drop --dry-run to install.\n' "$c_grn" "$c_off"
else
    printf '%sReady!%s Chinook (%s, %s, FNFL_MODEL=%s)\n' "$c_grn" "$c_off" "$BACKEND" "$ARCH" "$FAMILY"
fi
cat <<EOF

  binary:  $SERVER

  launch (zero flags: the GPUs, slots, draft, spec depth and CPU vision are picked from the GGUF and the cards):
    cd $ROOT
    ${envline}$REL -m /path/to/model.gguf

  see the plan first, without loading any weights:
    CHINOOK_EXPLAIN=1 ${envline}$REL -m /path/to/model.gguf

  host-RAM admission: CHINOOK_HOST_RESERVE_MIB (default 1536) is kept free; CHINOOK_HOST_ADMIT=0 turns the check off
EOF
