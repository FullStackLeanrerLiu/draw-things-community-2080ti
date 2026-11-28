export OUTPUT_BASE="${OUTPUT_BASE:-/persist/bazel}"

# Proxy: the WSL host has NO direct internet (github/ubuntu direct = HTTP 000).
# All outbound deps must go through the Windows clash at 127.0.0.1:7897, which the
# WSL localhost-forwarding exposes on the host loopback. Without these, apt-get
# and bazel http_archive/git downloads fail. If this proxy is down (ss: no 7897),
# restore it on the Windows host side before rebuilding.
if (exec 3<>/dev/tcp/127.0.0.1/7897) 2>/dev/null; then
  export http_proxy=http://127.0.0.1:7897
  export https_proxy=http://127.0.0.1:7897
  export HTTP_PROXY=http://127.0.0.1:7897
  export HTTPS_PROXY=http://127.0.0.1:7897
  export all_proxy=http://127.0.0.1:7897
  export ALL_PROXY=http://127.0.0.1:7897
  export no_proxy=localhost,127.0.0.1,::1,10.255.255.254
  HAVE_PROXY=1
  echo "proxy 127.0.0.1:7897 detected"
else
  HAVE_PROXY=0
  echo "proxy 127.0.0.1:7897 down; using direct connection"
fi
# apt through proxy: WSL TUN intercepts plaintext HTTP to archive/security and 7897
# returns 502 Bad Gateway on it (https works). Switch apt sources to HTTPS first.
# ccv_setting(have_cblas=True) makes ccv compile/link against CBLAS (cblas.h,
# -lcblas -latlas). The BLAS/PNG/JPEG dev packages are already installed on the
# build machine; only install them (needs root) when actually missing.
if ! dpkg -s libatlas-base-dev >/dev/null 2>&1 || ! dpkg -s libpng-dev >/dev/null 2>&1 || ! dpkg -s libjpeg-dev >/dev/null 2>&1 || ! dpkg -s libomp-dev >/dev/null 2>&1; then
  echo "apt deps missing; trying root install"
  mkdir -p /etc/apt/apt.conf.d
  sed -i -e 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g' -e 's|http://security.ubuntu.com|https://security.ubuntu.com|g' /etc/apt/sources.list
  if [ "$HAVE_PROXY" = "1" ]; then
    printf 'Acquire::http::Proxy "http://127.0.0.1:7897";\nAcquire::https::Proxy "http://127.0.0.1:7897";\n' > /etc/apt/apt.conf.d/10proxy
  else
    rm -f /etc/apt/apt.conf.d/10proxy
  fi
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >/tmp/apt_update.log 2>&1 || { echo "ATLAS_APT_UPDATE_FAILED"; tail -20 /tmp/apt_update.log; exit 1; }
  apt-get install -y -qq libatlas-base-dev libpng-dev libjpeg-dev libomp-dev >/tmp/apt_install.log 2>&1 || { echo "DEPS_INSTALL_FAILED"; tail -20 /tmp/apt_install.log; exit 1; }
else
  echo "apt deps already installed; skipping root apt steps"
fi
mkdir -p "${OUTPUT_BASE}"

CLANG_BIN=/usr/local/swift/usr/bin/clang
[ -x "$CLANG_BIN" ] || CLANG_BIN=$(command -v clang)

echo "=== toolchain ==="
echo "clang=$CLANG_BIN ($($CLANG_BIN --version 2>&1 | head -1))"
echo "nvcc=$(nvcc --version 2>&1 | tail -1)"
echo "swiftc=$(swiftc --version 2>&1 | head -1)"
echo "out_base=$OUTPUT_BASE"

# Update the local gitmirror ref for ccv (object already present) so the
# git_repository checkouts are unambiguous.
git -C /home/tom/gitmirror/ccv.git update-ref refs/heads/sm75-support bfbc4aa85158871850adddff141bf82f1d066735 2>/dev/null || true
# The container runs git as root but the gitmirror is owned by tom; allow it.
git config --global --add safe.directory /home/tom/gitmirror/ccv.git


# ccv's generated config hardcodes -l:libomp.so.5; libomp-dev provides it.
if [ ! -e /usr/lib/x86_64-linux-gnu/libomp.so.5 ]; then
  echo "WARNING: libomp.so.5 missing; link will fail"
fi
echo "=== bazel build ==="
# `nproc` is not trustworthy inside the build container (12 cores, but the
# container may be given 1-2 CPUs); pin the parallelism explicitly.
BAZEL_JOBS="${BAZEL_JOBS:-8}"
echo "bazel jobs=$BAZEL_JOBS"
bazel --batch --output_user_root="${OUTPUT_BASE}" \
  build //Apps:gRPCServerCLI \
  --jobs="$BAZEL_JOBS" --local_cpu_resources="$BAZEL_JOBS" \
  --keep_going --spawn_strategy=local --compilation_mode=opt \
  --action_env=HOST_C_COMPILER="$CLANG_BIN" \
  --action_env=HOST_CXX_COMPILER="$CLANG_BIN++" \
  --action_env=GCC_HOST_COMPILER_PATH="$CLANG_BIN" \
  --linkopt=-fuse-ld=bfd \
  --host_linkopt=-fuse-ld=bfd
RC=$?
echo "bazel exit=$RC"
if [ $RC -ne 0 ]; then
  echo "BUILD_FAILED"
  exit $RC
fi

echo "=== locate binary ==="
BIN=$(find "${OUTPUT_BASE}" -path "*bin/Apps/gRPCServerCLI" -type f 2>/dev/null | head -1)
echo "binary=$BIN"
if [ -z "$BIN" ]; then
  echo "BINARY_NOT_FOUND"
  exit 1
fi

mkdir -p /host-out
cp "$BIN" /host-out/gRPCServerCLI
chown 1000:1000 /host-out/gRPCServerCLI || true
chmod 0755 /host-out/gRPCServerCLI
ls -l /host-out/gRPCServerCLI
echo "EXPORT_OK"
