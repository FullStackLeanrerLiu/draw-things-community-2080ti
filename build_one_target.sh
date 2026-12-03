#!/usr/bin/env bash
set -uo pipefail
TARGET="${1:?target required}"
export OUTPUT_BASE=/persist/bazel
T0=$(date +%s)
bazel --batch --output_user_root="$OUTPUT_BASE" build "$TARGET" \
  --jobs=8 --local_cpu_resources=8 --keep_going --spawn_strategy=local \
  --compilation_mode=opt \
  --action_env=HOST_C_COMPILER=/usr/local/swift/usr/bin/clang \
  --action_env=HOST_CXX_COMPILER=/usr/local/swift/usr/bin/clang++ \
  --action_env=GCC_HOST_COMPILER_PATH=/usr/local/swift/usr/bin/clang \
  --linkopt=-fuse-ld=bfd --host_linkopt=-fuse-ld=bfd \
  --profile=/tmp/prof.json
RC=$?
T1=$(date +%s)
echo "ELAPSED=$((T1-T0))s RC=$RC"
cp /tmp/prof.json /host-out/prof.json 2>/dev/null
