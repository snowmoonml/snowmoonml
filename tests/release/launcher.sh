#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu
launcher=$1
device=$2
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

help=$(SNOWMOON_LUAJIT="$scratch/missing" "$launcher" help)
test "$help" = "$("$launcher")"
test "$help" = "$("$launcher" --help)"
printf '%s\n' "$help" | grep -Fq 'notebook  Open Snowmoon Notebook'
test "$("$launcher" help run)" = "$("$launcher" run --help)"
test "$("$launcher" help doctor)" = "$("$launcher" doctor --help)"

status=0
"$launcher" docotr > "$scratch/typo.out" 2> "$scratch/typo.log" || status=$?
test "$status" -eq 64
test ! -s "$scratch/typo.out"
grep -Fq "Did you mean 'snowmoon doctor'?" "$scratch/typo.log"

status=0
PATH="$scratch" "$launcher" notebook > "$scratch/notebook.out" 2> "$scratch/notebook.log" || status=$?
test "$status" -eq 127
test ! -s "$scratch/notebook.out"
grep -Fq 'https://github.com/snowmoonml/notebook#install' "$scratch/notebook.log"

status=0
"$launcher" doctor --json > "$scratch/doctor.json" || status=$?
test "$status" -eq 0
grep -Fq '"format":1,"ok":true' "$scratch/doctor.json"
grep -Fq '"build":{' "$scratch/doctor.json"
grep -Fq '"gc64":true' "$scratch/doctor.json"
grep -Fq 'installed tree/share/lua/5.1/snowmoon.lua' "$scratch/doctor.json"
version=$("$launcher" --version)
test "${version#snowmoon }" != "$version"
grep -Fq "\"version\":\"${version#snowmoon }\"" "$scratch/doctor.json"
"$launcher" doctor | grep -Fq 'Snowmoon is ready for CPU'
status=0
"$launcher" doctor --require-cuda --json > "$scratch/required.json" || status=$?
case "$status" in
    0) grep -Fq '"format":1,"ok":true' "$scratch/required.json" ;;
    2)
        test "$device" = cpu
        grep -Fq '"required":true,"status":"error"' "$scratch/required.json"
        grep -Fq '"format":1,"ok":false' "$scratch/required.json" ;;
    *) cat "$scratch/required.json" >&2; exit 1 ;;
esac
status=0
"$launcher" doctor --json --unknown > "$scratch/usage.json" 2> "$scratch/usage.log" || status=$?
test "$status" -eq 64
grep -Fq '"arguments":{"status":"error"' "$scratch/usage.json"
status=0
SNOWMOON_LUAJIT="$scratch/missing" "$launcher" doctor --json > "$scratch/runtime.json" 2> "$scratch/runtime.log" || status=$?
test "$status" -eq 1
grep -Fq '"runtime":{"status":"error"' "$scratch/runtime.json"

cat > "$scratch/print args.lua" <<'EOF'
assert(#arg == 4)
assert(arg[1] == "--help" and arg[2] == "--require-cuda" and arg[3] == "a b" and arg[4] == "")
os.exit(37)
EOF
status=0
"$launcher" run "$scratch/print args.lua" --help --require-cuda 'a b' '' || status=$?
test "$status" -eq 37

mkdir -p "$scratch/tools" "$scratch/cuda toolkit/lib"
cat > "$scratch/tools/uname" <<'EOF'
#!/bin/sh
case "$1" in
    -s) echo Linux ;;
    -m) echo x86_64 ;;
    *) exit 1 ;;
esac
EOF
cat > "$scratch/tools/runtime" <<'EOF'
#!/bin/sh
printf '%s\n' "${LD_LIBRARY_PATH:-}" "${SNOWMOON_CUDA_LIB_DIR:-}"
EOF
chmod +x "$scratch/tools/uname" "$scratch/tools/runtime"
for library in libcudart libnvrtc libcublas; do
    touch "$scratch/cuda toolkit/lib/$library.so.13"
done
reported=$(PATH="$scratch/tools:$PATH" SNOWMOON_LUAJIT="$scratch/tools/runtime" \
    CUDA_HOME="$scratch/cuda toolkit" LD_LIBRARY_PATH= SNOWMOON_CUDA_LIB_DIR= "$launcher" run quickstart.lua)
test "$reported" = "$scratch/cuda toolkit/lib"
library_dir=$(CDPATH='' cd -- "$scratch/cuda toolkit/lib" && pwd -P)
reported=$(PATH="$scratch/tools:$PATH" SNOWMOON_LUAJIT="$scratch/tools/runtime" \
    LD_LIBRARY_PATH= "$launcher" run --cuda-lib-dir "$scratch/cuda toolkit/lib" quickstart.lua)
test "$reported" = "$(printf '%s\n' "$library_dir" "$library_dir")"

cat > "$scratch/snowmoon-notebook" <<'EOF'
#!/bin/sh
if [ "$#" -eq 1 ] && [ "$1" = --help ]; then
    printf '%s\n' 'Notebook extension help'
    exit 0
fi
test "$#" -eq 3 && test "$1" = --workspace && test "$2" = 'a b' && test "$3" = --help || exit 1
exit 38
EOF
chmod +x "$scratch/snowmoon-notebook"
status=0
PATH="$scratch:$PATH" SNOWMOON_LUAJIT="$scratch/missing" "$launcher" notebook --workspace 'a b' --help || status=$?
test "$status" -eq 38
test "$(PATH="$scratch:$PATH" "$launcher" help notebook)" = 'Notebook extension help'
printf '%s\n' 'PASS installed launcher: help, version, errors, doctor, script arguments, and extensions'
