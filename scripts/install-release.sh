#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

fail() {
    printf 'snowmoon installer: %s\n' "$*" >&2
    exit 1
}

prefix=${HOME:?}/.local
version=
archive=
while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix|--version|--archive)
            [ "$#" -ge 2 ] && [ -n "$2" ] || fail "$1 requires a value"
            case "$1" in
                --prefix) prefix=$2 ;;
                --version) version=$2 ;;
                --archive) archive=$2 ;;
            esac
            shift 2 ;;
        -h|--help)
            printf '%s\n' 'Usage: sh install.sh [--prefix DIR] [--version TAG | --archive FILE]' \
                'Installs a prebuilt Snowmoon bundle under ~/.local by default.' \
                '--archive expects a matching FILE.sha256 next to the bundle.'
            exit 0 ;;
        *) fail "unknown argument: $1" ;;
    esac
done

case "$(uname -s)/$(uname -m)" in
    Darwin/arm64) platform=macos-arm64 ;;
    Linux/x86_64) platform=linux-x86_64 ;;
    *) fail 'prebuilt bundles target macOS ARM64 and Linux x86-64. See the source install instructions.' ;;
esac

if [ -n "$version" ]; then
    [ -z "$archive" ] || fail 'use either --version or --archive'
    case "$version" in *[!A-Za-z0-9._+-]*|.*) fail 'invalid release tag' ;; esac
fi

scratch=$(mktemp -d)
payload=
launcher_stage=
cleanup() {
    rm -rf -- "$scratch"
    if [ -n "$payload" ]; then rm -rf -- "$payload"; fi
    if [ -n "$launcher_stage" ]; then rm -f -- "$launcher_stage"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

name="snowmoon-$platform.tar.gz"
if [ -z "$archive" ]; then
    command -v curl >/dev/null 2>&1 || fail 'curl is required to download a release'
    base=https://github.com/snowmoonml/snowmoonml/releases
    if [ -n "$version" ]; then
        base="$base/download/$version"
    else
        base="$base/latest/download"
    fi
    curl -fsSL --proto '=https' --proto-redir '=https' "$base/$name" -o "$scratch/$name" ||
        fail "no $platform bundle at $base. See the source install instructions."
    curl -fsSL --proto '=https' --proto-redir '=https' "$base/$name.sha256" -o "$scratch/$name.sha256" ||
        fail 'could not download the bundle checksum'
else
    cp -- "$archive" "$scratch/$name"
    cp -- "$archive.sha256" "$scratch/$name.sha256"
fi

expected=$(awk 'NR == 1 { print $1 }' "$scratch/$name.sha256")
case "$expected" in ''|*[!0-9a-f]*) fail 'invalid SHA-256 checksum' ;; esac
[ "${#expected}" -eq 64 ] || fail 'invalid SHA-256 checksum'
if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum < "$scratch/$name")
elif command -v shasum >/dev/null 2>&1; then
    actual=$(shasum -a 256 < "$scratch/$name")
else
    fail 'sha256sum or shasum is required'
fi
[ "${actual%% *}" = "$expected" ] || fail 'bundle checksum mismatch'

mkdir -p "$prefix/bin" "$prefix/libexec/snowmoon-releases"
prefix=$(CDPATH= cd -- "$prefix" && pwd -P)
launcher="$prefix/bin/snowmoon"
marker='# Managed by the Snowmoon prebuilt installer'
check_launcher() {
    [ ! -L "$launcher" ] || fail "existing launcher at $launcher. Use --prefix to install separately."
    if [ -e "$launcher" ]; then
        [ -f "$launcher" ] && [ "$(sed -n '2p' "$launcher")" = "$marker" ] ||
            fail "existing launcher at $launcher. Use --prefix to install separately."
    fi
}
check_launcher

payload=$(mktemp -d "$prefix/libexec/snowmoon-releases/$platform.XXXXXXXX")
tar -xzf "$scratch/$name" -C "$payload"
[ -x "$payload/bin/snowmoon" ] && [ -x "$payload/libexec/snowmoon/luajit" ] ||
    fail 'bundle is missing the launcher or LuaJIT'
unset LUA_INIT LUA_INIT_5_1 LUA_PATH LUA_CPATH SNOWMOON_LUAJIT
"$payload/bin/snowmoon" doctor >/dev/null || fail 'the prebuilt launcher could not start on this system'

launcher_stage=$(mktemp "$prefix/bin/.snowmoon.XXXXXXXX")
{
    printf '%s\n' '#!/bin/sh' "$marker"
    printf '%s\n' 'bin=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P) || exit 1'
    printf 'exec "$bin/../libexec/snowmoon-releases/%s/bin/snowmoon" "$@"\n' "${payload##*/}"
} > "$launcher_stage"
chmod 755 "$launcher_stage"
check_launcher
if [ -e "$launcher" ]; then
    mv -f -- "$launcher_stage" "$launcher"
else
    ln -- "$launcher_stage" "$launcher" || fail "could not publish $launcher"
    rm -f -- "$launcher_stage"
fi
launcher_stage=
installed=$payload
payload=
printf 'Installed Snowmoon at %s\n' "$launcher"
printf 'Run %s doctor or add %s/bin to PATH.\n' "$launcher" "$prefix"
printf 'CPU example: %s run "%s/share/snowmoon/quickstart.lua"\n' "$launcher" "$installed"
