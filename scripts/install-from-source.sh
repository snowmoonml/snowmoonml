#!/bin/sh
set -eu

system=$(uname -s)
apple_tools_missing=false
if [ "$system" = Darwin ] && ! xcode-select -p >/dev/null 2>&1; then
    apple_tools_missing=true
fi

tool_available() {
    tool_path=$(command -v "$1") || return 1
    if "$apple_tools_missing"; then
        case "$tool_path" in /usr/bin/make|/usr/bin/git|/usr/bin/cc|/usr/bin/clang|/usr/bin/gcc) return 1 ;; esac
    fi
    return 0
}

gnu_make_available() {
    tool_available "$1" || return 1
    case "$(LC_ALL=C "$1" --version 2>/dev/null)" in
        'GNU Make '*) return 0 ;;
        *) return 1 ;;
    esac
}

compiler_works() (
    [ "$#" -gt 0 ] && tool_available "$1" || return 1
    scratch=$(mktemp -d) || return 1
    trap 'rm -rf -- "$scratch"' EXIT
    printf '%s\n' '#include <stdio.h>' 'int main(void) { return 0; }' > "$scratch/probe.c"
    "$@" "$scratch/probe.c" -o "$scratch/probe"
)

show_install_commands() {
    case "$system" in
        Darwin)
            if [ -n "$need_git$need_make$need_cc" ]; then
                if "$apple_tools_missing"; then
                    printf '%s\n' 'Install the Apple command-line tools.' '  xcode-select --install'
                    need_git= need_make=
                elif [ -n "$need_cc" ]; then
                    printf '%s\n' 'Retry with the Apple compiler.' \
                        '  sh scripts/install-from-source.sh CC=/usr/bin/clang'
                fi
            fi
            set -- $need_git $need_make $need_rocks
            if [ "$#" -gt 0 ]; then
                if ! command -v brew >/dev/null 2>&1; then
                    printf '%s\n' 'Set up Homebrew at https://brew.sh first.'
                fi
                printf '  brew install %s\n' "$*"
            fi
            ;;
        Linux)
            if command -v apt-get >/dev/null 2>&1; then
                build_tools=
                if [ -n "$need_make$need_cc" ]; then build_tools=build-essential; fi
                set -- $need_git $build_tools $need_rocks
                printf '  sudo apt-get update && sudo apt-get install %s\n' "$*"
            elif command -v dnf >/dev/null 2>&1; then
                set -- $need_git $need_make $need_cc $need_rocks
                printf '  sudo dnf install %s\n' "$*"
            fi
            ;;
    esac
}

check_build() {
    make_command=$1
    luarocks_command=$2
    shift 2
    need_git= need_make= need_cc= need_rocks=
    if ! gnu_make_available "$make_command"; then
        printf '%s\n' 'Snowmoon needs GNU Make (make or gmake).'
        need_make=make
    fi
    if ! tool_available git || ! git --version >/dev/null 2>&1; then
        printf '%s\n' 'Snowmoon needs Git on PATH.'
        need_git=git
    fi
    if ! compiler_works "$@"; then
        printf '%s\n' 'Snowmoon needs a C compiler that can build and link a program. Set CC if needed.'
        need_cc=gcc
    fi
    if ! tool_available "$luarocks_command" || ! "$luarocks_command" --version >/dev/null 2>&1; then
        printf '%s\n' 'Snowmoon needs LuaRocks. Put luarocks on PATH or set LUAROCKS to its location.'
        need_rocks=luarocks
    fi
    if [ -n "$need_git$need_make$need_cc$need_rocks" ]; then
        show_install_commands
        exit 1
    fi
}

case "${1:-}" in
    --check-build)
        shift
        check_build "$@" >&2
        printf '%s\n' 'Snowmoon build prerequisites are ready.'
        exit ;;
    -h|--help)
        printf '%s\n' 'Usage: scripts/install-from-source.sh [--check] [PREFIX=DIR]' \
            'Checks build prerequisites and installs Snowmoon under $HOME/.local by default.'
        exit ;;
esac

target=install
if [ "${1:-}" = --check ]; then target=check-install; shift; fi
source_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
for make_command in make gmake; do
    if gnu_make_available "$make_command"; then
        exec "$make_command" -C "$source_dir" "$target" "$@"
    fi
done
check_build make "${LUAROCKS:-luarocks}" "${CC:-cc}" >&2
