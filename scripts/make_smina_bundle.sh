#!/usr/bin/env bash
# Build a relocatable smina bundle for a machine that has no smina.
#
# The lab CPU server's conda environment is read-only and has no smina, gnina, vina or
# openbabel, and nothing may be installed there. Docking still runs: smina is a static-
# enough C++ binary that it travels with the handful of shared objects it resolves
# inside our own smina prefix (<env>/opt/smina, from install_smina.sh), plus openbabel's plugin and data directories, which
# it loads at run time through BABEL_LIBDIR / BABEL_DATADIR. ~46 MB in total, dropped
# into the job directory, never installed.
#
# The binary needs GLIBC <= 2.17; the server has 2.31.
#
# Usage: scripts/make_smina_bundle.sh [PREFIX] [OUTDIR]     (defaults: $CONDA_PREFIX/opt/smina or ./env/opt/smina, ./build/smina-bundle)
set -euo pipefail

PREFIX="$(cd "${1:-${CONDA_PREFIX:-./env}/opt/smina}" && pwd)"
OUT="${2:-./build/smina-bundle}"
BIN="$PREFIX/bin/smina"
[ -x "$BIN" ] || { echo "no smina at $BIN" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT/bin" "$OUT/lib"
cp "$BIN" "$OUT/bin/smina.real"

# Everything ldd resolves inside our prefix. System libraries (libc, libm, libstdc++
# from the OS) are deliberately left behind: the server has its own, and shipping ours
# would be the part that breaks on a different kernel.
ldd "$BIN" | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^\//) print $i}' | sort -u |
    while read -r so; do
        case "$so" in "$PREFIX"/*) cp -L "$so" "$OUT/lib/" ;; esac
    done
# ... and what those pull in turn, one pass is not enough for the openbabel stack
for round in 1 2 3; do
    for so in "$OUT"/lib/*.so*; do
        ldd "$so" 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^\//) print $i}' |
            while read -r dep; do
                case "$dep" in
                    "$PREFIX"/*) [ -e "$OUT/lib/$(basename "$dep")" ] || cp -L "$dep" "$OUT/lib/" ;;
                esac
            done
    done
done

OB_VERSION="$(basename "$(ls -d "$PREFIX"/lib/openbabel/* | head -1)")"
mkdir -p "$OUT/lib/openbabel" "$OUT/share/openbabel"
cp -r "$PREFIX/lib/openbabel/$OB_VERSION" "$OUT/lib/openbabel/"
cp -r "$PREFIX/share/openbabel/$OB_VERSION" "$OUT/share/openbabel/"

# The format plugins have dependencies of their own, which ldd on smina never sees:
# openbabel loads them at run time. Missing ones are not fatal -- smina prints
# "*** Open Babel Error in openLib" for that format and carries on, which is how
# libinchi.so.0 went missing from the first bundle (2026-11-11) -- but a format we do
# need would fail the same quiet way, so they are resolved here too.
for so in "$PREFIX"/lib/openbabel/"$OB_VERSION"/*.so; do   # the originals: a copy's RPATH points into the bundle
    ldd "$so" 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i ~ /^\//) print $i}' |
        while read -r dep; do
            case "$dep" in
                "$PREFIX"/*) [ -e "$OUT/lib/$(basename "$dep")" ] || cp -L "$dep" "$OUT/lib/" ;;
            esac
        done
done

cat > "$OUT/smina" <<'WRAP'
#!/bin/sh
# smina, run from wherever this bundle was unpacked.
here=$(cd "$(dirname "$0")" && pwd)
ob=$(basename "$(ls -d "$here"/lib/openbabel/* | head -1)")
LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
BABEL_LIBDIR="$here/lib/openbabel/$ob" \
BABEL_DATADIR="$here/share/openbabel/$ob" \
exec "$here/bin/smina.real" "$@"
WRAP
chmod +x "$OUT/smina"

echo "bundle: $OUT  ($(du -sh "$OUT" | cut -f1), openbabel $OB_VERSION, $(ls "$OUT"/lib/*.so* | wc -l) libraries)"
"$OUT/smina" --version | head -2
