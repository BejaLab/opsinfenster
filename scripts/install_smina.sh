#!/usr/bin/env bash
# Install smina (and the obabel that ships with it) into an existing opsinfenster env.
#
# Run once, after `conda env create -f environment.yaml`. smina cannot be solved into the
# main env: its only conda-forge builds link libboost 1.82, and the main env is on 1.90
# (see environment-smina.yaml). So it gets a prefix of its own, nested inside the main
# one at <prefix>/opt/smina, and two launchers in <prefix>/bin put `smina` and `obabel`
# on PATH whenever the main env is active. Users see one env; removing it removes smina.
#
# The nested prefix's own bin/ (with openbabel's python) is never on PATH, and its
# libraries are found through the binaries' relative RPATH, so nothing leaks into the
# main env. conda does not own the two launchers: updating the main env leaves them
# alone, and re-running this script refreshes the nested prefix.
#
# Usage: scripts/install_smina.sh [PREFIX]     (default: the active env, $CONDA_PREFIX)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
spec="$here/../environment-smina.yaml"
conda="${CONDA_EXE:-conda}"

PREFIX="${1:-${CONDA_PREFIX:-}}"
[ -n "$PREFIX" ] || { echo "activate the opsinfenster env or pass its prefix" >&2; exit 2; }
PREFIX="$(cd "$PREFIX" && pwd)"
[ -d "$PREFIX/conda-meta" ] || { echo "$PREFIX is not a conda prefix" >&2; exit 2; }
[ "$PREFIX" = "$("$conda" info --base)" ] && { echo "refusing to install into the base env" >&2; exit 2; }
SUB="$PREFIX/opt/smina"

# A launcher may replace only an earlier launcher: anything else at that path belongs to
# a package of the main env, and overwriting it would break conda's own bookkeeping.
marker="# opsinfenster smina launcher"
for tool in smina obabel; do
    f="$PREFIX/bin/$tool"
    if [ -e "$f" ] && ! grep -qF "$marker" "$f" 2>/dev/null; then
        echo "$f exists and is not ours; remove the package that owns it first" >&2
        exit 1
    fi
done

if [ -d "$SUB/conda-meta" ]; then
    "$conda" env update -p "$SUB" -f "$spec" --prune
else
    "$conda" env create -p "$SUB" -f "$spec" --yes
fi

mkdir -p "$PREFIX/bin"
for tool in smina obabel; do
    cat > "$PREFIX/bin/$tool" <<EOF
#!/bin/sh
$marker (scripts/install_smina.sh)
# The real binary lives in a nested prefix; resolving \$0 keeps a symlink to this file working.
exec "\$(dirname "\$(readlink -f "\$0")")/../opt/smina/bin/$tool" "\$@"
EOF
    chmod 755 "$PREFIX/bin/$tool"
done

echo "installed into $SUB"
"$PREFIX/bin/smina" --version | head -1
"$PREFIX/bin/obabel" -V
