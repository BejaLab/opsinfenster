#!/usr/bin/env python
"""Pack the large reference data into a release asset and pin it in `data/release.json`.

The data that are too large for git -- and, for the clade set, rebuilt with every atlas
release, so each rebuild would add another full copy to history -- are attached to the
code release instead, as `opsinfenster-data-<version>.tar.gz`, and `opsinfenster
fetch-data` installs them (see `opsinfenster/resources.py`). What goes in is `ASSET`
below, the paths `.gitignore` keeps out of git:

- `clade_representatives.faa.gz` -- the atlas representatives (`build_clade_set.py`)
- `af3/<run>/best/*/` -- the best AlphaFold 3 model per query and its summary
  confidences, for the four canonical runs (not the PAE files, not the superseded
  `af3_antenna_binders` run)
- `reference_frame/source/` -- the PyMOL session the frame was built from
  (`build_reference_frame.py`)

Run it only for a release whose data changed, after setting the version in
`pyproject.toml`: it pins that version's tag (`v<version>`). A release with the same
data keeps the pin it inherits, pointing at the release where they last changed, and
uploads nothing.

The tarball is reproducible: entries sorted, owner, mode and times fixed, and the gzip
header carries no time or name, so the same files give the same sha256.

    python scripts/build_data_release.py                    # into dist/

Publishing is by hand; this script never does it. Commit the pin with the version, tag
that commit `v<version>` and push the tag, then create the release from it on GitHub and
attach the tarball under its own name. Its name and sha256 must stay as pinned:
`fetch-data` refuses anything else.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "opsinfenster" / "data"
REPO = "BejaLab/opsinfenster"
AF3_RUNS = ("af3_opsinfenster", "af3_opsinfenster_refs", "af3_opsinfenster_constructs",
            "af3_opsinfenster_double")
ASSET = ("clade_representatives.faa.gz",
         *(f"af3/{run}/best/*/{name}" for run in AF3_RUNS
           for name in ("query_model.cif", "query_summary_confidences.json")),
         "reference_frame/source/*")
EPOCH = 0


def collect(data: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in ASSET:
        hits = sorted(p for p in data.glob(pattern) if p.is_file())
        if not hits:
            sys.exit(f"nothing matches {pattern} in {data}")
        files += hits
    return files


def pack(data: Path, files: list[Path], out: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        dirs = sorted({d for f in files for d in f.relative_to(data).parents if d != Path(".")})
        for d in dirs:
            info = tarfile.TarInfo(d.as_posix())
            info.type, info.mode, info.mtime = tarfile.DIRTYPE, 0o755, EPOCH
            tf.addfile(info)
        for f in files:
            info = tarfile.TarInfo(f.relative_to(data).as_posix())
            info.size, info.mode, info.mtime = f.stat().st_size, 0o644, EPOCH
            with f.open("rb") as fh:
                tf.addfile(info, fh)
    with out.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                              mtime=EPOCH, compresslevel=9) as gz:
        gz.write(buf.getvalue())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", help="Default: the version in pyproject.toml.")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("-o", "--out", type=Path, default=Path("dist"))
    ap.add_argument("--no-pin", action="store_true", help="Leave data/release.json alone.")
    args = ap.parse_args()

    version = args.version or tomllib.loads(
        (ROOT / "pyproject.toml").read_text())["project"]["version"]
    if ".dev" in version:
        sys.exit(f"version {version} is a development version: set the release's first")
    tag = f"v{version}"
    files = collect(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    asset = f"opsinfenster-data-{version}.tar.gz"
    out = args.out / asset
    pack(args.data, files, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    rel = {"repo": REPO, "tag": tag, "asset": asset, "sha256": digest,
           "bytes": out.stat().st_size}
    print(f"{out}: {len(files)} files, {rel['bytes'] / 2**20:.1f} MiB, sha256 {digest}")
    if not args.no_pin:
        (DATA / "release.json").write_text(json.dumps(rel, indent=2) + "\n")
        print(f"pinned in {DATA / 'release.json'}")
    print(f"\nto publish: commit the pin with the version, then\n"
          f"  git tag -a {tag} -m 'opsinfenster {version}' && git push origin {tag}\n"
          f"  https://github.com/{REPO}/releases/new?tag={tag}  (attach {out})")


if __name__ == "__main__":
    main()
