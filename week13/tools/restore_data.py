"""Download, restore, and verify the course MatrixCity subset."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile
from urllib.request import urlopen


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BUFFER_SIZE = 1024 * 1024


def copy_and_hash(source, destination=None):
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: source.read(BUFFER_SIZE), b""):
        if destination is not None:
            destination.write(block)
        digest.update(block)
        size += len(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def verify_file(path, expected):
    with path.open("rb") as source:
        if copy_and_hash(source) != expected:
            raise ValueError(f"SHA-256 or size mismatch: {path}")


def relative_path(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid archive path: {name}")
    return Path(*path.parts)


def restore(output, local_archive):
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    if output.exists():
        for name, fingerprint in files.items():
            verify_file(output / relative_path(name), fingerprint)
        print(f"Verified {len(files)} existing files at {output}")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".matrixcity-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        asset = manifest["archive"]
        fingerprint = {"bytes": asset["bytes"], "sha256": asset["sha256"]}
        archive_path = local_archive
        if archive_path is None:
            archive_path = temporary / asset["name"]
            print(f"Downloading {asset['name']} ({asset['bytes'] / 1024**2:.1f} MiB)", flush=True)
            with urlopen(asset["url"], timeout=60) as source, archive_path.open("xb") as archive:
                if copy_and_hash(source, archive) != fingerprint:
                    raise ValueError(f"SHA-256 or size mismatch: {asset['name']}")
        else:
            verify_file(archive_path, fingerprint)

        stage = temporary / "matrixcity_fusion"
        stage.mkdir()
        seen = set()
        with tarfile.open(archive_path, mode="r|gz") as archive:
            for member in archive:
                name = member.name
                if not member.isfile() or name not in files or name in seen:
                    raise ValueError(f"Unexpected archive entry: {name}")
                target = stage / relative_path(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("xb") as destination:
                    if copy_and_hash(source, destination) != files[name]:
                        raise ValueError(f"SHA-256 or size mismatch: {name}")
                seen.add(name)
        if seen != files.keys():
            raise ValueError(f"Missing archive files: {', '.join(sorted(files.keys() - seen))}")
        if output.exists():
            raise FileExistsError(f"Destination appeared while restoring: {output}")
        stage.rename(output)
    print(f"Restored and verified {len(files)} files at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DATA_DIR / "matrixcity_fusion",
        help="destination scene directory",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="use an already downloaded matrixcity-week13.tar.gz",
    )
    args = parser.parse_args()
    try:
        restore(args.out.absolute(), args.archive)
    except (OSError, ValueError, EOFError, tarfile.TarError) as exc:
        print(f"Dataset restore failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
