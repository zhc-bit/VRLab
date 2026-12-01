"""Download, restore, and verify the course MatrixCity subset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile
from time import sleep
from urllib.request import Request, urlopen


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BUFFER_SIZE = 1024 * 1024
DOWNLOAD_PART_SIZE = 16 * 1024 * 1024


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


def download_part(url, path, start, end, total):
    requested = f"bytes={start}-{end}"
    request = Request(url, headers={"Range": requested, "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as source, path.open("wb") as destination:
                if source.status != 206 or source.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                    raise OSError(f"Server returned an unexpected range for {requested}")
                received = copy_and_hash(source, destination)["bytes"]
                if received != end - start + 1:
                    raise OSError(f"Incomplete download for {requested}: {received} bytes")
            return path
        except (OSError, HTTPException) as exc:
            if attempt == 2:
                raise OSError(f"Download failed for {requested}: {exc}") from exc
            sleep(1 + attempt)


def download_archive(asset, destination):
    total = asset["bytes"]
    print(f"Downloading {asset['name']} ({total / 1024**2:.1f} MiB)", flush=True)
    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=6) as pool, destination.open("xb") as archive:
        parts = [
            pool.submit(
                download_part,
                asset["url"],
                destination.parent / f"part-{start}",
                start,
                min(start + DOWNLOAD_PART_SIZE, total) - 1,
                total,
            )
            for start in range(0, total, DOWNLOAD_PART_SIZE)
        ]
        for part in parts:
            path = part.result()
            with path.open("rb") as source:
                for block in iter(lambda: source.read(BUFFER_SIZE), b""):
                    archive.write(block)
                    digest.update(block)
            path.unlink()
        if archive.tell() != total or digest.hexdigest() != asset["sha256"]:
            raise ValueError(f"SHA-256 or size mismatch: {asset['name']}")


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
            download_archive(asset, archive_path)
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
