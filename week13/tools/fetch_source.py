#!/usr/bin/env python3
"""Prepare the pinned BlockGaussian runtime sources for Week 13."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import sleep
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
BLOCK_COMMIT = "f2b95e286ec83bc58e6f12d8dbc38982ca82b950"
RASTER_COMMIT = "9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0"
GLM_COMMIT = "5c46b9c07008ae65cb81ab79cd677ecc1934b903"
BLOCK_RAW = "https://raw.githubusercontent.com/SunshineWYC/BlockGaussian/"
RASTER_TAR = "https://codeload.github.com/graphdeco-inria/diff-gaussian-rasterization/tar.gz/"
GLM_TAR = "https://codeload.github.com/g-truc/glm/tar.gz/"
RASTER = Path("submodules/diff-gaussian-rasterization")
GLM = RASTER / "third_party/glm"
PATCH_INPUT_SHA256 = {
    "train.py": "42b71960e979961bba5dadc94e82e8320fa2a91275d8ce8460c2a956209cd106",
    "block_fusion.py": "4096e4d9802fb48eaf3cca168ecffcbd9baa950a3ed1774928ed19ae30a08715",
    RASTER / "setup.py": "3bc4065d0ba274aca98a68930c8897f56110bd56f17c5d04c4b66c20bdf36e71",
    RASTER / "cuda_rasterizer/auxiliary.h": "5a3345d46acd23a85e44c214dac404f4be195d7c4c49c9effa280ba3bbb10a51",
}

# The BlockGaussian archive contains committed build products unrelated to the lab.
BLOCK_FILES = (
    ".gitmodules",
    "block_fusion.py",
    "gaussian_renderer/__init__.py",
    "readme.md",
    "scene/cameras.py",
    "scene/colmap_loader.py",
    "scene/gaussian_model.py",
    "scene/scene_loader.py",
    "scene_partition.py",
    "submodules/simple-knn/LICENSE.md",
    "submodules/simple-knn/ext.cpp",
    "submodules/simple-knn/setup.py",
    "submodules/simple-knn/simple_knn.cu",
    "submodules/simple-knn/simple_knn.h",
    "submodules/simple-knn/simple_knn/.gitkeep",
    "submodules/simple-knn/spatial.cu",
    "submodules/simple-knn/spatial.h",
    "train.py",
    "utils/general_utils.py",
    "utils/graphics_utils.py",
    "utils/image_utils.py",
    "utils/loss_utils.py",
    "utils/lpipsPyTorch/__init__.py",
    "utils/lpipsPyTorch/modules/lpips.py",
    "utils/lpipsPyTorch/modules/networks.py",
    "utils/lpipsPyTorch/modules/utils.py",
    "utils/sh_utils.py",
    "utils/utils.py",
)


def download(url):
    request = Request(url, headers={"User-Agent": "VRLab-Week13/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            sleep(1 + attempt)


def write_source(folder, relative, content):
    path = folder / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def extract_sources(content, destination, include=()):
    """Strip the GitHub archive prefix and copy regular files only."""
    with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts[1:]
            if not member.isfile() or not parts:
                continue
            if ".." in parts or any("\\" in part or ":" in part for part in parts):
                raise ValueError(f"Unexpected archive path: {member.name}")
            if include and parts[0] not in include:
                continue
            with archive.extractfile(member) as source:
                write_source(destination, Path(*parts), source.read())


def copy_course(source, destination):
    for name in BLOCK_FILES:
        write_source(destination, name, (source / name).read_bytes())
    shutil.copytree(
        source / RASTER,
        destination / RASTER,
        ignore=shutil.ignore_patterns(
            "build", "*.egg-info", "__pycache__", "glm"
        ),
    )
    shutil.copytree(source / GLM / "glm", destination / GLM / "glm")
    shutil.copy2(source / GLM / "copying.txt", destination / GLM / "copying.txt")


def fetch_upstream(destination):
    base_url = f"{BLOCK_RAW}{BLOCK_COMMIT}/"
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = {
            name: pool.submit(download, base_url + name) for name in BLOCK_FILES
        }
        raster = pool.submit(download, RASTER_TAR + RASTER_COMMIT)
        glm = pool.submit(download, GLM_TAR + GLM_COMMIT)
        for name, job in jobs.items():
            write_source(destination, name, job.result())
        extract_sources(raster.result(), destination / RASTER)
        extract_sources(glm.result(), destination / GLM, include=("glm", "copying.txt"))

    # The patch records only changed lines. Verify the complete original
    # files before applying it so the line offsets match the pinned sources.
    for name, expected in PATCH_INPUT_SHA256.items():
        path = destination / name
        normalized = path.read_bytes().replace(b"\r\n", b"\n")
        if sha256(normalized).hexdigest() != expected:
            raise ValueError(f"Unexpected pinned source content: {name}")
        path.write_bytes(normalized)
    patch = ROOT / "patches/week13-course.patch"
    subprocess.run(
        [
            "git", "-c", "core.autocrlf=false", "apply",
            "--unidiff-zero", "--whitespace=nowarn", str(patch),
        ],
        cwd=destination,
        check=True,
    )


def validate_source(source):
    required = (
        *BLOCK_FILES,
        RASTER / "LICENSE.md",
        RASTER / "setup.py",
        RASTER / "cuda_rasterizer/auxiliary.h",
        GLM / "copying.txt",
        GLM / "glm/glm.hpp",
    )
    for name in required:
        if not (source / name).is_file():
            raise ValueError(f"Missing runtime source: {source / name}")
    for name, expected in (
        ("train.py", "sampled training PSNR"),
        ("block_fusion.py", "merge_boundary_margin"),
        (RASTER / "cuda_rasterizer/auxiliary.h", "p_view.z <= 0.002f"),
    ):
        if expected not in (source / name).read_text(encoding="utf-8"):
            raise ValueError(f"Week 13 course adaptation missing in {source / name}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--course-source", type=Path,
        help="Use the course archive's extracted source/BlockGaussian directory."
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "source/BlockGaussian",
        help="Destination directory. Defaults to week13/source/BlockGaussian."
    )
    args = parser.parse_args()
    destination = args.out.resolve()
    if destination.exists():
        validate_source(destination)
        print(f"Using existing source: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".week13-source-", dir=destination.parent) as temp:
        staged = Path(temp) / "BlockGaussian"
        if args.course_source is None:
            fetch_upstream(staged)
        else:
            copy_course(args.course_source.resolve(), staged)
        validate_source(staged)
        staged.rename(destination)
    print(f"Prepared source: {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Preparing BlockGaussian source failed: {exc}")
