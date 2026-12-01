"""Run the Week 13 coursework pipeline on a headless GPU server."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def logged(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            [sys.executable, "-u", *map(str, command)],
            cwd=ROOT,
            env={**os.environ, "VRLAB_ROOT": str(ROOT), "LAB_ROOT": str(ROOT), "MPLBACKEND": "Agg"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError(f"Command failed. See {log_path}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(run_dir):
    logged([ROOT / "tools/block_pipeline.py", "check"], run_dir / "logs/cuda_and_data.log")


def reconstruction_step(step, run_dir):
    model = run_dir / "reconstruction"
    logs = run_dir / "logs"
    blocks_info = model / "blocks_info.json"
    training_summary = model / "training_summary.json"
    if step == "partition" and model.exists():
        raise FileExistsError(f"Choose a new run directory. Already present: {model}")
    if step != "partition":
        if read_json(blocks_info)["num_blocks"] != 4:
            raise ValueError("The required configuration must contain four blocks.")
    if step == "train" and (model / "point_cloud").exists():
        raise FileExistsError(f"Training outputs already present. Choose a new run directory: {model}")
    if step == "merge":
        trained = read_json(training_summary)
        if (
            trained.get("completed") is not True
            or sorted(row["block"] for row in trained["blocks"]) != [0, 1, 2, 3]
            or any(row["iterations"] != 6000 for row in trained["blocks"])
        ):
            raise ValueError("Four completed 6,000-step blocks are required before merging.")
        if (model / "block_manifest.json").exists():
            raise FileExistsError(f"Merged outputs already present: {model}")
    logged([ROOT / "tools/block_pipeline.py", step, "--out", model], logs / f"{step}.log")
    if step == "partition" and read_json(blocks_info)["num_blocks"] != 4:
        raise ValueError("Partition generated a number of blocks other than four.")
    if step == "merge":
        logged([ROOT / "tools/prepare_scene.py", model], logs / "prepare_scene.log")


def optimize(run_dir, manifest):
    from validate_lod import validate

    original_files = [manifest, *(manifest.parent / block["ply"] for block in read_json(manifest)["blocks"])]
    before = {path: sha256(path) for path in original_files}
    out = run_dir / "lod"
    logged(
        [ROOT / "student/build_lod.py", "--input", manifest, "--out", out],
        run_dir / "logs/lod.log",
    )
    if any(sha256(path) != digest for path, digest in before.items()):
        raise ValueError("An input manifest or PLY changed during optimization.")
    validate(out / "lod_pack.json", manifest)


def summarize(run_dir):
    model = run_dir / "reconstruction"
    stats = read_json(run_dir / "lod/validation.json")
    manifest = read_json(model / "block_manifest.json")
    summary = {
        "training": read_json(model / "training_summary.json"),
        "original_gaussians": manifest["total_gaussians"],
        "original_merged_bytes": (model / "point_cloud_merged.ply").stat().st_size,
        "lod_level_counts": stats["level_counts"],
        "lod_ply_bytes": stats["pack_bytes"],
        "switch_distances": stats["switch_distances"],
    }
    text = json.dumps(summary, indent=2) + "\n"
    (run_dir / "summary.json").write_text(text, encoding="utf-8")
    print(text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "partition", "train", "merge", "optimize", "lod-check", "run"])
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/week13")
    parser.add_argument("--input", type=Path, help="Alternate source manifest for optimize or lod-check.")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    manifest = (args.input or run_dir / "reconstruction/block_manifest.json").resolve()

    if args.input is not None and args.action not in {"optimize", "lod-check"}:
        parser.error("--input applies to optimize and lod-check")
    if args.action == "check":
        check(run_dir)
    elif args.action in {"partition", "train", "merge"}:
        reconstruction_step(args.action, run_dir)
    elif args.action == "optimize":
        optimize(run_dir, manifest)
    elif args.action == "lod-check":
        from validate_lod import validate

        validate(run_dir / "lod/lod_pack.json", manifest)
    else:
        check(run_dir)
        for step in ("partition", "train", "merge"):
            reconstruction_step(step, run_dir)
        optimize(run_dir, manifest)
        summarize(run_dir)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        raise SystemExit(f"Week 13 failed: {error}") from error
