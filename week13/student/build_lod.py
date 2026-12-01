"""Build the three nested Gaussian levels used by the Week 13 VR viewer."""

import argparse
import json
import os
import shutil
from pathlib import Path, PureWindowsPath

import numpy as np
from plyfile import PlyData, PlyElement


RATIOS = (0.50, 0.25, 0.10)
POSITION_FIELDS = ("x", "y", "z")
SCALE_FIELDS = ("scale_0", "scale_1", "scale_2")


def block_inputs(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "VRLAB_BLOCKS_V1" or not manifest.get("blocks"):
        raise ValueError("expected a nonempty VRLAB_BLOCKS_V1 manifest")
    blocks = manifest["blocks"]
    base = manifest_path.parent.resolve()
    seen_ids = set()
    sources = []
    for block in blocks:
        block_id = block["id"]
        count = block["count"]
        if type(block_id) is not int or block_id < 0 or block_id in seen_ids:
            raise ValueError(f"invalid or duplicate block id: {block_id!r}")
        if type(count) is not int or count < 1:
            raise ValueError(f"block {block_id}: invalid vertex count")
        seen_ids.add(block_id)

        bounds = [block["bbox_min"], block["bbox_max"]]
        if any(
            not isinstance(corner, list)
            or len(corner) != 3
            or any(type(value) not in (int, float) for value in corner)
            for corner in bounds
        ):
            raise ValueError(f"block {block_id}: expected two three-dimensional bbox corners")
        lower, upper = np.asarray(bounds, dtype=np.float64)
        if not np.isfinite([lower, upper]).all() or np.any(lower > upper):
            raise ValueError(f"block {block_id}: invalid bbox")

        relative = Path(block["ply"].replace("\\", "/"))
        if relative.is_absolute() or PureWindowsPath(block["ply"]).drive:
            raise ValueError(f"block {block_id}: input PLY path must be relative")
        source = (base / relative).resolve()
        if not source.is_relative_to(base):
            raise ValueError(f"block {block_id}: input PLY path escapes the manifest directory")
        sources.append((block, lower, upper, source))
    if manifest["total_gaussians"] != sum(block["count"] for block in blocks):
        raise ValueError("total_gaussians does not match the sum of per-block counts")
    return sources


def load_vertices(path, expected_count):
    ply = PlyData.read(path)
    if ply.text or ply.byte_order != "<" or [element.name for element in ply.elements] != ["vertex"]:
        raise ValueError(f"{path}: expected a vertex-only binary little-endian PLY")
    vertices = ply["vertex"].data
    if len(vertices) != expected_count:
        raise ValueError(f"{path}: manifest lists {expected_count} vertices, found {len(vertices)}")
    names = vertices.dtype.names or ()
    missing = set((*POSITION_FIELDS, "opacity", *SCALE_FIELDS)).difference(names)
    if missing:
        raise ValueError(f"{path}: missing properties {', '.join(sorted(missing))}")
    for name in names:
        values = vertices[name]
        if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"{path}: property {name} must be numeric and finite")
    return vertices


def row_priority(vertices, lower, upper, minimum_count):
    coordinates = np.column_stack([vertices[name] for name in POSITION_FIELDS]).astype(np.float64)
    log_scales = np.column_stack([vertices[name] for name in SCALE_FIELDS]).astype(np.float64)
    log_opacity = -np.logaddexp(0.0, -vertices["opacity"].astype(np.float64))

    # alpha * sqrt(area), where area uses the two largest exp(log_scale) axes.
    # Work in log space and cap extreme areas using block-local percentiles.
    log_area = np.partition(log_scales, 1, axis=1)[:, 1:].sum(axis=1)
    importance = log_opacity + 0.5 * np.clip(log_area, *np.percentile(log_area, (5, 95)))
    if not np.isfinite(importance).all():
        raise ValueError("non-finite importance score")

    # Cube cells are sized by the longest physical axis. Even if every cell is
    # occupied, there is space for its best row in the smallest level.
    grid_size = max(1, int(round(minimum_count ** (1 / 3))))
    if grid_size ** 3 > minimum_count:
        grid_size -= 1
    span = float(np.max(upper - lower))
    if span > 0 and grid_size > 1:
        normalized = np.clip((coordinates - lower) / span, 0.0, 1.0)
        cells = np.minimum((normalized * grid_size).astype(np.intp), grid_size - 1)
        cell_ids = np.ravel_multi_index(cells.T, (grid_size,) * 3)
    else:
        cell_ids = np.zeros(len(vertices), dtype=np.intp)

    indices = np.arange(len(vertices), dtype=np.intp)
    cell_order = np.lexsort((indices, -importance, cell_ids))
    sorted_cells = cell_ids[cell_order]
    first_in_cell = np.r_[True, sorted_cells[1:] != sorted_cells[:-1]]
    within_cell_rank = indices - np.maximum.accumulate(np.where(first_in_cell, indices, 0))

    # Take the best row from every occupied cell first, then repeat by rank.
    # Break ties by score and original index so every run has the same prefixes.
    round_order = np.lexsort((cell_order, -importance[cell_order], within_cell_rank))
    return cell_order[round_order]


def write_block(out, block, lower, upper, source):
    vertices = load_vertices(source, block["count"])
    counts = [max(1, round(len(vertices) * ratio)) for ratio in RATIOS]
    priority = row_priority(vertices, lower, upper, counts[-1])
    block_dir = f"block_{block['id']:02d}"
    (out / block_dir).mkdir()
    levels = []
    sizes = []
    previous = None
    for level, count in enumerate(counts):
        selected = np.sort(priority[:count])
        if (
            len(selected) != count
            or len(selected) == 0
            or np.any(selected[1:] == selected[:-1])
            or (previous is not None and not np.isin(selected, previous, assume_unique=True).all())
        ):
            raise ValueError(f"block {block['id']} level {level}: invalid nested subset")
        previous = selected

        path = f"{block_dir}/level_{level}.ply"
        rows = vertices[selected]
        with (out / path).open("xb") as stream:
            PlyData([PlyElement.describe(rows, "vertex")], text=False, byte_order="<").write(stream)
        sizes.append((out / path).stat().st_size)
        levels.append({"path": path, "count": len(rows)})

    print(f"Block {block['id']}: {len(vertices):,} original | " + " | ".join(
        f"LOD {level} {count:,} ({size:,} bytes)"
        for level, (count, size) in enumerate(zip(counts, sizes))
    ))
    return {
        "id": block["id"],
        "bbox_min": block["bbox_min"],
        "bbox_max": block["bbox_max"],
        "levels": levels,
    }


def build(manifest_path, out):
    sources = block_inputs(manifest_path)
    out = Path(os.path.abspath(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        out.mkdir()
    except FileExistsError as error:
        raise FileExistsError(f"output path already exists: {out}") from error

    # mkdir reserves a fresh path even for concurrent runs. Publishing the
    # manifest last gives readers a single completion point for all PLY files.
    try:
        pack = {
            "format": "VRLAB_BLOCK_LOD_V1",
            "switch_distances": [0.2, 1.0],
            "hysteresis": 0.02,
            "blocks": [write_block(out, *source) for source in sources],
        }
        pending = out / ".lod_pack.json.tmp"
        pending.write_text(json.dumps(pack, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(out / "lod_pack.json")
    except BaseException:
        shutil.rmtree(out)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="source block_manifest.json")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    args = parser.parse_args()
    try:
        build(args.input, args.out)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"build_lod: {error}\n")


if __name__ == "__main__":
    main()
