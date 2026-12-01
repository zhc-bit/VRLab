#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: bash capture_offscreen.sh SIBR_INSTALL GRAPHICS_ENV RUN_DIR NEW_OUTPUT_DIR" >&2
    exit 2
fi

week13="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
install="$(realpath -e -- "$1")"
graphics="$(realpath -e -- "$2")"
run="$(realpath -e -- "$3")"
out="$(realpath -m -- "$4")"
viewer="$install/bin/SIBR_gaussianViewer_app"
model="$run/reconstruction"
lod="$run/lod/lod_native.txt"
provenance="$week13/data/matrixcity_fusion/provenance.json"

test -x "$viewer"
test -s "$model/point_cloud/iteration_6000/point_cloud.ply"
test -s "$lod"
test -s "$provenance"
mkdir -- "$out"
mkdir -- "$out/camera_paths"

python3 - "$provenance" "$out/camera_paths" <<'PY'
from pathlib import Path
import json
import math
import sys

provenance, out = map(Path, sys.argv[1:])
camera = json.loads(provenance.read_text(encoding="utf-8"))["default_view"]
center = camera["centre"]
back = camera["back"]


def vector(values):
    return ",".join(f"{value:.10f}" for value in values)


for name, distance, yaw in (("front", 40, 0), ("near", 15, -40), ("side", 40, -25)):
    origin = [
        center[axis] + back[axis] * camera["units_per_m"] * distance
        for axis in range(3)
    ]
    angle = math.radians(yaw)
    direction = (math.cos(angle), 0, math.sin(angle))
    target = [origin[axis] + direction[axis] for axis in range(3)]
    line = (
        f"Cam00000000 -D origin={vector(origin)} -D target={vector(target)}"
        " -D up=0,1,0 -D fovy=90 -D clip=0.01,20\n"
    )
    (out / f"{name}.lookat").write_text(line, encoding="ascii")
PY

export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/xdg-cache" CUDA_CACHE_PATH="$out/cuda-cache"
mkdir -- "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
export LD_LIBRARY_PATH="$graphics/lib:$install/lib"
export LIBGL_DRIVERS_PATH="$graphics/lib/dri"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
unset SIBR_LOD_TEST_DIR SIBR_BUILDING_BENCH_DIR
cd -- "$install/bin"

for mode in original lod; do
    if [[ "$mode" == lod ]]; then
        export SIBR_BLOCK_LOD="$lod"
    else
        unset SIBR_BLOCK_LOD
    fi
    for view in front near side; do
        case_dir="$out/${mode}_${view}"
        mkdir -- "$case_dir"
        "$viewer" -m "$model" --path "$model" --iteration 6000 \
            --rendering-size 1200 1200 --rendering-mode 0 --offscreen --nogui \
            --no_interop --pathFile "$out/camera_paths/$view.lookat" \
            --outPath "$case_dir" > "$case_dir/viewer.log" 2>&1
        test -s "$case_dir/00000000.png"
        printf 'Saved %s\n' "$case_dir/00000000.png"
    done
done
