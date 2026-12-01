# Linux 离屏查看器

这组补丁复现第十三周服务器生成六张 1200×1200 对照图所用的源码更改。SIBR 主体来自课件指定的 OpenXR 提交 `23a538b552aac4bdc5b936325905ac27c46a442c`。课程覆盖文件和许可证在上一级目录，CUDA 光栅化器的固定提交由 SIBR CMake 指定为 `3509be80f83ee30599b23bb3542d45aea2174a03`。 [SIBR 上游](https://gitlab.inria.fr/sibr/gaussian-splatting-viewers/-/tree/openxr) · [课程使用的源码归档镜像](https://ghfast.top/https://github.com/symmru/EyeNavGS_Software/archive/23a538b552aac4bdc5b936325905ac27c46a442c.tar.gz)

补丁包含 GLFW Linux 无窗口平台、Boost 文件系统接口、禁用视频编码及直方图兼容性处理。离屏录制绕过依赖图形界面的 MultiViewManager，并在每个相机路径输出前设置渲染视口。光栅化器补丁增加 A100 的 SM 80 目标和 `<cstdint>`。

## 构建

在仓库 `week13` 目录下操作。将固定 SIBR 归档解压到 `viewer_source/sibr` 并确保该路径直接含有 `CMakeLists.txt`。运行前准备 Linux NVIDIA GPU、CUDA Toolkit、兼容的 C++ 工具链、CMake、Ninja、Git 及图形依赖。实验实际使用 A100 和 CUDA 12.8。图形依赖放置于独立的 `viewer_source/gl_env`，其中 GLFW 需支持 Null 平台。

已有 micromamba 时，可在工作目录内创建依赖环境。CMake 还会下载固定的上游 C++ 依赖，需要能访问对应的 GitHub 和 Inria GitLab。

```bash
week13="$(pwd -P)"
sibr="$week13/viewer_source/sibr"
build="$week13/viewer_source/build"
gl_env="$week13/viewer_source/gl_env"
overlay="$week13/viewer_changes"
linux="$overlay/linux"

export MAMBA_ROOT_PREFIX="$week13/viewer_source/mamba-root"
export TMPDIR="$week13/viewer_source/cache/tmp"
export XDG_CACHE_HOME="$week13/viewer_source/cache/xdg"
export CUDA_CACHE_PATH="$week13/viewer_source/cache/cuda"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"

micromamba create -y --no-rc -p "$gl_env" --override-channels \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
    'glfw>=3.4' mesa-llvmpipe 'eigen=3.4' 'embree=3' 'opencv=4' \
    boost-cpp ffmpeg glew assimp gtk3 pkg-config expat glib
```

先将课件 `src` 覆盖到基线，再统一两个已知 CRLF 文件的换行。构建目录应使用新路径，补丁应应用在干净基线上。

```bash
cp -a "$overlay/src/." "$sibr/src/"
python3 - "$sibr" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
for name in (
    "src/core/graphics/Window.cpp",
    "src/projects/gaussianviewer/apps/gaussianViewer/main.cpp",
):
    path = root / name
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
PY
(
    cd "$sibr"
    export GIT_CEILING_DIRECTORIES="$(dirname "$sibr")"
    git -c core.autocrlf=false apply --unidiff-zero --check "$linux/sibr-offscreen.patch"
    git -c core.autocrlf=false apply --unidiff-zero "$linux/sibr-offscreen.patch"
)
```

配置阶段会下载光栅化器源码。随后应用课件近裁剪覆盖和光栅化器补丁，再编译。

```bash
export CPATH="$gl_env/include/eigen3:${CPATH:-}"
export CPLUS_INCLUDE_PATH="$gl_env/include/eigen3:${CPLUS_INCLUDE_PATH:-}"
export PKG_CONFIG_PATH="$gl_env/lib/pkgconfig:$gl_env/share/pkgconfig"
export LD_LIBRARY_PATH="$gl_env/lib:${LD_LIBRARY_PATH:-}"
cuda_root="${CUDA_HOME:-/usr/local/cuda}"

cmake -S "$sibr" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$gl_env" \
    -DPKG_CONFIG_EXECUTABLE="$gl_env/bin/pkg-config" \
    -DCUDAToolkit_ROOT="$cuda_root" -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DBUILD_IBR_BASIC=ON -DBUILD_IBR_GAUSSIANVIEWER=ON \
    -DBUILD_IBR_REMOTE=OFF -DBUILD_DOCUMENTATION=OFF \
    -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON

raster=extlibs/CudaRasterizer/CudaRasterizer/cuda_rasterizer/auxiliary.h
cp "$overlay/$raster" "$sibr/$raster"
(
    cd "$sibr"
    export GIT_CEILING_DIRECTORIES="$(dirname "$sibr")"
    git -c core.autocrlf=false apply --unidiff-zero --check "$linux/cuda-rasterizer.patch"
    git -c core.autocrlf=false apply --unidiff-zero "$linux/cuda-rasterizer.patch"
    sha256sum -c "$linux/SHA256SUMS"
)
cmake --build "$build" --target install --parallel 2
```

## 渲染

运行目录需已有融合后的模型、LOD 配置及课程 MatrixCity 数据。以下命令以同一视角和分辨率渲染原始及优化模型，使用 Mesa EGL 无窗口上下文、llvmpipe 和 SIBR 的非互操作 CUDA 路径。输出目录应为新目录，目录内保留相机路径、图片及日志。

```bash
bash "$linux/capture_offscreen.sh" "$sibr/install" "$gl_env" \
    "$week13/results/server_run_20261201" "$week13/results/offscreen_reproduction"
```

`SHA256SUMS` 的 11 项对应服务器正式截图构建的实际源码。补丁已在固定源码基线上试应用，生成的源码指纹与服务器一致。上述说明未在第二个干净 GPU 环境中从头重编译。
