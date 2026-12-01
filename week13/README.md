# 第十三周建筑分块重建与 LOD

实验使用课程的 MatrixCity 教学场景，按 BlockGaussian 流程分成四块、每块训练 6000 步，再融合为完整模型。三级 LOD 分别保留每块高斯的 50%、25% 和 10%，数量按 `max(1, round(N * ratio))` 计算。

## 在服务器运行

在已分配 NVIDIA GPU 的 Linux x86_64 节点运行。环境需要 Python 3.10、CUDA 12 Toolkit（优先 12.1，需有 `nvcc`）和兼容的 C++ 编译器。有多个版本时，可设置 `VRLAB_PYTHON_BIN` 和 `CUDA_HOME`。系统需能访问 GitHub、PyPI 和 PyTorch wheel 源。

```bash
git clone --depth 1 https://github.com/zhc-bit/VRLab.git
cd VRLab/week13
python3 tools/restore_data.py
bash setup_server.sh
.venv/bin/python tools/server_lab.py run
```

可在不同的 `--run-dir` 下重复运行。逐步执行时，各命令使用同一个运行目录。

```bash
.venv/bin/python tools/server_lab.py check     --run-dir results/run-01
.venv/bin/python tools/server_lab.py partition --run-dir results/run-01
.venv/bin/python tools/server_lab.py train     --run-dir results/run-01
.venv/bin/python tools/server_lab.py merge     --run-dir results/run-01
.venv/bin/python tools/server_lab.py optimize  --run-dir results/run-01
.venv/bin/python tools/server_lab.py lod-check --run-dir results/run-01
```

默认结果目录为 `results/week13/`。日志在 `logs/`，分区图、训练摘要、合并模型与分块清单在 `reconstruction/`，12 个 LOD 文件、`lod_pack.json`、`lod_native.txt` 和校验结果在 `lod/`。完整运行还生成 `summary.json`。成功后可以将同一运行的 `reconstruction/` 和 `lod/` 下载到装有课程查看器的机器上。

数据下载、离线还原和许可见 [数据说明](data/README.md)。服务器已有课程源码时，可执行 `bash setup_server.sh --course-source /path/to/source/BlockGaussian`。安装脚本默认从上游获取训练与 CUDA 源码并应用课程适配，固定提交记录在 [源码准备脚本](tools/fetch_source.py)。

## LOD 筛选与校验

按模型空间网格对同一块的高斯分组。网格内先按激活后的不透明度和投影面积近似值排序，投影面积使用两个最大主轴尺度的乘积。在每个有数据的格子优先选一行，再轮到下一行。这样低预算仍能覆盖分散的墙面和边缘，密集区也能保留更多高分点。

三个级别截取同一个排序的不同长度前缀，因此低一级是高一级的子集。写出二进制 PLY 时直接切片原始结构化数组，保留所有字段、类型、顺序和记录原值。距离阈值为 0.2 和 1.0 模型单位，回切缓冲为 0.02。查看器依据相机到各块包围盒的距离独立选级。

本地使用教学数据实际分出四块，分块 0 至 3 分别选入 121、122、119 和 115 个训练视角，分块间允许共享视角。以课程备用模型验证 LOD 时，原始 333,950 个高斯生成三级共 166,974、83,487、33,395 个高斯。课程校验器通过，12 个 LOD PLY 合计 67.15 MiB，输入 SHA-256 一致。正式训练和合并的统计由 GPU 服务器运行后生成。

## 来源

- 课程训练流程基于 [BlockGaussian](https://github.com/SunshineWYC/BlockGaussian)。
- CUDA 光栅化扩展来自 [Graphdeco rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization)，源代码与许可由上游下载。
- 教学数据来自 [MatrixCity](https://city-super.github.io/matrixcity/)，许可及预处理说明见 [数据说明](data/README.md)。
