# MatrixCity 第十三周训练数据

从仓库根目录运行以下命令。脚本使用 Python 标准库分段下载 Release 附件，自动重试传输中断的分段，再核对压缩包及每个解出文件的字节数和 SHA-256。场景保存在 `week13/data/matrixcity_fusion/`。如果目录已存在，脚本会核对已有文件。下载和解包共需约 800 MiB 可用磁盘空间。 [下载 MatrixCity 教学子集](https://github.com/zhc-bit/VRLab/releases/download/week13-data-v1/matrixcity-week13.tar.gz)

```bash
python3 week13/tools/restore_data.py
```

服务器离线时，可传入已下载的相同附件。

```bash
python3 week13/tools/restore_data.py --archive /path/to/matrixcity-week13.tar.gz
```

这个教学子集含 227 张图像，其中 165 张为街景，62 张为俯拍。相机、稀疏点云和数据来源说明随图像分发。课程材料从 MatrixCity 中选取并调整了图像分辨率，将坐标变换为 Y 轴朝上、每模型单位 100 米，并以公开的 RGB-D 点云采样和标定投影估计 COLMAP 点轨迹。重打包保留了课程数据文件的原始字节。

源数据 **MatrixCity: A Large-scale City Dataset for City-scale Neural Rendering and Beyond** 由 Yixuan Li、Lihan Jiang、Linning Xu、Yuanbo Xiangli、Zhenzhi Wang、Dahua Lin 和 Bo Dai 发布。源数据及其教学子集按 CC BY-NC 4.0 用于非商业场景。 [项目页](https://city-super.github.io/matrixcity/) · [原始航拍与街景融合数据](https://huggingface.co/datasets/BoDai/MatrixCity/tree/main/aerial_street_fusion) · [原始 RGB-D 点云](https://huggingface.co/datasets/BoDai/MatrixCity/tree/main/small_city_pointcloud) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
