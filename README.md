# 低光照场景目标检测与多目标跟踪

在相同 COCO 预训练 YOLO11n 下，比较原图、Gamma 校正（γ=0.4）和 Zero-DCE 增强。检测用真实低光 ExDark；跟踪的暗光由 MOT17 第一段白天画面经 Gamma 暗化模拟，不代表真实夜间。

## 已有结果与限制

[历史检测结果](results/detection_ablation.csv)来自 ExDark 镜像 test 的 400 张分层子集（1,318 个实例，seed=42；不是全量）。同一权重及阈值下，原图/Gamma/Zero-DCE 的自实现 COCO 风格 AP50 为 **0.4708 / 0.2848 / 0.3007**，两种增强的 12 类 AP50 均下降。AP50–95 为 **0.2544 / 0.1469 / 0.1499**。这说明该设定下提亮未改善检测，不说明增强普遍无效；噪声放大、色彩变化和分布偏移是待检验假设。旧表的 FPS 对应共享 CPU 上的预处理+预测，不含文件解码。

**新版检测流程验证：** [8 张 ExDark 实图的 COCOeval 运行记录](results/exdark_smoke8)提供三组结果、样本清单和复跑命令。它与上面的历史 400 张结果分开，不作为该子集的新版分数。

**旧跟踪指标无效。** 旧脚本把 JPEG 目录传给 Ultralytics，未启用状态延续；不同路径触发 ByteTrack 清空状态和重置 ID。新的脚本按明确帧号读入、不重编码，每对照组重新初始化模型，组内保持同一跟踪器。使用 TrackEval 的 MOT17 行人预处理计算 CLEAR/MOTA、IDF1 和 HOTA。旧资料留在 [legacy_tracking](results/legacy_tracking)，不支持“跟踪无收益”或“漏检是亮度无关的主因”等说法。

## 修复后跟踪复测：MOT17-02 前 150 帧

同一序列、同一 YOLO11n 权重和 ByteTrack 配置，各组独立运行。TrackEval 结果如下（MOTA、IDF1、HOTA 为百分数）：

| 输入 | MOTA ↑ | IDF1 ↑ | HOTA ↑ | ID 切换 ↓ |
|---|---:|---:|---:|---:|
| 亮光参考 | 29.70 | 45.87 | 39.51 | 13 |
| 原始暗化 | 24.09 | 44.41 | 39.95 | 14 |
| Gamma 0.4 | **30.84** | **47.83** | **41.93** | 26 |
| Zero-DCE | 29.62 | 47.50 | 41.62 | 21 |

在这段合成低光片段中，两种增强相对原始暗化提升 MOTA、IDF1 和 HOTA，但 ID 切换增多。检测与跟踪分别使用不同数据与任务设置，不能据此推断真实夜间跟踪也会改善。见[结果表](results/mot17_02_150/tracking_ablation.csv)及[评估配置和文件哈希](results/mot17_02_150/tracking_summary.json)。镜像版本为 `acc002e492c01daaca6f77535def47371d43b54b`。

## 复跑

需要 Python 3.12。以下 CPU 安装示例将 PyTorch 安装源分开，避免 CPU 专用版本无法从默认 PyPI 解析。

```bash
python -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/detection_eval.py
.venv/bin/python scripts/tracking_eval.py
.venv/bin/python -m unittest discover -s tests -v
```

- 检测：保存独立运行目录 `results/detection_runs/<timestamp>/`，包括清单、预测/GT COCO JSON、官方 `pycocotools` 指标和旧口径对照。输入分辨率 640，AP 推理置信度 0.001、NMS IoU=0.7；旧 P/R 是 conf=0.25、IoU=0.5 的微平均。COCOeval 使用标准 bbox 参数与每类别 maxDets=100；YOLO 推理最多保留每图 300 框。
- 跟踪：保存独立运行目录 `results/tracking_runs/<timestamp>/`，含对应 GT、各对照 MOT 预测文件、环境/参数和文件哈希。默认同一 MOT17-02-FRCNN 片段前 150 帧，YOLO 仅 person、imgsz=960、conf=0.1、NMS IoU=0.7；亮光参考、原始暗化、Gamma、Zero-DCE 四组。暗化 (I_{dark}=255(I/255)^2)。`--only bright dark_raw --frames 8` 可短跑，不会合并历史结果；两个入口均可用 `--output` 指定一个新目录。
- 微调：`scripts/train_finetune.py` 预留 GPU 流程，未作为以上实验的结果。微调模型的类别是 ExDark ID，复评时不能再使用 COCO ID 过滤和逆映射。

## 数据来源

- [ExDark 镜像](https://huggingface.co/datasets/dronefreak/ExDark)，非官方 YOLO 格式镜像，图片预缩放 640×640；见 [原始数据集条款](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset)。脚本核对镜像 `data.yaml` 的类别顺序和实际标注格式；COCO 类别映射见 `scripts/common.py`。
- [MOT17 镜像](https://huggingface.co/datasets/Hercules17/MOT17)和 [原始 MOTChallenge](https://motchallenge.net/data/MOT17/)。
- [YOLO11n COCO 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)、[Zero-DCE 权重](https://github.com/Li-Chongyi/Zero-DCE/tree/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd)、[ByteTrack](https://github.com/FoundationVision/ByteTrack)。
