# ExDark：8 张实图检测流程验证

这次运行用于检查接入官方 `pycocotools.COCOeval` 后，三组预处理能否完成推理和评估。样本为 ExDark test 镜像的 **8 张真实低光图片、23 个标注、8 个有标注的类别**。这是流程验证，不是 400 张分层子集的新版评估，也不用于推断全量性能。

| 预处理 | COCOeval AP50 | COCOeval AP50–95 |
|---|---:|---:|
| 原图 | 68.28% | 32.60% |
| Gamma 0.4 | 36.16% | 21.63% |
| Zero-DCE | 63.06% | 32.56% |

三组使用同一 COCO 预训练 YOLO11n 权重、`imgsz=640`、AP 阶段置信度 `0.001` 和 NMS IoU `0.7`。COCOeval 使用 bbox 评估，`maxDets=[1,10,100]`；`pycocotools` 版本为 `2.0.11`。

- [运行汇总 JSON](detection_summary.json)：原运行汇总，含数据、标注、权重的 SHA-256 和两种 AP 口径。
- [三组对照 CSV](detection_ablation.csv)：原运行结果；`COCOeval_` 列为官方工具，`custom_` 列为旧自实现口径。
- [逐类 AP CSV](per_class_ap.csv)：原运行的自实现逐类结果。
- [8 张样本清单](subset_manifest.json)：根据原运行记录恢复，SHA-256 与原清单一致。此目录不分发图片、标注或模型权重。

## 复跑

按[仓库说明](../../README.md#复跑)准备依赖、ExDark test 数据和权重。ExDark 镜像使用[固定版本](https://huggingface.co/datasets/dronefreak/ExDark/tree/4f1eec8db4828c142e02c589bb9ee97fdd7cf764)。数据准备完成后，从仓库根目录运行：

```bash
.venv/bin/python scripts/detection_eval.py --manifest results/exdark_smoke8/subset_manifest.json
```

脚本会在 `results/detection_runs/` 保存新结果，不覆盖这里的记录。历史 400 张检测数据仍见[原表](../detection_ablation.csv)，以自实现 COCO 风格 AP 为口径。
