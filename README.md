# 低光照场景目标检测与多目标跟踪：图像增强预处理对下游任务的影响

## 结论先行

在 COCO 预训练 YOLO11n 上，**先做低光照增强再检测，效果反而变差**：

- ExDark 子集检测 mAP@0.5：原始图 **0.471**，Gamma 校正（γ=0.4）**0.285**，Zero-DCE 增强 **0.301**，12 个类别的 AP 全部下降。
- 合成低光 MOT17-02 跟踪 MOTA：暗化原图 **0.066**，Gamma **0.057**，Zero-DCE **0.046**；连未暗化的正常光参考也只有 0.063，说明瓶颈在检测器本身（小目标行人漏检），不在亮度。

这与上一个项目（Zero-DCE 在 LOL Eval15 上 PSNR 7.77→14.86 dB）形成对照：**面向人眼的画质指标变好，不等于面向检测器的特征变好**。增强放大了暗部噪声、改变了色彩分布，使输入偏离 COCO 预训练分布；且 Zero-DCE 在 CPU 上预处理约 1.1 s/张（640×640）、6.1 s/帧（1920×1080），实时性也无法接受。改进方向应是低光数据微调/数据增强、检测导向的增强或联合训练，而不是无监督增强前置。

![原始图 / Gamma 校正 / Zero-DCE 增强检测对比](results/%E6%A3%80%E6%B5%8B%E5%AF%B9%E6%AF%94%E5%9B%BE%20detection_comparison%20%281%29.png)

## 方法链路

```
ExDark 低光图 ─┬─ 原图 ──────────────┐
               ├─ Gamma γ=0.4 ───────┤→ YOLO11n (COCO 预训练) → mAP/P/R
               └─ Zero-DCE 增强 ─────┘
MOT17-02 帧 → 合成暗化 I_dark=255·(I/255)^2.0 ─┬─ 暗化原图 ──┐
                                                ├─ Gamma γ=0.4 ┤→ YOLO11n 人体检测
                                                └─ Zero-DCE ───┘   + ByteTrack → MOTA/IDF1/IDSW
（另设未暗化 bright 组作管线合理性参考）
```

## 数据与来源

| 资源 | 来源 | 说明 |
|---|---|---|
| ExDark | https://huggingface.co/datasets/dronefreak/ExDark | 非官方两跳再分发（官方 ExDark → Roboflow 导出 → 此镜像），图片预缩放 640×640；原作者要求非商业/研究使用。官方项目：https://github.com/cs-chan/Exclusively-Dark-Image-Dataset |
| MOT17-02 | https://huggingface.co/datasets/Hercules17/MOT17 | MOTChallenge MOT17 便利镜像，遵循原始条款；取 train 序列前 150 帧（1920×1080，30 fps） |
| YOLO11n 权重 | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt | 5,613,764 字节，SHA256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`；Ultralytics 代码与权重为 **AGPL-3.0**，商用需另行授权 |
| Zero-DCE 权重 | 官方仓库 Li-Chongyi/Zero-DCE @ `e0f4adc` 的 `Epoch99.pth` | 320,017 字节，SHA256 `a4395acb…c3612`；仅学术非商业（CC BY-NC 4.0）。模型结构按论文自写（`scripts/common.py`），权重以 `weights_only=True` 加载，不运行官方仓库代码 |
| ByteTrack | Ultralytics 内置实现，配置见 `scripts/bytetrack_lowlight.yaml` | Zhang et al., ECCV 2022，https://github.com/ifzhang/ByteTrack |

### 检测评测子集

ExDark test 划分共 734 张图。按主导 GT 类别分层、比例分配、seed=42 抽取 **400 张、1,318 个标注实例**（People 496、Car 144、Chair 127、Table 85、Bicycle/Cup 各 77、Bottle 73、Dog 56、Motorbike 51、Boat 48、Bus 43、Cat 41），清单见 `results/subset_manifest.json`。**这是子集结果，不是全量 ExDark 结果。**标注转换经可视化抽查（`results/gt_check.png`），框位置与类别正确。

### 类别映射（ExDark → COCO 预训练类别）

Bicycle→bicycle(1)、Boat→boat(8)、Bottle→bottle(39)、Bus→bus(5)、Car→car(2)、Cat→cat(15)、Chair→chair(56)、Cup→cup(41)、Dog→dog(16)、Motorbike→motorcycle(3)、People→person(0)、Table→dining table(60)。12 类全部可映射，无丢弃类别；检测时将 YOLO 输出类别限制在这 12 个 COCO id 内。

## 检测消融结果

设置：YOLO11n 同一权重，imgsz=640，AP 用 conf=0.001、NMS IoU=0.7；Precision/Recall 在 conf=0.25、IoU=0.5 下微平均；AP 为 COCO 风格 101 点插值（自实现，见 `scripts/detection_eval.py`）。环境：4 核 CPU、无 GPU、torch 2.15.0+cpu、ultralytics 8.4.236，batch=1 顺序计时。

| 预处理 | mAP@0.5 | mAP@0.5:0.95 | Precision@0.25 | Recall@0.25 | 预处理 ms/张 | 检测 ms/张 | 端到端 FPS |
|---|---|---|---|---|---|---|---|
| 原始图 | **0.4708** | **0.2544** | **0.6674** | **0.4704** | 0.0 | 127.3 | 7.86 |
| Gamma γ=0.4 | 0.2848 | 0.1469 | 0.6314 | 0.2716 | 28.6 | 118.4 | 6.80 |
| Zero-DCE | 0.3007 | 0.1499 | 0.6166 | 0.2769 | 1115.2 | 127.5 | 0.80 |

逐类 AP 见 `results/per_class_ap.csv`：12 类 AP@0.5 在两种增强下全部低于原始图，例如 People 0.630→0.426(Gamma)/0.422(Zero-DCE)，Car 0.588→0.360/0.341，Cat 0.527→0.191/0.163。Zero-DCE 略优于 Gamma，但远低于原始图。

原因分析：① ExDark 本身是真实低光照片，COCO 预训练模型对暗图已有一定鲁棒性；② Gamma/Zero-DCE 提亮同时放大暗部噪声、冲淡对比度并引入色彩偏移（见 `results/detection_comparison.png` 中车灯场景的紫色噪声），输入分布偏离预训练分布；③ 增强是面向人眼感知优化的（零参考损失约束曝光/色彩恒常），没有为检测特征做任何约束。

## 跟踪实验结果

设置：MOT17-02 前 150 帧，合成暗化 `I_dark = 255·(I/255)^2.0`；YOLO11n 仅检测 person，imgsz=960，conf=0.1，NMS IoU=0.7；ByteTrack 默认阈值（track_high=0.25、track_low=0.1、new_track=0.25、buffer=30、match=0.8）。GT 过滤 consider=1 且 class=1（行人），共 3,852 个框、35 个身份。MOTA/IDF1/ID Switch 为自实现：逐帧匈牙利匹配（IoU≥0.5），IDF1 用全局身份分配。

| 输入 | MOTA | IDF1 | ID Switch | FN | FP | 预处理 ms/帧 | 检测+跟踪 ms/帧 |
|---|---|---|---|---|---|---|---|
| bright（未暗化参考） | 0.0628 | 0.1333 | 676 | 2544 | 390 | 0.0 | 175.7 |
| dark_raw（暗化原图） | **0.0657** | 0.1284 | **612** | 2627 | **360** | 30.3 | 169.6 |
| gamma04 | 0.0571 | **0.1374** | 699 | 2545 | 388 | 79.5 | 171.4 |
| zero_dce | 0.0460 | 0.1321 | 709 | 2588 | 378 | 6070.5 | 163.8 |

解读：四组指标都很低且接近，正常光参考组也不例外——MOT17-02 画面中有大量远距离小行人（GT 框高下四分位数 77 px），YOLO11n 在 imgsz=960 下漏检严重（FN 约占 GT 的 2/3），检测召回是瓶颈，亮度不是。增强只能小幅减少 FN（2627→2545），同时 FP 和 ID Switch 增加，净效果为负。关键帧见 `results/tracking_keyframes.png`。

调参尝试（已记录、未采用）：① ByteTrack 低阈值（high=0.15/low=0.05/new=0.15）+ 检测 conf=0.05：FP 爆炸，bright 组 MOTA 0.063→−0.389；② imgsz=1280：bright 组 MOTA −0.065，FP 明显增加。故交付结果使用默认阈值 + imgsz=960。细节见 `scripts/bytetrack_lowlight.yaml` 注释。

## 微调：未做（算力原因）

本环境只有 4 核 CPU、无 GPU，ExDark 训练划分约 5,877 张图，YOLO11n 全量微调在 CPU 上不可行，因此**没有微调、没有微调指标**。GPU 上可复跑的脚本已提供：

```bash
cd scripts && python train_finetune.py --epochs 50 --batch 16 --device 0
```

脚本下载 ExDark train/valid 划分、生成 12 类 data.yaml、从 yolo11n.pt 冻结前 10 层微调。微调后应在同一 400 张子集上同口径复测（注意微调模型直接输出 ExDark 类别 id，需绕过 COCO 映射）。预期微调（让检测器直接适应低光分布）比增强前置更有效，这正是本项目结论指向的改进方向。

## 复跑命令

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd scripts
../.venv/bin/python prepare_data.py      # 下载 ExDark test + MOT17-02 + YOLO11n 权重，构建子集
../.venv/bin/python detection_eval.py    # 检测三组消融（CPU 约 11 分钟）
../.venv/bin/python tracking_eval.py     # 跟踪四组（Zero-DCE 预处理 1080p 约 15 分钟，帧会缓存）
```

`tracking_eval.py --only bright dark_raw` 可只跑部分变体并合并进已有结果。Zero-DCE 权重首次运行时自动下载并校验 SHA256。

## 文件清单

- `scripts/common.py`：自写 DCE-Net、Gamma 校正、类别映射
- `scripts/prepare_data.py`：数据下载与分层子集构建
- `scripts/detection_eval.py`：检测消融与 AP/P/R 计算
- `scripts/tracking_eval.py` + `scripts/bytetrack_lowlight.yaml`：合成低光跟踪评测
- `scripts/train_finetune.py`：GPU 微调脚本（未在本环境运行）
- `results/subset_manifest.json`：400 张子集清单与实例分布
- `results/detection_ablation.csv` / `detection_summary.json` / `per_class_ap.csv`
- `results/tracking_ablation.csv` / `tracking_summary.json`
- `results/gt_check.png` / `detection_comparison.png` / `tracking_keyframes.png`

## 局限性

- 检测只测了 ExDark test 的 400 张分层子集，不是全量；子集图片为镜像预缩放的 640×640 版本。
- 只用了 YOLO11n 一个小模型和 COCO 预训练权重，未微调；结论适用于“无监督增强 + 通用预训练检测器”这一设定，不代表增强对所有检测器/训练方式都无益。
- 跟踪低光为合成暗化（gamma=2.0），与真实夜间成像的噪声、动态范围不同；只测了一个序列前 150 帧。
- MOTA/IDF1 为自实现（逐帧匈牙利 + 全局身份分配），口径与官方 TrackEval 基本一致但未经官方工具交叉验证；ID Switch 计数为逐帧匹配身份变化次数。
- 计时为共享云端 4 核 CPU，绝对值不代表桌面 CPU/GPU；Zero-DCE 未做任何加速（无 ONNX/TensorRT/半精度）。

## 面试讲解要点

1. 为什么增强后检测变差？画质指标（PSNR/SSIM）与检测特征目标不一致；噪声放大 + 分布偏移；可举逐类 AP 全降、车灯图紫色噪声为例。
2. 怎么验证不是代码 bug？GT 可视化抽查、类别映射表、bright 参考组、同一权重同阈值消融、Zero-DCE 指标与上个项目 LOL 评测互相印证。
3. 下一步怎么做？ExDark 微调、低光数据增强（随机 gamma/噪声注入）训练检测器、检测损失约束的联合增强、换更大模型/更高分辨率测小目标召回。
4. 实时性：Zero-DCE 参数量仅约 7.9 万，但 CPU 全分辨率逐像素曲线迭代仍慢；部署需降分辨率增强、ONNX/TensorRT 或蒸馏。

## 可写进简历的一句（实测）

> 基于 YOLO11n + ByteTrack 构建低光照检测与跟踪评测链路：在 ExDark 测试集 400 张分层子集上对比原始图/Gamma 校正/Zero-DCE 增强三种预处理，发现增强使检测 mAP@0.5 由 0.471 降至 0.285/0.301（12 类 AP 全降），并在合成低光 MOT17-02 上验证跟踪 MOTA 同样无收益，定位到噪声放大与预训练分布偏移为主要原因，提出以低光微调替代增强前置的改进方案。
