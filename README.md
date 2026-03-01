数据集描述：

**Crowdhuman密集人群数据集，yolo的txt格式
CrowdHuman 数据集数据量比较大，训练集15000张，验证集4370张。训练集和验证集中共有 470K 个实例，约每张图片包含23个人，同时存在各种各样的遮挡。
每个人类实例都用头部边界框、人类可见区域边界框和人体全身边界框注释。
数量:训练集15000张，验证集4370张左右
类别:0为头部，1为完整人体，2为可见部分的人体**



---

### 📊 CrowdHuman 数据集信息总表

| 项目 | 描述 |
|------|------|
| **数据集名称** | CrowdHuman |
| **任务类型** | 密集人群检测（Dense Human Detection） |
| **原始来源** | [CrowdHuman 官方](https://www.crowdhuman.org/) |
| **转换后格式** | YOLO TXT 格式（每张图像对应一个 `.txt` 标注文件） |
| **总图像数量** | **19,370 张** |
| - 训练集（train） | 15,000 张 |
| - 验证集（val） | 4,370 张 |
| **总实例数量** | ≈ 470,000 个标注实例 |
| **平均每图人数** | ≈ 23 人/图（高度密集场景） |
| **遮挡情况** | 广泛存在：部分遮挡、严重遮挡、相互重叠、截断等 |
| **适用场景** | 街道、地铁站、商场、集会、校园等复杂城市环境 |

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6996cb3e237a4f4fa4dca0a91652cb38.png)


### 🏷️ 类别定义与标注说明

| 类别 ID | 类别名称 | 英文名 | 标注内容 | 说明 |
|--------|----------|--------|--------|------|
| **0** | 头部 | Head | 头部边界框（Head BBox） | 用于人脸/头部定位，即使身体被遮挡也可标注 |
| **1** | 完整人体 | Full Body | 全身边界框（Full-body BBox） | 包含完整人体轮廓（含被遮挡部分的推测范围） |
| **2** | 可见人体 | Visible Body | 可见区域边界框（Visible BBox） | 仅标注图像中实际可见的人体部分 |

> ✅ 每个目标最多包含 **3 个边界框**（若全部可见），分别对应上述三类。  
> ⚠️ 若某部分不可见（如全身被遮挡），则不标注对应类别。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fc4ceea54c1d4fc7923ba3c7e535fb55.png)

### 📁 YOLO TXT 格式示例

假设一张图像中有 1 个人，其标注文件 `xxx.txt` 内容如下：

```txt
0 0.45 0.30 0.08 0.10    # 头部 (class=0)
2 0.46 0.55 0.12 0.30    # 可见人体 (class=2)
1 0.45 0.50 0.15 0.40    # 完整人体 (class=1)
```

- 每行格式：`class_id center_x center_y width height`
- 所有坐标均已归一化至 `[0, 1]` 范围（相对于图像宽高）

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/28d6d9cebb4247a1b5d24b2ffc592ec2.png)


### 📈 数据统计概览

| 统计项 | 数值 |
|-------|------|
| 总图像数 | 19,370 |
| 总标注框数 | ≈ 470,000 |
| 平均每图标注框数 | ≈ 24.3 |
| 最大单图人数 | > 100 人（极端密集场景） |
| 遮挡比例 | > 60% 的实例存在不同程度遮挡 |
| 截断比例 | 约 15% 的人体位于图像边缘并被截断 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/69205a80e2a64c1cb957656aa00ba0a7.png)

### 🔧 推荐使用方式

| 应用目标 | 推荐使用的类别 |
|--------|----------------|
| **行人检测（通用）** | 类别 1（完整人体）或 类别 2（可见人体） |
| **人脸/头部检测** | 类别 0（头部） |
| **遮挡鲁棒性研究** | 同时使用三类，分析遮挡对检测的影响 |
| **小目标检测优化** | 利用头部（小目标）训练多尺度检测器 |

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bca6acd95e6f465c904e52957e36e47e.png)


### ⚙️ YOLO 训练配置建议（`crowdhuman.yaml`）

```yaml
# crowdhuman.yaml
path: ./crowdhuman_yolo
train: images/train
val: images/val

nc: 3
names: ['head', 'full_body', 'visible_body']
```

> 💡 可根据任务需求选择子集（如仅训练 `full_body`）。

---

以下是针对 **CrowdHuman 密集人群数据集（YOLO TXT 格式）** 的完整训练代码，支持 **三类目标检测**（头部、完整人体、可见人体），基于 **Ultralytics YOLOv8** 框架编写，包含数据配置、训练、验证、推理及模型导出全流程。

---

## 📁 一、项目结构

```bash
CrowdHuman_YOLO/
├── crowdhuman.yaml           # 数据集配置文件
├── train.py                  # 主训练脚本
├── predict_demo.py           # 推理演示
├── export_model.py           # 模型导出脚本
├── crowdhuman_yolo/          # YOLO格式数据目录
│   ├── images/
│   │   ├── train/            # 15000张图像
│   │   └── val/              # 4370张图像
│   └── labels/
│       ├── train/            # 对应的 .txt 标注
│       └── val/
└── requirements.txt
```

---

## 📦 二、依赖安装（`requirements.txt`）

```txt
ultralytics==8.2.0
torch>=1.10.0
torchvision>=0.11.0
opencv-python>=4.6.0
numpy>=1.21.0
matplotlib>=3.7.0
tqdm>=4.65.0
```

安装命令：
```bash
pip install -r requirements.txt
```

---

## 📄 三、数据集配置文件 `crowdhuman.yaml`

```yaml
# crowdhuman.yaml
path: ./crowdhuman_yolo
train: images/train
val: images/val

# 类别数：0=head, 1=full_body, 2=visible_body
nc: 3
names: ['head', 'full_body', 'visible_body']
```

> ✅ 确保 `labels/train/xxx.txt` 中每行格式为：
> ```
> class_id center_x center_y width height
> ```

---

## 🚀 四、详细训练代码 `train.py`

```python
# train.py
from ultralytics import YOLO
import torch
import os

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 【关键】选择模型大小（根据显存调整）
    # yolov8s: 平衡速度与精度（推荐）
    # yolov8m/l/x: 更高精度，需更大显存
    model_name = "yolov8s.pt"
    project_name = "crowdhuman_detection"

    # 加载预训练模型
    model = YOLO(model_name)

    # 训练参数配置
    results = model.train(
        data='crowdhuman.yaml',
        epochs=100,
        imgsz=640,                          # 建议 640 或 1280（小目标多）
        batch=16,                           # 根据 GPU 调整（32G 显存可设 32）
        name=project_name,
        device=device,
        patience=25,                        # 早停容忍度
        save=True,
        plots=True,                         # 生成 PR 曲线、混淆矩阵等
        exist_ok=False,
        workers=8,
        optimizer='AdamW',
        lr0=0.01,                           # 初始学习率
        lrf=0.01,                           # 最终学习率 = lr0 * lrf
        augment=True,                       # 启用数据增强
        hsv_h=0.015,                        # 色调扰动
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,                       # 旋转 ±10°
        translate=0.1,                      # 平移
        scale=0.5,                          # 缩放
        flipud=0.0,                         # 不上下翻转（行人方向敏感）
        fliplr=0.5,                         # 左右翻转（安全）
        mosaic=1.0,                         # Mosaic 增强（对密集场景极有效）
        mixup=0.1                           # MixUp 增强
    )

    # 在验证集上评估最终性能
    metrics = model.val(data='crowdhuman.yaml')
    print("\n✅ 验证集结果:")
    print(f"  mAP@0.5 (all):      {metrics.box.map50:.5f}")
    print(f"  mAP@0.5:0.95:       {metrics.box.map:.5f}")
    print(f"  Precision:          {metrics.box.mp:.5f}")
    print(f"  Recall:             {metrics.box.mr:.5f}")

if __name__ == '__main__':
    main()
```

运行训练：
```bash
python train.py
```

---

## 🔍 五、推理演示 `predict_demo.py`

```python
# predict_demo.py
from ultralytics import YOLO
import cv2

# 加载最佳模型
model = YOLO('runs/detect/crowdhuman_detection/weights/best.pt')

# 对单张图像推理
results = model.predict(
    source='test_image.jpg',
    conf=0.3,           # 降低置信度阈值（密集场景需更敏感）
    iou=0.45,
    save=True,          # 保存带框图像
    show=True,          # 实时显示
    classes=[1, 2]      # 可选：只显示 full_body 和 visible_body
)

# 打印检测结果
for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 个目标")
    for box in boxes:
        cls = int(box.cls.item())
        conf = float(box.conf.item())
        print(f"  类别: {cls} ({['head','full_body','visible_body'][cls]}), 置信度: {conf:.3f}")
```

---

## 📤 六、模型导出（用于部署）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/crowdhuman_detection/weights/best.pt')

# 导出为 ONNX（通用）
model.export(format='onnx', imgsz=640, simplify=True)

# 导出为 TensorRT（NVIDIA GPU）
model.export(format='engine', imgsz=640, half=True, device=0)

# 导出为 OpenVINO（Intel CPU）
model.export(format='openvino', imgsz=640)
```

---

## ⚙️ 七、关键训练建议

| 问题 | 解决方案 |
|------|----------|
| **小目标漏检（如头部）** | 使用 `imgsz=1280` + 启用 `mosaic=1.0` |
| **密集遮挡误检** | 降低 `conf=0.25~0.3`，提高 `iou=0.6` 抑制重叠框 |
| **训练显存不足** | 减小 `batch`，使用 `yolov8n/s`，或启用 `amp=True`（自动混合精度） |
| **类别不平衡** | CrowdHuman 中 `full_body` 和 `visible_body` 数量远多于 `head`，但 YOLOv8 自带 Focal Loss 变体，通常无需额外处理 |

---

## 📊 八、预期性能（参考值）

| 模型 | mAP@0.5 | mAP@0.5:0.95 | 推理速度（RTX 3090） |
|------|--------|---------------|---------------------|
| YOLOv8s | ~0.82–0.86 | ~0.55–0.60 | 120 FPS |
| YOLOv8m | ~0.85–0.88 | ~0.60–0.65 | 70 FPS |
| YOLOv8l | ~0.87–0.90 | ~0.63–0.68 | 40 FPS |

> 💡 CrowdHuman 是 **极具挑战性的密集检测数据集**，mAP@0.5 > 0.85 即属优秀水平。

---

