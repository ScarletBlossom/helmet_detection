# YOLO11 安全帽检测系统（FastAPI + PySide6/Qt）

这是一个完整的参考工程，包含：

- YOLO11 训练脚本
- FastAPI 推理服务
- PySide6(Qt) 桌面客户端
- 摄像头 / RTSP 实时检测
- 连续违规告警弹窗
- 检测历史记录 CSV 与结果快照
- Windows / Linux 打包脚本
- ONNX 导出脚本

## 1. 环境准备

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. 数据集组织

将安全帽数据集整理为 YOLO 检测格式：

```text
helmet_detection_yolo11_qt/
├── datasets/
│   └── helmet/
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       ├── labels/
│       │   ├── train/
│       │   └── val/
│       └── helmet.yaml
```

标签每一行格式为：

```text
class_id x_center y_center width height
```

`configs/helmet.yaml` 已经给出 3 类定义：

- 0: person
- 1: helmet
- 2: no_helmet

## 3. 训练模型

```bash
python server/train.py --model yolo11n.pt --device 0
```

训练完成后，把权重路径通过环境变量指定给服务端，例如：

```bash
# Windows PowerShell
$env:HELMET_MODEL_PATH="runs/train/helmet_yolo11/weights/best.pt"
$env:HELMET_DEVICE="0"
python scripts/start_server.py
```

```bash
# Linux / macOS
export HELMET_MODEL_PATH="runs/train/helmet_yolo11/weights/best.pt"
export HELMET_DEVICE="0"
python scripts/start_server.py
```

## 4. 启动服务端

```bash
python scripts/start_server.py
```

接口：

- `GET /health`：检查服务状态
- `POST /detect`：上传图片并返回检测结果和可视化图

当 `save_result=true` 时，服务端会把原图和渲染图保存到 `runs/api_results/`。

## 5. 启动 Qt 客户端

```bash
python scripts/start_client.py
```

客户端功能：

- 选择本地图片并检测
- 检查 API 服务状态
- 打开本地摄像头实时检测
- 打开 RTSP 流实时检测
- 连续检测到 `no_helmet` 时弹出告警
- 显示原图 / 实时画面 与检测结果图
- 展示检测框、类别、置信度
- 保存检测记录到 `runs/client/history/detection_history.csv`
- 自动保存带框结果快照到 `runs/client/history/snapshots/`
- 在 Qt 表格中查看历史记录

## 6. 导出 ONNX

```bash
python server/export_onnx.py --weights runs/train/helmet_yolo11/weights/best.pt
```

## 7. 打包为 exe

### Windows

先安装依赖：

```bash
pip install -r requirements.txt
```

打包客户端：

```bat
scripts\build_client_exe.bat
```

输出目录：

```text
dist\HelmetDetectionClient\
```

打包服务端：

```bat
scripts\build_server_exe.bat
```

输出目录：

```text
dist\HelmetDetectionServer\
```

### Linux / macOS

```bash
./scripts/build_client_exe.sh
./scripts/build_server_exe.sh
```

> 说明：当前工程提供的是 **PyInstaller 打包脚本**。由于不同系统需要在对应系统本机完成打包，仓库里没有直接附带编译好的 Windows `.exe` 文件。

## 8. 运行建议

1. 没有自定义权重时，系统可用默认 `yolo11n.pt` 跑通流程，但不会真正识别 `no_helmet`。
2. 简历展示建议使用你自己训练的三分类权重，并在客户端演示图片检测 + 摄像头检测 + 历史记录。
3. 若 RTSP 延迟较高，可把“检测间隔(ms)”调大，例如 800~1500ms。
4. 若误报较多，可在服务端通过 `HELMET_CONF` / `HELMET_IOU` 调整阈值。
