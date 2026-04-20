from __future__ import annotations

import base64
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
CLIENT_RUNS_DIR = ROOT_DIR / "runs" / "client"
HISTORY_DIR = CLIENT_RUNS_DIR / "history"
SNAPSHOT_DIR = HISTORY_DIR / "snapshots"
HISTORY_CSV = HISTORY_DIR / "detection_history.csv"
for p in (CLIENT_RUNS_DIR, HISTORY_DIR, SNAPSHOT_DIR):
    p.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class HistoryRecord:
    timestamp: str
    mode: str
    source: str
    detection_count: int
    has_violation: bool
    snapshot_path: str
    detail: str


class ImageLabel(QLabel):
    def __init__(self, text: str):
        super().__init__(text)
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(420, 320)
        self.setStyleSheet("border: 1px solid #9aa0a6; background: #fafafa;")
        self.setWordWrap(True)

    def set_cv_image(self, image_bytes: bytes) -> None:
        qimg = QImage.fromData(image_bytes)
        if qimg.isNull():
            self.setText("无法显示图像")
            return
        self._pixmap = QPixmap.fromImage(qimg)
        self._refresh()

    def set_numpy_image(self, image_bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", image_bgr)
        if ok:
            self.set_cv_image(buf.tobytes())
        else:
            self.setText("无法显示图像")

    def _refresh(self) -> None:
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self._refresh()
        super().resizeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.session = requests.Session()  # 复用连接以提高性能
        self.current_image_path: str | None = None
        self.capture: cv2.VideoCapture | None = None
        self.current_frame: np.ndarray | None = None
        self.stream_timer = QTimer(self)
        self.stream_timer.timeout.connect(self.process_stream_frame)
        self.violation_streak = 0
        self.alarm_active = False
        self.last_stream_source = "0"
        self.last_payload: dict | None = None
        # FPS 计算相关变量
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0
        self.setWindowTitle("安全帽检测客户端 - YOLO11 + Qt")
        self.resize(1440, 900)
        self._build_ui()
        self._init_history_file()
        self.load_history()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        top_form = QFormLayout()
        self.api_edit = QLineEdit("http://127.0.0.1:8000")
        top_form.addRow("服务地址", self.api_edit)
        root.addLayout(top_form)

        btn_row = QHBoxLayout()
        self.health_btn = QPushButton("检查服务")
        self.choose_btn = QPushButton("选择图片")
        self.detect_btn = QPushButton("图片检测")
        self.open_camera_btn = QPushButton("打开摄像头")
        self.open_rtsp_btn = QPushButton("打开RTSP")
        self.stop_stream_btn = QPushButton("停止实时检测")
        for btn in [self.health_btn, self.choose_btn, self.detect_btn, self.open_camera_btn, self.open_rtsp_btn, self.stop_stream_btn]:
            btn_row.addWidget(btn)
        root.addLayout(btn_row)

        cfg_layout = QGridLayout()
        self.rtsp_edit = QLineEdit("rtsp://username:password@ip:port/stream")
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(20, 5000)
        self.interval_spin.setValue(100)
        self.alarm_spin = QSpinBox()
        self.alarm_spin.setRange(1, 100)
        self.alarm_spin.setValue(3)
        self.save_violation_btn = QPushButton("保存当前结果图")
        cfg_layout.addWidget(QLabel("RTSP地址"), 0, 0)
        cfg_layout.addWidget(self.rtsp_edit, 0, 1, 1, 3)
        cfg_layout.addWidget(QLabel("检测间隔(ms)"), 1, 0)
        cfg_layout.addWidget(self.interval_spin, 1, 1)
        cfg_layout.addWidget(QLabel("告警阈值(连续帧)"), 1, 2)
        cfg_layout.addWidget(self.alarm_spin, 1, 3)
        cfg_layout.addWidget(self.save_violation_btn, 1, 4)
        root.addLayout(cfg_layout)

        self.status_label = QLabel("状态：空闲")
        self.status_label.setStyleSheet("padding: 8px; background: #f1f3f4; border: 1px solid #dfe1e5;")
        root.addWidget(self.status_label)

        # FPS 显示标签
        status_fps_layout = QHBoxLayout()
        self.fps_label = QLabel("FPS: 0.0")
        self.fps_label.setStyleSheet("padding: 8px; background: #e8f5e8; border: 1px solid #4caf50; color: #2e7d32; font-weight: bold;")
        status_fps_layout.addWidget(self.status_label)
        status_fps_layout.addStretch()
        status_fps_layout.addWidget(self.fps_label)
        root.addLayout(status_fps_layout)

        splitter = QSplitter(Qt.Horizontal)
        self.raw_label = ImageLabel("原图 / 实时画面")
        self.result_label = ImageLabel("检测结果预览")
        splitter.addWidget(self.raw_label)
        splitter.addWidget(self.result_label)
        splitter.setSizes([700, 700])
        root.addWidget(splitter, 3)

        lower_splitter = QSplitter(Qt.Horizontal)
        left_box = QGroupBox("检测结果")
        left_layout = QVBoxLayout(left_box)
        self.result_table = QTableWidget(0, 4)
        self.result_table.setHorizontalHeaderLabels(["类别", "置信度", "BBox", "来源"])
        self.result_table.horizontalHeader().setStretchLastSection(True)
        left_layout.addWidget(self.result_table)
        lower_splitter.addWidget(left_box)

        mid_box = QGroupBox("历史记录")
        mid_layout = QVBoxLayout(mid_box)
        self.history_table = QTableWidget(0, 6)
        self.history_table.setHorizontalHeaderLabels(["时间", "模式", "来源", "目标数", "告警", "快照"])
        self.history_table.horizontalHeader().setStretchLastSection(True)
        mid_layout.addWidget(self.history_table)
        lower_splitter.addWidget(mid_box)

        right_box = QGroupBox("日志")
        right_layout = QVBoxLayout(right_box)
        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        right_layout.addWidget(self.log_edit)
        lower_splitter.addWidget(right_box)
        lower_splitter.setSizes([400, 500, 400])
        root.addWidget(lower_splitter, 2)

        self.health_btn.clicked.connect(self.check_health)
        self.choose_btn.clicked.connect(self.choose_image)
        self.detect_btn.clicked.connect(self.detect_image)
        self.open_camera_btn.clicked.connect(self.open_camera)
        self.open_rtsp_btn.clicked.connect(self.open_rtsp)
        self.stop_stream_btn.clicked.connect(self.stop_stream)
        self.save_violation_btn.clicked.connect(self.save_current_result)

    def _init_history_file(self) -> None:
        if not HISTORY_CSV.exists():
            with HISTORY_CSV.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "mode", "source", "detection_count", "has_violation", "snapshot_path", "detail"])

    def log(self, text: str) -> None:
        self.log_edit.append(text)

    def set_status(self, text: str, level: str = "normal") -> None:
        color_map = {
            "normal": "#f1f3f4",
            "running": "#e8f0fe",
            "alarm": "#fdecea",
            "ok": "#e6f4ea",
        }
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"padding: 8px; background: {color_map.get(level, '#f1f3f4')}; border: 1px solid #dfe1e5;"
        )

    def choose_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            str(Path.cwd()),
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if not file_path:
            return
        self.current_image_path = file_path
        with open(file_path, "rb") as f:
            raw = f.read()
        self.raw_label.set_cv_image(raw)
        self.result_label.setText("检测结果预览")
        self.result_table.setRowCount(0)
        self.log(f"已加载图片: {file_path}")
        self.set_status("状态：已选择图片", "ok")

    def check_health(self) -> None:
        url = self.api_edit.text().rstrip("/") + "/health"
        try:
            resp = self.session.get(url, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            self.log("服务健康检查成功:\n" + json.dumps(data, ensure_ascii=False, indent=2))
            self.set_status("状态：服务正常", "ok")
        except Exception as exc:
            QMessageBox.critical(self, "服务检查失败", str(exc))
            self.set_status("状态：服务异常", "alarm")

    def detect_image(self) -> None:
        if not self.current_image_path:
            QMessageBox.warning(self, "提示", "请先选择一张图片")
            return
        url = self.api_edit.text().rstrip("/") + "/detect"
        try:
            with open(self.current_image_path, "rb") as f:
                files = {"file": (Path(self.current_image_path).name, f, "application/octet-stream")}
                data = {"save_result": "true"}
                resp = self.session.post(url, files=files, data=data, timeout=120)
            resp.raise_for_status()
            payload = resp.json()
            self.update_result(payload, mode="image", source=self.current_image_path)
        except Exception as exc:
            QMessageBox.critical(self, "检测失败", str(exc))
            self.set_status("状态：图片检测失败", "alarm")

    def open_camera(self) -> None:
        self.start_stream("0", camera_index=0)

    def open_rtsp(self) -> None:
        source = self.rtsp_edit.text().strip()
        if not source:
            QMessageBox.warning(self, "提示", "请输入 RTSP 地址")
            return
        self.start_stream(source, camera_index=None)

    def start_stream(self, source: str, camera_index: int | None) -> None:
        self.stop_stream()
        open_source = camera_index if camera_index is not None else source
        cap = cv2.VideoCapture(open_source)
        if not cap.isOpened():
            QMessageBox.critical(self, "打开失败", f"无法打开视频源: {source}")
            return
        self.capture = cap
        self.last_stream_source = source
        self.violation_streak = 0
        self.alarm_active = False
        # 重置FPS计数器
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0
        self.fps_label.setText("FPS: 0.0")
        self.stream_timer.start(self.interval_spin.value())
        self.set_status(f"状态：实时检测中 ({source})", "running")
        self.log(f"开始实时检测: {source}")

    def stop_stream(self) -> None:
        self.stream_timer.stop()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.violation_streak = 0
        self.alarm_active = False
        # 重置FPS显示
        self.fps_label.setText("FPS: 0.0")
        self.set_status("状态：实时检测已停止", "normal")

    def process_stream_frame(self) -> None:
        if self.capture is None:
            return
        ret, frame = self.capture.read()
        if not ret or frame is None:
            self.log("读取视频帧失败，已停止实时检测")
            self.stop_stream()
            return

        self.current_frame = frame.copy()
        self.raw_label.set_numpy_image(frame)
        try:
            payload = self._post_frame(frame)
            self.update_result(payload, mode="stream", source=self.last_stream_source, from_stream=True)
            
            # 计算FPS
            self.fps_counter += 1
            current_time = time.time()
            elapsed_time = current_time - self.fps_start_time
            if elapsed_time >= 1.0:  # 每秒更新一次FPS
                self.current_fps = self.fps_counter / elapsed_time
                self.fps_label.setText(f"FPS: {self.current_fps:.1f}")
                # 重置计数器
                self.fps_counter = 0
                self.fps_start_time = current_time
                
        except Exception as exc:
            self.log(f"实时检测失败: {exc}")
            self.stop_stream()
            QMessageBox.critical(self, "实时检测失败", str(exc))

    def _post_frame(self, frame: np.ndarray) -> dict:
        url = self.api_edit.text().rstrip("/") + "/detect"
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("帧编码失败")
        files = {"file": ("frame.jpg", buf.tobytes(), "image/jpeg")}
        data = {"save_result": "false"}
        resp = self.session.post(url, files=files, data=data, timeout=60)
        resp.raise_for_status()
        return resp.json()

    def update_result(self, payload: dict, mode: str, source: str, from_stream: bool = False) -> None:
        self.last_payload = payload
        self.result_table.setRowCount(0)
        img_bytes = base64.b64decode(payload["result_image_base64"])
        self.result_label.set_cv_image(img_bytes)

        detections = payload.get("detections", [])
        for det in detections:
            row = self.result_table.rowCount()
            self.result_table.insertRow(row)
            self.result_table.setItem(row, 0, QTableWidgetItem(det["class_name"]))
            self.result_table.setItem(row, 1, QTableWidgetItem(f"{det['confidence']:.4f}"))
            self.result_table.setItem(row, 2, QTableWidgetItem(str(det["bbox"])))
            self.result_table.setItem(row, 3, QTableWidgetItem(source))

        if not detections:
            self.result_table.setRowCount(1)
            self.result_table.setItem(0, 0, QTableWidgetItem("未检测到目标"))
            self.result_table.setItem(0, 3, QTableWidgetItem(source))

        has_violation = bool(payload.get("has_violation"))
        if from_stream:
            self._handle_stream_alarm(has_violation)
        else:
            if has_violation:
                self.set_status("状态：检测到未佩戴安全帽", "alarm")
                QMessageBox.warning(self, "告警", "检测到未佩戴安全帽目标")
            else:
                self.set_status("状态：图片检测完成，未发现违规", "ok")

        record = self.save_history(mode=mode, source=source, payload=payload, result_image_bytes=img_bytes)
        self.append_history_row(record)
        self.log(json.dumps({
            "mode": mode,
            "source": source,
            "model_path": payload.get("model_path"),
            "device": payload.get("device"),
            "detection_count": len(detections),
            "has_violation": has_violation,
        }, ensure_ascii=False, indent=2))

    def _handle_stream_alarm(self, has_violation: bool) -> None:
        if has_violation:
            self.violation_streak += 1
            self.set_status(f"状态：实时检测中，违规连续 {self.violation_streak} 帧", "alarm")
            if self.violation_streak >= self.alarm_spin.value() and not self.alarm_active:
                self.alarm_active = True
                QMessageBox.warning(self, "实时告警", "连续多帧检测到未佩戴安全帽，请立即处理。")
        else:
            self.violation_streak = 0
            self.alarm_active = False
            self.set_status("状态：实时检测中，当前未发现违规", "running")

    def save_history(self, mode: str, source: str, payload: dict, result_image_bytes: bytes) -> HistoryRecord:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        stem = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        snapshot_path = SNAPSHOT_DIR / f"{stem}.jpg"
        with snapshot_path.open("wb") as f:
            f.write(result_image_bytes)
        detections = payload.get("detections", [])
        detail = "; ".join([f"{d['class_name']}:{d['confidence']:.3f}" for d in detections]) or "无"
        record = HistoryRecord(
            timestamp=ts,
            mode=mode,
            source=source,
            detection_count=len(detections),
            has_violation=bool(payload.get("has_violation")),
            snapshot_path=str(snapshot_path),
            detail=detail,
        )
        with HISTORY_CSV.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                record.timestamp,
                record.mode,
                record.source,
                record.detection_count,
                int(record.has_violation),
                record.snapshot_path,
                record.detail,
            ])
        return record

    def append_history_row(self, record: HistoryRecord) -> None:
        row = 0
        self.history_table.insertRow(row)
        self.history_table.setItem(row, 0, QTableWidgetItem(record.timestamp))
        self.history_table.setItem(row, 1, QTableWidgetItem(record.mode))
        self.history_table.setItem(row, 2, QTableWidgetItem(record.source))
        self.history_table.setItem(row, 3, QTableWidgetItem(str(record.detection_count)))
        self.history_table.setItem(row, 4, QTableWidgetItem("是" if record.has_violation else "否"))
        self.history_table.setItem(row, 5, QTableWidgetItem(record.snapshot_path))

    def load_history(self) -> None:
        self.history_table.setRowCount(0)
        if not HISTORY_CSV.exists():
            return
        with HISTORY_CSV.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        for row_data in reversed(rows[-200:]):
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)
            self.history_table.setItem(row, 0, QTableWidgetItem(row_data["timestamp"]))
            self.history_table.setItem(row, 1, QTableWidgetItem(row_data["mode"]))
            self.history_table.setItem(row, 2, QTableWidgetItem(row_data["source"]))
            self.history_table.setItem(row, 3, QTableWidgetItem(row_data["detection_count"]))
            self.history_table.setItem(row, 4, QTableWidgetItem("是" if row_data["has_violation"] in {"1", "True", "true"} else "否"))
            self.history_table.setItem(row, 5, QTableWidgetItem(row_data["snapshot_path"]))

    def save_current_result(self) -> None:
        if not self.last_payload:
            QMessageBox.information(self, "提示", "当前没有可保存的检测结果")
            return
        img_bytes = base64.b64decode(self.last_payload["result_image_base64"])
        file_path, _ = QFileDialog.getSaveFileName(self, "保存结果图", str(SNAPSHOT_DIR / "manual_save.jpg"), "Images (*.jpg *.png)")
        if not file_path:
            return
        with open(file_path, "wb") as f:
            f.write(img_bytes)
        self.log(f"已保存结果图: {file_path}")

    def closeEvent(self, event):
        self.stop_stream()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
