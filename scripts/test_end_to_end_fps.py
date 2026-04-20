import cv2
import requests
import time
import threading
import numpy as np
from queue import Queue

SERVER_URL = "http://localhost:8000/detect"

NUM_WORKERS = 4        # 并发数（模拟用户数，建议 2~8）
TEST_DURATION = 30     # 测试时长（秒）
QUEUE_SIZE = 20        # 缓冲队列

frame_queue = Queue(maxsize=QUEUE_SIZE)
response_times = []
lock = threading.Lock()
stop_flag = False


# ---------- 摄像头采集线程 ----------
def capture_thread():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    while not stop_flag:
        ret, frame = cap.read()
        if not ret:
            continue

        if not frame_queue.full():
            frame_queue.put(frame)

    cap.release()


# ---------- 推理请求线程 ----------
def worker_thread():
    session = requests.Session()  # 复用连接（关键优化）

    while not stop_flag:
        try:
            frame = frame_queue.get(timeout=1)
        except:
            continue

        # 编码
        success, encoded_image = cv2.imencode('.jpg', frame)
        if not success:
            continue

        img_bytes = encoded_image.tobytes()
        files = {'file': ('frame.jpg', img_bytes, 'image/jpeg')}

        start = time.time()
        try:
            response = session.post(SERVER_URL, files=files, timeout=5)
            end = time.time()

            if response.status_code == 200:
                with lock:
                    response_times.append(end - start)
        except:
            continue


# ---------- 启动 ----------
print(f"Start testing with {NUM_WORKERS} workers for {TEST_DURATION}s...")

threads = []

# 摄像头线程
t_cap = threading.Thread(target=capture_thread)
t_cap.start()
threads.append(t_cap)

# worker线程
for _ in range(NUM_WORKERS):
    t = threading.Thread(target=worker_thread)
    t.start()
    threads.append(t)

# 运行测试
time.sleep(TEST_DURATION)
stop_flag = True

for t in threads:
    t.join()


# ---------- 统计 ----------
if response_times:
    times = np.array(response_times)

    total_requests = len(times)
    total_time = TEST_DURATION

    stable_fps = total_requests / total_time

    print("\n===== RESULT =====")
    print(f"Total Requests: {total_requests}")
    print(f"Stable FPS (吞吐): {stable_fps:.2f}")

    print(f"Avg Latency: {times.mean():.3f}s")
    print(f"P50 Latency: {np.percentile(times, 50):.3f}s")
    print(f"P95 Latency: {np.percentile(times, 95):.3f}s")
    print(f"P99 Latency: {np.percentile(times, 99):.3f}s")

else:
    print("No successful requests.")