import math
import os
import statistics
import sys
import time
import joblib
import pandas as pd

# Xác định thư mục gốc NT532_DOAN và thêm vào sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dashboard.llm_advisor import (
    analyze_sleep_with_gemini,
    build_fallback_analysis,
    load_api_key_from_env,
)

# Nạp mô hình theo đường dẫn tuyệt đối từ BASE_DIR
rf = joblib.load(os.path.join(BASE_DIR, "models", "sleep_rf_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
api_key = load_api_key_from_env()

if not api_key:
    print("Cảnh báo: Chưa đọc được GEMINI_API_KEY từ file .env!")

sample_X = pd.DataFrame([{
    "Heart Rate": 68.0,
    "Physical Activity Level": 2,
    "Sleep Duration": 7.5,
    "Stress Level": 3,
}])
sample_metrics = {
    "score": 82.0,
    "rating": "Tốt",
    "hr": 68.0,
    "spo2": 98.0,
    "stress": 3,
    "mov_score": 2,
    "mov_status": "Yên tĩnh",
    "temp": 25.0,
    "hum": 58.0,
    "lux": 5.0,
    "sleep_duration": 7.5,
}

# 1. Đo Random Forest (50 lần, bỏ 5 lần đầu warm-up)
rf_times = []
for i in range(55):
    t0 = time.perf_counter()
    _ = rf.predict(scaler.transform(sample_X))[0] * 10
    dt = (time.perf_counter() - t0) * 1000
    if i >= 5:
        rf_times.append(dt)

# 2. Đo Fallback (50 lần)
fb_times = []
for _ in range(50):
    t0 = time.perf_counter()
    _ = build_fallback_analysis(sample_metrics, ["Môi trường ổn định"])
    fb_times.append((time.perf_counter() - t0) * 1000)

# 3. Đo Gemini API (10 lần, giãn cách 4s tránh giới hạn tốc độ)
gem_times, gem_ok = [], 0
for idx in range(10):
    t0 = time.perf_counter()
    res = analyze_sleep_with_gemini(
        sample_metrics, ["Môi trường ổn định"], api_key=api_key
    )
    dt = (time.perf_counter() - t0) * 1000
    gem_times.append(dt)
    if res.get("source", "").startswith("gemini") and dt <= 5000:
        gem_ok += 1
    print(f"  [Gemini #{idx + 1}/10] {dt:.0f} ms | source={res.get('source')} | err={res.get('error_detail')}")
    time.sleep(4)

def stats(arr):
    s = sorted(arr)
    return statistics.mean(s), s[math.ceil(0.95 * len(s)) - 1]

print("\n--- KẾT QUẢ ĐO TẦNG TÍNH TOÁN & AI ---")
print("RF (ms)       - Mean: %.2f | p95: %.2f" % stats(rf_times))
print("Fallback (ms) - Mean: %.2f | p95: %.2f" % stats(fb_times))
print("Gemini (ms)   - Mean: %.2f | p95: %.2f | TSR: %.1f%%" % (*stats(gem_times), gem_ok / 10 * 100))