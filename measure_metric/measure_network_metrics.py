import json, math, time, statistics
import paho.mqtt.client as mqtt
import matplotlib.pyplot as plt

BROKER = "localhost"
TOPIC = "sleep_aiot/benchmark"
WARMUP = 20          # Bỏ 20 gói khởi động
N_SAMPLES = 300      # 300 gói đo chính thức
INTERVAL = 0.1       # 10 Hz (hoặc đổi thành 2.0 để đúng chu kỳ 2s của ESP32)

records = []

def on_message(client, userdata, msg):
    t_recv = time.perf_counter()
    data = json.loads(msg.payload.decode())
    if data["seq"] > WARMUP:
        records.append((data["seq"], data["t_pub"], t_recv, len(msg.payload)))

sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
sub.on_message = on_message
sub.connect(BROKER, 1883)
sub.subscribe(TOPIC, qos=0)
sub.loop_start()

pub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
pub.connect(BROKER, 1883)
pub.loop_start()

time.sleep(1)
t_start = time.perf_counter()
for seq in range(1, WARMUP + N_SAMPLES + 1):
    payload = json.dumps({
        "seq": seq,
        "t_pub": time.perf_counter(),
        "accel_x": -0.48, "accel_y": 0.21, "accel_z": 9.71,
        "light_lux": 12.5, "heart_rate": 68.4, "spo2": 98,
        "temperature": 25.2, "humidity": 56.8
    })
    pub.publish(TOPIC, payload, qos=0)
    time.sleep(INTERVAL)

time.sleep(1)
t_end = time.perf_counter()
pub.loop_stop(); sub.loop_stop()

lats = [(r - p) * 1000 for _, p, r, _ in records]
lats_sorted = sorted(lats)
p50 = lats_sorted[math.ceil(0.50 * len(lats_sorted)) - 1]
p95 = lats_sorted[math.ceil(0.95 * len(lats_sorted)) - 1]
jitter = statistics.mean(abs(b - a) for a, b in zip(lats, lats[1:]))
plr = (N_SAMPLES - len(records)) / N_SAMPLES * 100
avg_aoi = (statistics.mean(lats) / 1000) + (2.0 / 2)  # Quy đổi theo chu kỳ thực tế 2s

print(f"n={len(records)}/{N_SAMPLES} | Mean={statistics.mean(lats):.2f} ms | "
      f"p50={p50:.2f} ms | p95={p95:.2f} ms | Jitter={jitter:.2f} ms | "
      f"PLR={plr:.2f}% | Est. AoI(2s)={avg_aoi:.3f} s")

plt.figure(figsize=(9, 3.5))
plt.plot(lats, linewidth=1.2, label="Latency (ms)")
plt.axhline(p95, color="red", linestyle="--", label=f"p95 = {p95:.2f} ms")
plt.xlabel("Gói tin (seq)"); plt.ylabel("Độ trễ (ms)")
plt.title(f"Biểu đồ độ trễ truyền tải MQTT (n = {len(records)}, QoS 0)")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("mqtt_latency_plot.png", dpi=150)