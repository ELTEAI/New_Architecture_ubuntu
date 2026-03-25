import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import torch
import torch.nn as nn
import numpy as np
import os
import random
import time
import collections
import matplotlib
import matplotlib.pyplot as plt

# ==========================================
# 1. 核心架构定义 (保持一致)
# ==========================================
class RobotGestureClassifier(nn.Module):
    def __init__(self, num_classes=13):
        super(RobotGestureClassifier, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=225, out_channels=128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.gru = nn.GRU(256, 128, num_layers=1, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        gru_out, h_n = self.gru(x)
        final_state = h_n[-1]
        out = self.fc(final_state)
        return out

# ==========================================
# 2. 路径配置 (已更新至 optimization 目录)
# ==========================================
DATA_BASE_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\data"
MODEL_WEIGHTS = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\1D_CNN_GRU_mediapipe\trained_model\best_mp_gesture_model.pth"
TASK_PATH = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\MediaPipe_Holistic\holistic_landmarker.task"

# 🎯 更新后的输出路径
REPORT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\1D_CNN_GRU_mediapipe\optimization\output\Test_Report"
CHART_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\1D_CNN_GRU_mediapipe\optimization\output\chart"

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

ACTION_NAMES = {
    0: "招手", 1: "完全静止", 2: "推摆(退后)", 3: "左横移", 4: "右横移",
    5: "左转", 6: "右转", 7: "坐下", 8: "起立", 9: "伸懒腰",
    10: "打滚", 11: "摆姿势", 12: "拜年/作揖"
}

# ==========================================
# 3. 辅助函数
# ==========================================
def get_true_label(episode_num):
    if 1 <= episode_num <= 100: return 0
    elif 101 <= episode_num <= 150: return 1
    elif 151 <= episode_num <= 200: return 2
    elif 201 <= episode_num <= 250: return 3
    elif 251 <= episode_num <= 300: return 4
    elif 301 <= episode_num <= 350: return 5
    elif 351 <= episode_num <= 400: return 6
    elif 401 <= episode_num <= 450: return 7
    elif 451 <= episode_num <= 500: return 8
    elif 501 <= episode_num <= 550: return 9
    elif 551 <= episode_num <= 600: return 10
    elif 601 <= episode_num <= 650: return 11
    elif 651 <= episode_num <= 700: return 12
    return 0

def extract_features(result):
    keypoints = np.zeros((75, 3))
    if result.pose_landmarks:
        for i, lm in enumerate(result.pose_landmarks[:33]):
            keypoints[i] = [lm.x, lm.y, getattr(lm, 'visibility', 1.0) or 0.0]
    if result.left_hand_landmarks:
        for i, lm in enumerate(result.left_hand_landmarks[:21]):
            keypoints[33+i] = [lm.x, lm.y, 1.0]
    if result.right_hand_landmarks:
        for i, lm in enumerate(result.right_hand_landmarks[:21]):
            keypoints[54+i] = [lm.x, lm.y, 1.0]
    return keypoints

def _save_bar_chart(path, title, y_label, labels, values, color):
    fig, ax = plt.subplots(figsize=(12, 5), dpi=120)
    x = range(len(labels))
    ax.bar(x, values, color=color, edgecolor="black", linewidth=0.35)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

# ==========================================
# 4. 核心优化执行逻辑
# ==========================================
def run_optimized_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 启动优化版性能验证... 设备: {device}")

    # A. 模型加载
    model = RobotGestureClassifier(num_classes=13).to(device)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    model.eval()

    # B. MediaPipe：VIDEO 模式 + CPU delegate
    # Windows 上 pip 版 MediaPipe 未启用 GPU（仅 Ubuntu 等环境支持 GPU delegate）；
    # 使用 GPU 会报：ImageCloneCalculator: GPU processing is disabled in build flags
    base_options = python.BaseOptions(
        model_asset_path=TASK_PATH,
        delegate=python.BaseOptions.Delegate.CPU,
    )
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
    )
    print("ℹ️ MediaPipe: CPU delegate + VIDEO 模式 | 小脑(1D-CNN+GRU) 仍使用上面的 torch device")

    TEST_N = 20
    test_episodes = random.sample(range(1, 701), TEST_N)
    test_episodes.sort()

    results_log = []
    correct_count = 0
    mp_times, infer_times, total_times, episode_labels = [], [], [], []

    # VIDEO 模式：同一 landmarker 上 detect_for_video 的时间戳必须全程严格递增，
    # 不能每个 episode 又从 0 开始，否则会：Input timestamp must be monotonically increasing.
    video_stream_ts_ms = 0

    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        for ep in test_episodes:
            t_sample_start = time.time()
            ep_folder = f"episode_{ep:03d}"
            img_dir = os.path.join(DATA_BASE_DIR, ep_folder, "images")
            true_label = get_true_label(ep)

            img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))],
                               key=lambda x: int(x.split('.')[0]))

            # --- 优化阶段 1: 流式特征提取 (滑动窗口模拟) ---
            video_features = collections.deque(maxlen=150)
            t_mp_start = time.time()

            for img_name in img_files:
                img_path = os.path.join(img_dir, img_name)
                frame = cv2.imread(img_path)
                
                resized_frame = cv2.resize(frame, (480, 480))
                image_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                
                res = landmarker.detect_for_video(mp_image, video_stream_ts_ms)
                video_features.append(extract_features(res))
                video_stream_ts_ms += 33
                
            mp_duration = time.time() - t_mp_start

            # --- 优化阶段 2: 截取逻辑 (与训练保持一致) ---
            tensor_array = np.array(list(video_features))
            # 补齐逻辑
            if len(tensor_array) < 150:
                pad = 150 - len(tensor_array)
                tensor_array = np.concatenate((tensor_array, np.tile(tensor_array[-1], (pad, 1, 1))), axis=0)
            
            # 截取
            if true_label == 1: final_input = tensor_array[-100:, :, :]
            else: final_input = tensor_array[50:150, :, :]

            # --- 优化阶段 3: 神经网络推理 ---
            input_tensor = torch.from_numpy(final_input).float().view(100, -1).unsqueeze(0).to(device)
            t_inf_start = time.time()
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.softmax(output, dim=1)[0]
                pred_id = torch.argmax(probs).item()
                conf = probs[pred_id].item()
            infer_duration = time.time() - t_inf_start

            total_duration = time.time() - t_sample_start

            # 统计
            is_correct = (pred_id == true_label)
            if is_correct: correct_count += 1

            episode_labels.append(ep_folder)
            mp_times.append(mp_duration)
            infer_times.append(infer_duration)
            total_times.append(total_duration)

            results_log.append({
                "episode": ep_folder,
                "true_name": ACTION_NAMES[true_label],
                "pred_name": ACTION_NAMES[pred_id],
                "conf": f"{conf*100:.2f}%",
                "result": "✅" if is_correct else "❌",
                "mp_s": mp_duration,
                "infer_s": infer_duration,
                "total_s": total_duration,
            })
            print(f"🔄 {ep_folder}: {results_log[-1]['result']} | MP {mp_duration:.2f}s | 推理 {infer_duration*1000:.1f}ms")

    # ==========================================
    # 5. 生成报告与保存图表
    # ==========================================
    counter = 1
    while os.path.exists(os.path.join(REPORT_DIR, f"opt_test_report_{counter}.txt")): counter += 1
    
    report_path = os.path.join(REPORT_DIR, f"opt_test_report_{counter}.txt")
    report_stem = f"opt_report_{counter}"
    
    avg_mp, avg_inf, avg_tot = np.mean(mp_times), np.mean(infer_times), np.mean(total_times)
    
    summary_text = (
        "==========================================\n"
        f"📊 优化版 {len(test_episodes)} 样本测试报告 #{counter}\n"
        "==========================================\n"
        f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"最终准确率: {(correct_count/len(test_episodes))*100:.2f}%\n"
        f"MediaPipe 平均: {avg_mp:.3f} s | 推理平均: {avg_inf*1000:.1f} ms | 总计平均: {avg_tot:.3f} s\n\n"
        "| Episode | 真实动作 | 预测动作 | 置信度 | MediaPipe(s) | 推理(s) | 总耗时(s) | 结论 |\n"
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |\n"
    )
    for log in results_log:
        summary_text += f"| {log['episode']} | {log['true_name']} | {log['pred_name']} | {log['conf']} | {log['mp_s']:.3f} | {log['infer_s']:.4f} | {log['total_s']:.3f} | {log['result']} |\n"

    with open(report_path, "w", encoding="utf-8") as f: f.write(summary_text)

    # 绘制图表 (使用原始定义的颜色代码)
    _save_bar_chart(os.path.join(CHART_DIR, f"{report_stem}_mediapipe.png"), "优化后 MediaPipe 耗时", "耗时 (s)", episode_labels, mp_times, "#2ecc71")
    _save_bar_chart(os.path.join(CHART_DIR, f"{report_stem}_inference.png"), "优化后 CNN+GRU 推理耗时", "耗时 (s)", episode_labels, infer_times, "#3498db")
    _save_bar_chart(os.path.join(CHART_DIR, f"{report_stem}_total.png"), "优化后单样本总耗时", "耗时 (s)", episode_labels, total_times, "#9b59b6")

    print(f"\n{summary_text}\n💾 报告: {report_path}\n📈 图表: {CHART_DIR}")

if __name__ == "__main__":
    run_optimized_test()