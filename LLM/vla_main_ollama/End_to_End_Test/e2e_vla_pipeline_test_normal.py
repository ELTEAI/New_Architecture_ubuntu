import os
import time
import json
import torch
import torch.nn as nn
import numpy as np
import random
import requests
import re
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# 1. 核心架构定义 (感知层大脑 2.0)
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
# 2. 路径、配置与真值标签
# ==========================================
DATA_BASE_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\data"
MODEL_WEIGHTS = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\1D_CNN_GRU_mediapipe\trained_model\best_mp_gesture_model.pth"
TASK_PATH = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\MediaPipe_Holistic\holistic_landmarker.task"

# 🎯 全新的输出路径：End-to-End Test
OUTPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\LLM\vla_main_ollama\End_to_End_Test"
os.makedirs(OUTPUT_DIR, exist_ok=True)

ACTION_MAP = {
    0: "招手", 1: "完全静止", 2: "推摆(退后)", 3: "左横移", 4: "右横移",
    5: "左转", 6: "右转", 7: "坐下", 8: "起立", 9: "伸懒腰",
    10: "打滚", 11: "摆姿势", 12: "拜年/作揖"
}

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
    return -1

def extract_features(result):
    """从 MediaPipe 结果中提取 75 个关键点"""
    keypoints = np.zeros((75, 3))
    if result.pose_landmarks:
        for i, lm in enumerate(result.pose_landmarks):
            keypoints[i] = [lm.x, lm.y, getattr(lm, 'visibility', 1.0)]
    if result.left_hand_landmarks:
        for i, lm in enumerate(result.left_hand_landmarks):
            keypoints[33+i] = [lm.x, lm.y, 1.0]
    if result.right_hand_landmarks:
        for i, lm in enumerate(result.right_hand_landmarks):
            keypoints[54+i] = [lm.x, lm.y, 1.0]
    return keypoints

# ==========================================
# 3. 强化版语义监督层 (大模型)
# ==========================================
SYSTEM_PROMPT = """你是一个机器狗的底层控制中枢。你没有感情，不作任何解释，只严格按照规则把输入的动作 ID 翻译为 JSON。

【核心规则映射表】
ID 0: 招手 -> Mode 1, vx=0, vy=0, omega=0, Status_Block=false
ID 1: 静止 -> Mode 0, vx=0, vy=0, omega=0, Status_Block=false
ID 2: 退后 -> Mode 1, vx=-0.3, vy=0, omega=0, Status_Block=false
ID 3: 左横移 -> Mode 1, vx=0, vy=0.3, omega=0, Status_Block=false
ID 4: 右横移 -> Mode 1, vx=0, vy=-0.3, omega=0, Status_Block=false
ID 5: 左转 -> Mode 1, vx=0, vy=0, omega=0.5, Status_Block=false
ID 6: 右转 -> Mode 1, vx=0, vy=0, omega=-0.5, Status_Block=false
ID 7: 坐下 -> Mode 2, vx=0, vy=0, omega=0, Status_Block=true
ID 8: 起立 -> Mode 2, vx=0, vy=0, omega=0, Status_Block=true
ID 9: 伸懒腰 -> Mode 2, vx=0, vy=0, omega=0, Status_Block=true
ID 10: 打滚 -> Mode 2, vx=0, vy=0, omega=0, Status_Block=true
ID 11: 摆姿势 -> Mode 2, vx=0, vy=0, omega=0, Status_Block=true
ID 12: 拜年 -> Mode 2, vx=0, vy=0, omega=0, Status_Block=true

【示例】
输入: 12
输出: {"Target_Mode": 2, "Action_ID": 12, "Speed": {"vx": 0.0, "vy": 0.0, "omega": 0.0}, "Status_Block": true}"""

def ask_llm(action_id):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "qwen2.5:1.5b",
        "prompt": f"{SYSTEM_PROMPT}\n\n输入: {action_id}\n输出:",
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "top_p": 0.1}
    }
    
    start_t = time.time()
    try:
        response = requests.post(url, json=payload, timeout=8.0)
        raw_text = response.json().get('response', '')
        llm_time = time.time() - start_t
        
        match = re.search(r'\{.*\}', raw_text, re.DOTALL)
        if match:
            return json.loads(match.group(0)), llm_time
        else:
            return {"Error": "未找到 JSON", "Raw": raw_text}, llm_time
    except Exception as e:
        return {"Error": str(e)}, time.time() - start_t

# ==========================================
# 4. 主执行逻辑：全链路图像到指令
# ==========================================
def run_end_to_end_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🎬 启动 VLA 终极全链路端到端自动化测试 (图像流 -> LLM决策)...")
    print(f"⚙️ 当前计算设备: {device}\n")

    # 加载小脑 (1D-CNN+GRU)
    model = RobotGestureClassifier(num_classes=13).to(device)
    t_weights0 = time.time()
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    model_weights_load_s = time.time() - t_weights0
    model.eval()
    print(f"⚖️ MODEL_WEIGHTS 加载耗时: {model_weights_load_s:.3f} s ({model_weights_load_s * 1000:.1f} ms)")
    
    # 加载眼睛 (MediaPipe)
    base_options = python.BaseOptions(model_asset_path=TASK_PATH)
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options, running_mode=vision.RunningMode.IMAGE
    )

    # 随机抽取 10 个物理样本 (原始图片文件夹)
    TEST_COUNT = 10
    all_episodes = [f for f in os.listdir(DATA_BASE_DIR) if f.startswith('episode_')]
    test_folders = random.sample(all_episodes, min(TEST_COUNT, len(all_episodes)))
    test_folders.sort()

    correct_perception = 0
    correct_pipeline = 0
    report_lines = []

    report_lines.append("=========================================================")
    report_lines.append("🤖 机器狗 VLA 终极架构端到端 (E2E) 测试报告")
    report_lines.append(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"数据源: 原始图像文件 (模拟实机摄像头流)")
    report_lines.append(
        f"MODEL_WEIGHTS 加载耗时: {model_weights_load_s:.3f} s ({model_weights_load_s * 1000:.1f} ms)"
    )
    report_lines.append(f"MODEL_WEIGHTS 路径: {MODEL_WEIGHTS}")
    report_lines.append("=========================================================\n")

    total_mp_time_s = 0.0
    total_mp_frames = 0

    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        for i, ep_folder in enumerate(test_folders, 1):
            episode_num = int(ep_folder.split('_')[1])
            true_id = get_true_label(episode_num)
            true_name = ACTION_MAP.get(true_id, "未知")
            
            print(f"▶️ [{i}/{TEST_COUNT}] 正在测试实体: {ep_folder} | 真实意图: {true_name} (ID {true_id})")
            report_lines.append(f"--- 样本 {i}: {ep_folder} | 真实意图: {true_name} (ID: {true_id}) ---")
            
            # --- 阶段 1: 视觉引擎处理原始图像流 ---
            img_dir = os.path.join(DATA_BASE_DIR, ep_folder, "images")
            img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg','.png'))], 
                               key=lambda x: int(x.split('.')[0]))
            
            video_features = []
            mp_start_t = time.time()
            for img_name in img_files:
                img_path = os.path.join(img_dir, img_name)
                frame = cv2.imread(img_path)
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                res = landmarker.detect(mp_image)
                video_features.append(extract_features(res))
            mp_time = time.time() - mp_start_t
            n_frames_mp = len(img_files)
            total_mp_time_s += mp_time
            total_mp_frames += n_frames_mp
            print(f"   [眼睛] MediaPipe 处理 {n_frames_mp} 帧图像耗时: {mp_time:.2f} 秒")
            report_lines.append(
                f"👁️ MediaPipe 处理 {n_frames_mp} 帧图像耗时: {mp_time:.2f} s ({mp_time * 1000:.1f} ms)"
            )

            # --- 阶段 2: 时序对齐与截取 ---
            tensor_array = np.array(video_features)
            if len(tensor_array) > 150: 
                tensor_array = tensor_array[:150]
            else:
                pad = 150 - len(tensor_array)
                if len(tensor_array) > 0:
                    tensor_array = np.concatenate((tensor_array, np.tile(tensor_array[-1], (pad, 1, 1))), axis=0)
                else:
                    tensor_array = np.zeros((150, 75, 3))
            
            # 还原训练时的切割逻辑
            if true_id == 1: final_input = tensor_array[-100:, :, :]
            else: final_input = tensor_array[50:150, :, :]
            
            # --- 阶段 3: 神经反射层推断 ---
            input_tensor = torch.from_numpy(final_input).float().view(100, -1).unsqueeze(0).to(device)
            cnn_start_t = time.time()
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.nn.functional.softmax(output, dim=1)[0]
                pred_id = torch.argmax(probs).item()
                conf = probs[pred_id].item()
            cnn_time = time.time() - cnn_start_t
            
            is_perc_correct = (pred_id == true_id)
            if is_perc_correct: correct_perception += 1
            perc_icon = "✅" if is_perc_correct else "❌"
            print(f"   [小脑] 推断结果: ID {pred_id} {perc_icon} | 置信度 {conf*100:.1f}% | 耗时 {cnn_time*1000:.1f}ms")
            report_lines.append(f"🔍 小脑输出: Action_ID = {pred_id} {perc_icon} [置信度: {conf*100:.1f}%]")
            
            # --- 阶段 4: 语义监督层决策 ---
            decision_json, llm_time = ask_llm(pred_id)
            llm_action_id = decision_json.get("Action_ID", -1)
            
            is_pipe_correct = (llm_action_id == true_id)
            if is_pipe_correct: correct_pipeline += 1
            pipe_icon = "✅" if is_pipe_correct else "❌"
            
            print(f"   [大脑] LLM 决策: Action_ID = {llm_action_id} {pipe_icon} | 耗时 {llm_time*1000:.1f}ms")
            report_lines.append(f"🧠 大脑决策: {pipe_icon} (耗时 {llm_time*1000:.1f}ms)")
            report_lines.append(json.dumps(decision_json, indent=4, ensure_ascii=False))
            report_lines.append("\n")

    # ==========================================
    # 5. 打印并保存 E2E 终极成绩单
    # ==========================================
    total = len(test_folders)
    perc_accuracy = (correct_perception / total) * 100
    pipe_accuracy = (correct_pipeline / total) * 100
    avg_mp_s = (total_mp_time_s / total) if total else 0.0
    avg_ms_per_frame = (total_mp_time_s / total_mp_frames * 1000.0) if total_mp_frames else 0.0

    summary = (
        f"=========================================================\n"
        f"🏆 终极 E2E 测试圆满结束！最终成绩单：\n"
        f"---------------------------------------------------------\n"
        f"⚖️ MODEL_WEIGHTS 加载耗时 : {model_weights_load_s:.3f} s ({model_weights_load_s * 1000:.1f} ms)\n"
        f"👁️ MediaPipe 累计帧数 {total_mp_frames} | 总耗时 {total_mp_time_s:.2f} s | 平均每样本 {avg_mp_s:.2f} s | 平均每帧 {avg_ms_per_frame:.1f} ms\n"
        f"👁️+🧠 图像提取+小脑准确率 : {perc_accuracy:6.2f}% ({correct_perception}/{total})\n"
        f"🤖     大脑全链路准确率   : {pipe_accuracy:6.2f}% ({correct_pipeline}/{total})\n"
        f"========================================================="
    )
    
    print("\n" + summary)
    report_lines.append(summary)

    base_name = "E2E_pipeline_report"
    counter = 1
    while True:
        report_path = os.path.join(OUTPUT_DIR, f"{base_name}_{counter}.txt")
        if not os.path.exists(report_path):
            break
        counter += 1

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"💾 终极 E2E 测试报告已安全存入: {report_path}")

if __name__ == "__main__":
    run_end_to_end_test()