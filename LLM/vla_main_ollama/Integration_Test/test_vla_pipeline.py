import os
import time
import json
import torch
import torch.nn as nn
import numpy as np
import random
import requests
import re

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
MODEL_WEIGHTS = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\1D_CNN_GRU_mediapipe\trained_model\best_mp_gesture_model.pth"
TENSOR_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\MediaPipe_Holistic\Processed_Tensors"
OUTPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\LLM\vla_main_ollama\Integration_Test"

os.makedirs(OUTPUT_DIR, exist_ok=True)

ACTION_MAP = {
    0: "招手", 1: "完全静止", 2: "推摆(退后)", 3: "左横移", 4: "右横移",
    5: "左转", 6: "右转", 7: "坐下", 8: "起立", 9: "伸懒腰",
    10: "打滚", 11: "摆姿势", 12: "拜年/作揖"
}

def get_true_label(episode_num):
    """根据文件夹序号获取绝对真实的标签 (Ground Truth)"""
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

# ==========================================
# 3. 强化版语义监督层 (消除大模型幻觉)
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
输出: {"Target_Mode": 2, "Action_ID": 12, "Speed": {"vx": 0.0, "vy": 0.0, "omega": 0.0}, "Status_Block": true}

输入: 4
输出: {"Target_Mode": 1, "Action_ID": 4, "Speed": {"vx": 0.0, "vy": -0.3, "omega": 0.0}, "Status_Block": false}"""

def ask_llm(action_id):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "qwen2.5:1.5b",
        "prompt": f"{SYSTEM_PROMPT}\n\n输入: {action_id}\n输出:",
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.0,  # 核心：消除幻觉
            "top_p": 0.1
        }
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
# 4. 主执行逻辑与准确率统计
# ==========================================
def run_end_to_end_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🎬 启动 VLA 全链路端到端自动化基准测试... (计算设备: {device})")

    model = RobotGestureClassifier(num_classes=13).to(device)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    model.eval()
    print("🧠 1D-CNN+GRU 小脑已加载完毕！\n")

    all_files = [f for f in os.listdir(TENSOR_DIR) if f.endswith('.npy')]
    TEST_COUNT = 10  # 🎯 一次性测试 10 个样本
    test_files = random.sample(all_files, min(TEST_COUNT, len(all_files)))
    
    # --- 准确率追踪器 ---
    correct_perception = 0  # 神经网络认对的数量
    correct_pipeline = 0    # LLM 最终输出 JSON 绝对正确的数量
    
    report_lines = []
    report_lines.append("=========================================================")
    report_lines.append("🤖 机器狗 VLA 架构全链路自动化基准测试报告")
    report_lines.append(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"测试样本总数: {len(test_files)}")
    report_lines.append("=========================================================\n")

    for i, file_name in enumerate(test_files, 1):
        # 1. 提取真值
        episode_num = int(file_name.split('_')[1].split('.')[0])
        true_id = get_true_label(episode_num)
        true_name = ACTION_MAP.get(true_id, "未知")
        
        print(f"▶️ 正在测试 [{i}/10] {file_name} | 标准答案: {true_id} ({true_name})")
        report_lines.append(f"--- 样本 {i}: {file_name} | 真实意图: {true_name} (ID: {true_id}) ---")
        
        # 2. 神经网络感知推断
        tensor_path = os.path.join(TENSOR_DIR, file_name)
        data = np.load(tensor_path)
        input_tensor = torch.from_numpy(data).float().view(100, -1).unsqueeze(0).to(device)
        
        cnn_start_t = time.time()
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)[0]
            pred_id = torch.argmax(probs).item()
            conf = probs[pred_id].item()
        cnn_time = time.time() - cnn_start_t
        
        # 验证感知层正确性
        is_perc_correct = (pred_id == true_id)
        if is_perc_correct: correct_perception += 1
        
        perc_icon = "✅" if is_perc_correct else "❌"
        print(f"   [小脑] 推断: ID {pred_id} {perc_icon} | 置信度 {conf*100:.1f}% | 耗时 {cnn_time*1000:.1f}ms")
        report_lines.append(f"🔍 小脑输出: Action_ID = {pred_id} {perc_icon} [置信度: {conf*100:.1f}%]")
        
        # 3. 大模型监督决策
        decision_json, llm_time = ask_llm(pred_id)
        llm_action_id = decision_json.get("Action_ID", -1)
        
        # 验证全链路（大模型输出）正确性
        is_pipe_correct = (llm_action_id == true_id)
        if is_pipe_correct: correct_pipeline += 1
        
        pipe_icon = "✅" if is_pipe_correct else "❌"
        print(f"   [大脑] 决策: Action_ID = {llm_action_id} {pipe_icon} | 耗时 {llm_time*1000:.1f}ms")
        report_lines.append(f"🧠 大脑决策: {pipe_icon} (耗时 {llm_time*1000:.1f}ms)")
        report_lines.append(json.dumps(decision_json, indent=4, ensure_ascii=False))
        report_lines.append("\n")

    # ==========================================
    # 5. 计算并打印最终成绩单
    # ==========================================
    total = len(test_files)
    perc_accuracy = (correct_perception / total) * 100
    pipe_accuracy = (correct_pipeline / total) * 100
    
    summary = (
        f"=========================================================\n"
        f"🏆 测试圆满结束！最终成绩单如下：\n"
        f"---------------------------------------------------------\n"
        f"🧠 小脑感知层准确率 : {perc_accuracy:6.2f}% ({correct_perception}/{total})\n"
        f"🤖 大脑全链路准确率 : {pipe_accuracy:6.2f}% ({correct_pipeline}/{total})\n"
        f"========================================================="
    )
    
    print("\n" + summary)
    report_lines.append(summary)

    # 顺延命名逻辑保存
    base_name = "pipeline_test_report"
    counter = 1
    while True:
        report_path = os.path.join(OUTPUT_DIR, f"{base_name}_{counter}.txt")
        if not os.path.exists(report_path):
            break
        counter += 1

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    print(f"💾 详细测试报告已自动生成至: {report_path}")

if __name__ == "__main__":
    run_end_to_end_test()