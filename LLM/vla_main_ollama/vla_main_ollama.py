import cv2
import time
import json
import threading
import queue
import requests
import numpy as np
# 注意：这里需要引入你之前写好的 MediaPipe 和 1D-CNN+GRU 模型类
# from your_model_file import RobotGestureClassifier, extract_holistic_features 

# ==========================================
# 0. 全局配置与进程间通信通道
# ==========================================
# 这是一个线程安全的信箱，感知层把看到的动作扔进去，监督层拿出来处理
action_queue = queue.Queue(maxsize=5) 

# ==========================================
# 1. 语义监督层核心 (LLM 大脑线程)
# ==========================================
class VLASupervisorThread(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True # 主程序退出时，此线程自动销毁
        self.is_busy = False
        self.current_mode = 0
        self.ollama_url = "http://localhost:11434/api/generate"
        
        # 👑 极其严苛的系统提示词
        self.system_prompt = """你是一个机器狗的底层语义调度中枢。
输入: 当前动作 ID。
规则:
- 0: 招手 (Mode 1, vx=0, vy=0, w=0)
- 1: 静止 (Mode 0)
- 2: 退后 (Mode 1, vx=-0.3)
- 3: 左横移 (Mode 1, vy=0.3)
- 4: 右横移 (Mode 1, vy=-0.3)
- 5: 左转 (Mode 1, w=0.5)
- 6: 右转 (Mode 1, w=-0.5)
- 7: 坐下 (Mode 2)
- 12: 拜年 (Mode 2)
输出: 必须且只能是合法的 JSON，不要包含任何 markdown 标记或其他文本。格式如下：
{"Target_Mode": 0/1/2, "Action_ID": int, "Speed": {"vx": 0.0, "vy": 0.0, "omega": 0.0}, "Status_Block": true/false}"""

    def ask_ollama(self, action_id):
        payload = {
            "model": "qwen2.5:1.5b",
            "prompt": f"{self.system_prompt}\n\n当前输入动作 ID: {action_id}。请输出 JSON 指令。",
            "stream": False,
            "format": "json" # 强制输出 JSON 格式
        }
        try:
            start_t = time.time()
            res = requests.post(self.ollama_url, json=payload, timeout=2.0)
            decision = json.loads(res.json()['response'])
            print(f"🧠 [LLM 思考耗时]: {(time.time() - start_t)*1000:.1f} ms")
            return decision
        except Exception as e:
            print(f"❌ [大脑连接异常]: {e}")
            return None

    def run(self):
        print("🟢 [语义监督层] 大脑线程已启动，正在监听神经信号...")
        while True:
            # 阻塞式等待，直到队列里有新的动作 ID
            action_id = action_queue.get()
            
            # --- 硬件级防线 ---
            if self.is_busy:
                print(f"🛡️ [监督器拦截] 系统正在执行 Mode 2 动作，丢弃新指令 ID: {action_id}")
                action_queue.task_done()
                continue

            print(f"📩 [监督器收到信号] 准备分析动作 ID: {action_id}")
            decision = self.ask_ollama(action_id)
            
            if decision:
                self.execute_decision(decision)
                
            action_queue.task_done()

    def execute_decision(self, decision):
        mode = decision.get("Target_Mode", 0)
        action = decision.get("Action_ID", 0)
        
        if mode == 2:
            self.is_busy = True
            print(f"🚀 [执行 API] >> 进入阻塞状态，执行特殊动作 ID: {action}")
            # [模拟物理执行时间] 未来这里将替换为调用 Unitree SDK
            time.sleep(4) 
            self.is_busy = False
            print("🔓 [API 完成] >> 动作结束，状态锁已释放。")
            
        elif mode == 1:
            speeds = decision.get("Speed", {})
            print(f"🏎️ [UDP 速度下发] >> vx={speeds.get('vx',0)}, vy={speeds.get('vy',0)}, w={speeds.get('omega',0)}")
            
        elif mode == 0:
            print("🛑 [制动] >> 下发零速度指令，保持静止。")


# ==========================================
# 2. 视觉反射层核心 (摄像头 + 推理线程)
# ==========================================
def perception_loop():
    print("👁️ [视觉反射层] 摄像头已开启...")
    # TODO: 这里放入你 live_inference_mp.py 里的模型加载和 MediaPipe 初始化代码
    
    cap = cv2.VideoCapture(0)
    last_action_id = -1
    cooldown_frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # --- 模拟推理过程 (请替换为你真实的 1D-CNN + GRU 推理代码) ---
        # 假设这里经过 MediaPipe 提取和 GRU 计算，得出了结果
        # predicted_id, confidence = your_model(frame_buffer)
        
        # 这里用键盘按键模拟你的手势识别结果，方便你在没有连模型时测试通信链路！
        key = cv2.waitKey(1) & 0xFF
        predicted_id = -1
        confidence = 0.99
        
        if key == ord('w'): predicted_id = 2  # 模拟退后
        elif key == ord('a'): predicted_id = 3 # 模拟左移
        elif key == ord('s'): predicted_id = 7 # 模拟坐下 (Mode 2)
        elif key == ord('b'): predicted_id = 12 # 模拟拜年 (Mode 2)
        elif key == ord('q'): break
        
        # --- 动作防抖与信号发送逻辑 ---
        if cooldown_frames > 0:
            cooldown_frames -= 1
            
        elif predicted_id != -1 and predicted_id != last_action_id and confidence > 0.85:
            # 只有当动作改变，且置信度高时，才向大脑发送信号
            if not action_queue.full():
                action_queue.put(predicted_id)
                last_action_id = predicted_id
                cooldown_frames = 30 # 发送信号后冷却 30 帧（1秒），防止疯狂发请求

        cv2.putText(frame, "Press 'W/A' for Move, 'S/B' for Sit/Scrape, 'Q' to quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Perception Layer (Press Keys to Simulate)", frame)

    cap.release()
    cv2.destroyAllWindows()


# ==========================================
# 3. 引擎点火
# ==========================================
if __name__ == "__main__":
    # 1. 启动大脑线程（后台运行）
    supervisor = VLASupervisorThread()
    supervisor.start()
    
    # 2. 启动感知主循环（前台运行，接管 OpenCV 窗口）
    perception_loop()
    
    print("🏁 系统已安全关闭。")