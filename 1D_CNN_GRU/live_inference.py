import cv2
import torch
import numpy as np
from collections import deque
from ultralytics import YOLO

# 1. 导入你刚刚训练好的网络架构 (假设你的训练脚本名叫 train.py)
# 如果你把网络类写在别的文件里，请修改这里的 import
from train import RobotGestureClassifier 

def run_live_inference():
    print("⏳ 正在加载系统组件...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ---------------------------------------------------------
    # 2. 加载双模型 (YOLO26 感知 + 1D-CNN 大脑)
    # ---------------------------------------------------------
    # 加载你的 YOLO26 姿态模型
    yolo_model = YOLO("yolo26n-pose.pt") 
    
    # 加载你刚刚炼好的 GRU 大脑权重
    MODEL_WEIGHTS = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\1D_CNN_GRU\trained_model\best_gesture_model.pth"
    action_model = RobotGestureClassifier(num_classes=13).to(device)
    action_model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    action_model.eval() # 极其重要：切换到推理模式，关闭 Dropout
    print("✅ 大脑模型加载完毕！")

    # ---------------------------------------------------------
    # 3. 动作字典映射 (显示在屏幕上用)
    # ---------------------------------------------------------
    action_names = {
        0: "Wave (招手)", 1: "Still (静止)", 2: "Push Back (退后)", 
        3: "Lateral Left (左横移)", 4: "Lateral Right (右横移)", 
        5: "Rotate Left (左转)", 6: "Rotate Right (右转)", 
        7: "Sit (坐下)", 8: "Rise (起立)", 9: "Stretch (伸懒腰)", 
        10: "Wallow (打滚)", 11: "Pose (摆姿势)", 12: "Scrape (拜年)"
    }

    # ---------------------------------------------------------
    # 4. 初始化视频流与帧缓冲区
    # ---------------------------------------------------------
    cap = cv2.VideoCapture(0) # 0 通常是电脑自带摄像头，外接摄像头可能是 1
    if not cap.isOpened():
        print("❌ 无法打开摄像头！")
        return

    # 核心：我们需要一个长度永远为 100 的队列来存储最近 100 帧的骨架
    # 先用全 0 矩阵填满它
    frame_buffer = deque(maxlen=100)
    for _ in range(100):
        frame_buffer.append(np.zeros((17, 3)))

    print("🎥 摄像头已开启！请站在镜头前做动作 (按 'q' 键退出)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 镜像翻转画面，让你看着舒服点（像照镜子）
        frame = cv2.flip(frame, 1)

        # A. YOLO 提取关键点
        results = yolo_model(frame, verbose=False)
        annotated_frame = results[0].plot(kpt_line=True, kpt_radius=4) # 画出骨架

        current_kpts = np.zeros((17, 3))
        if results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
            # 拿到画面中第一个人的 17 个点
            current_kpts = results[0].keypoints.data[0].cpu().numpy()

        # 把最新一帧的骨架塞进队列右边（最老的一帧会自动从左边被挤掉）
        frame_buffer.append(current_kpts)

        # B. 组织数据给大脑进行推理
        # 将队列转换成 numpy 数组 -> shape: (100, 17, 3)
        input_data = np.array(frame_buffer) 
        
        # 转换为 Tensor，展平，并增加 Batch 维度 -> shape: (1, 100, 51)
        input_tensor = torch.from_numpy(input_data).float()
        input_tensor = input_tensor.view(100, -1).unsqueeze(0).to(device)

        # 大脑思考
        with torch.no_grad():
            outputs = action_model(input_tensor)
            
            # 使用 softmax 获取每个动作的概率
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            predicted_id = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_id].item()

        # C. 屏幕 UI 显示
        # 只有当置信度比较高时才显示结果（防误触）
        if confidence > 0.75:
            action_text = f"Action: {action_names[predicted_id]} ({confidence*100:.1f}%)"
            color = (0, 255, 0) # 绿色
        else:
            action_text = f"Action: Unsure / Transitioning..."
            color = (0, 165, 255) # 橙色

        cv2.putText(annotated_frame, action_text, (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

        # 显示画面
        cv2.imshow("VLA Gesture Control Demo", annotated_frame)

        # 按 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_live_inference()