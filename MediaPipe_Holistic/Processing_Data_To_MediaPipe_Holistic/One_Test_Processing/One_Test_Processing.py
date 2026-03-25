import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import urllib.request

# ==========================================
# 0. 自动下载最新的 Holistic Tasks 模型文件
# ==========================================
MODEL_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\MediaPipe_Holistic"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "holistic_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("⏳ 正在下载 MediaPipe Holistic 官方最新模型 (约 30MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("✅ 模型下载完成！")

# ==========================================
# 1. 路径配置
# ==========================================
INPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\data\episode_001\images"
OUTPUT_NPY_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\MediaPipe_Holistic\Processing_Data_To_MediaPipe_Holistic\One_Test_Processing"
OUTPUT_PIC_DIR = os.path.join(OUTPUT_NPY_DIR, "picture")

os.makedirs(OUTPUT_NPY_DIR, exist_ok=True)
os.makedirs(OUTPUT_PIC_DIR, exist_ok=True)

def extract_holistic_features_tasks(detection_result):
    """
    核心魔法：从 Tasks API 的返回对象中剥离坐标，打包成 CNN 标准矩阵。
    总共 75 个关键点 = 33(身体) + 21(左手) + 21(右手)
    """
    keypoints = np.zeros((75, 3))
    
    # A. 提取身体骨架 (索引 0-32)
    # Tasks API：pose_landmarks 已是 List[NormalizedLandmark]，不是「按人再包一层」
    if detection_result.pose_landmarks:
        for i, lm in enumerate(detection_result.pose_landmarks):
            if i >= 33:
                break
            if lm.visibility is not None:
                vis = lm.visibility
            elif lm.presence is not None:
                vis = lm.presence
            else:
                vis = 1.0
            keypoints[i] = [lm.x, lm.y, vis]

    # B. 提取左手手指 (索引 33-53)
    if detection_result.left_hand_landmarks:
        for i, lm in enumerate(detection_result.left_hand_landmarks):
            if 33 + i >= 54:
                break
            keypoints[33 + i] = [lm.x, lm.y, 1.0]

    # C. 提取右手手指 (索引 54-74)
    if detection_result.right_hand_landmarks:
        for i, lm in enumerate(detection_result.right_hand_landmarks):
            if 54 + i >= 75:
                break
            keypoints[54 + i] = [lm.x, lm.y, 1.0]
            
    return keypoints

def process_single_episode_tasks():
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 错误: 找不到输入目录 {INPUT_DIR}")
        return

    # 获取并严格按数字排序图片
    image_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(('.jpg', '.png'))]
    image_files.sort(key=lambda x: int(x.split('.')[0])) 
    
    if not image_files:
        print("❌ 错误: 文件夹中没有找到图片！")
        return
        
    print(f"📂 找到 {len(image_files)} 张图片，启动全新 Tasks API 引擎...")
    
    video_keypoints = []
    
    # ==========================================
    # 2. 初始化全新的 Tasks API Landmarker
    # ==========================================
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=False,
        min_pose_detection_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
    )
    
    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        for img_name in image_files:
            img_path = os.path.join(INPUT_DIR, img_name)
            frame = cv2.imread(img_path)
            
            if frame is None:
                continue
                
            # 转换为 MediaPipe 专属的 Image 对象
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            
            # ==========================================
            # 3. 核心推理
            # ==========================================
            detection_result = landmarker.detect(mp_image)
            
            # 提取 75 个关键点并保存
            frame_features = extract_holistic_features_tasks(detection_result)
            video_keypoints.append(frame_features)
            
            # ==========================================
            # 4. 纯净版原生可视化渲染 (规避旧版兼容性)
            # ==========================================
            image_bgr = frame.copy()
            h, w, _ = image_bgr.shape
            
            for idx, pt in enumerate(frame_features):
                x, y, conf = pt
                # 置信度大于 0.2 才画上去
                if conf > 0.2:
                    # 归一化比例还原为真实像素
                    px, py = int(x * w), int(y * h)
                    
                    # 颜色区分：身体绿，左手蓝，右手红
                    if idx < 33: color = (0, 255, 0)
                    elif idx < 54: color = (255, 0, 0)
                    else: color = (0, 0, 255)
                    
                    cv2.circle(image_bgr, (px, py), 4, color, -1)
                
            save_pic_path = os.path.join(OUTPUT_PIC_DIR, img_name)
            cv2.imwrite(save_pic_path, image_bgr)
            
    # ==========================================
    # 5. 张量对齐与保存
    # ==========================================
    tensor_array = np.array(video_keypoints)
    target_frames = 150
    
    if len(tensor_array) > target_frames:
        tensor_array = tensor_array[:target_frames]
    elif len(tensor_array) < target_frames:
        if len(tensor_array) > 0:
            pad_length = target_frames - len(tensor_array)
            padding = np.tile(tensor_array[-1], (pad_length, 1, 1))
            tensor_array = np.concatenate((tensor_array, padding), axis=0)
        else:
            tensor_array = np.zeros((target_frames, 75, 3))
             
    save_npy_path = os.path.join(OUTPUT_NPY_DIR, "episode_001.npy")
    np.save(save_npy_path, tensor_array)
    
    print("\n========================================")
    print(f"✅ 基于全新 Tasks API 的测试彻底成功！")
    print(f"🖼️ 渲染图片已安全存入: {OUTPUT_PIC_DIR}")
    print(f"🧠 全新 Numpy 张量形状: {tensor_array.shape}  <-- 期待的终极密码")
    print("========================================")

if __name__ == "__main__":
    process_single_episode_tasks()