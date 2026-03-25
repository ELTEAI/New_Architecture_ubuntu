import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import time
import urllib.request

# ==========================================
# 0. 准备 MediaPipe 模型
# ==========================================
MODEL_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\MediaPipe_Holistic"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "holistic_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("⏳ 正在下载 MediaPipe Holistic 模型...")
    url = "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)

# ==========================================
# 1. 路径配置
# ==========================================
BASE_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\data" 
OUTPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\MediaPipe_Holistic\Processed_Tensors"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def is_still_action(episode_num):
    """判断是否为静止动作 (101-150)"""
    return 101 <= episode_num <= 150

def extract_holistic_features(detection_result):
    """提取 75 个关键点 (身体33 + 左手21 + 右手21)。Tasks API 返回 List[NormalizedLandmark]，无按人嵌套。"""
    keypoints = np.zeros((75, 3))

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

    if detection_result.left_hand_landmarks:
        for i, lm in enumerate(detection_result.left_hand_landmarks):
            if 33 + i >= 54:
                break
            keypoints[33 + i] = [lm.x, lm.y, 1.0]

    if detection_result.right_hand_landmarks:
        for i, lm in enumerate(detection_result.right_hand_landmarks):
            if 54 + i >= 75:
                break
            keypoints[54 + i] = [lm.x, lm.y, 1.0]

    return keypoints

def process_all_episodes():
    print(f"🚀 开始批量提炼 MediaPipe 全身特征，目标文件夹: {OUTPUT_DIR}\n")
    start_time = time.time()
    processed_count = 0
    error_count = 0

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    # 注意：仅支持 min_hand_landmarks_confidence，没有 min_hand_detection_confidence
    options = vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=False,
        min_pose_detection_confidence=0.5,
        min_hand_landmarks_confidence=0.5,
    )
    
    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        for episode_num in range(1, 701):
            folder_name = f"episode_{episode_num:03d}"
            images_dir = os.path.join(BASE_DIR, folder_name, "images")
            
            if not os.path.exists(images_dir):
                error_count += 1
                continue

            image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png'))]
            image_files.sort(key=lambda x: int(x.split('.')[0]))
            
            if len(image_files) == 0:
                error_count += 1
                continue

            video_keypoints = []
            
            for img_name in image_files:
                img_path = os.path.join(images_dir, img_name)
                frame = cv2.imread(img_path)
                if frame is None: continue
                    
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                
                detection_result = landmarker.detect(mp_image)
                frame_features = extract_holistic_features(detection_result)
                video_keypoints.append(frame_features)
                
            # --- 核心：时序截断与对齐逻辑 ---
            tensor_array = np.array(video_keypoints)
            raw_frames = len(tensor_array)
            
            # 1. 容错对齐到 150 帧
            if raw_frames > 150:
                tensor_array = tensor_array[:150]
            elif raw_frames < 150:
                if raw_frames > 0:
                    pad_length = 150 - raw_frames
                    padding = np.tile(tensor_array[-1], (pad_length, 1, 1))
                    tensor_array = np.concatenate((tensor_array, padding), axis=0)
                else:
                    tensor_array = np.zeros((150, 75, 3))

            # 2. 根据动作类型精准切割出 100 帧
            if is_still_action(episode_num):
                final_tensor = tensor_array[-100:, :, :] # 静止: 取最后 100 帧
            else:
                final_tensor = tensor_array[50:150, :, :] # 动作: 掐掉前 50 帧静止期

            # 保存
            save_name = f"episode_{episode_num:03d}.npy"
            save_path = os.path.join(OUTPUT_DIR, save_name)
            np.save(save_path, final_tensor)
            
            processed_count += 1
            if processed_count % 50 == 0:
                print(f"✅ 已处理 {processed_count}/700 个样本... (最新: {save_name}, 形状: {final_tensor.shape})")

    total_time = time.time() - start_time
    print("\n==================================================")
    print(f"🎉 批量处理彻底完成！")
    print(f"📊 成功生成: {processed_count} 个终极 NPY 文件")
    print(f"❌ 失败/跳过: {error_count} 个文件夹")
    print(f"⏱️ 总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    print("==================================================")

if __name__ == "__main__":
    process_all_episodes()