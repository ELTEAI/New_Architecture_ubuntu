# Windows：避免 PyTorch 与 OpenCV/NumPy(MKL) 各自加载 libiomp5md.dll 导致 OMP Error #15。
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time

# 推理设备：有 CUDA 用 GPU（推荐 PytorchGPU 环境），否则回退 CPU
USE_CUDA = torch.cuda.is_available()
DEVICE = 0 if USE_CUDA else "cpu"

# 1. 初始化 YOLO 姿态模型
print("⏳ 正在加载 YOLO26n-pose 模型...")
model = YOLO("yolo26n-pose.pt")
if USE_CUDA:
    model.to("cuda")
print(f"📌 推理设备: {torch.cuda.get_device_name(0) if USE_CUDA else 'CPU'}")

# 2. 路径配置 (请核对原始图像数据存放的根目录)
# 假设你的 700 个文件夹都在这个 data 目录下
BASE_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\data" 
OUTPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\YOLO\Processed_Tensors"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def is_still_action(episode_num):
    """
    判断当前 episode 是否为“完全静止”动作 (101-150)
    注意：为了避免区间重叠，设定招手为 1-100，静止为 101-150
    """
    return 101 <= episode_num <= 150

def process_all_episodes():
    print(f"🚀 开始批量处理，目标文件夹: {OUTPUT_DIR}\n")
    start_time = time.time()
    
    processed_count = 0
    error_count = 0

    # 3. 遍历 1 到 700 所有的 episode
    for episode_num in range(1, 701):
        # 格式化文件夹名称，例如 episode_001
        folder_name = f"episode_{episode_num:03d}"
        images_dir = os.path.join(BASE_DIR, folder_name, "images")
        
        if not os.path.exists(images_dir):
            print(f"⚠️ 警告: 找不到目录 {images_dir}，已跳过。")
            error_count += 1
            continue

        # 获取并严格按数字排序图片
        image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png'))]
        image_files.sort(key=lambda x: int(x.split('.')[0]))
        
        if len(image_files) == 0:
            print(f"⚠️ 警告: {folder_name} 中没有图片，已跳过。")
            error_count += 1
            continue

        video_keypoints = []
        
        # 4. 逐帧提取关键点
        for img_name in image_files:
            img_path = os.path.join(images_dir, img_name)
            frame = cv2.imread(img_path)
            
            if frame is None:
                continue
                
            results = model(frame, verbose=False, device=DEVICE)
            
            if results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
                person_kpts = results[0].keypoints.data[0].cpu().numpy() 
                video_keypoints.append(person_kpts)
            else:
                # 没检测到人时，复制上一帧或填 0 保持时序连贯
                if len(video_keypoints) > 0:
                    video_keypoints.append(video_keypoints[-1])
                else:
                    video_keypoints.append(np.zeros((17, 3)))
                    
        # 5. 时序截断与对齐逻辑 (核心)
        tensor_array = np.array(video_keypoints)
        raw_frames = len(tensor_array)
        
        # 先统一标准到 150 帧 (容错处理：万一某段视频只有 148 帧)
        if raw_frames > 150:
            tensor_array = tensor_array[:150]
        elif raw_frames < 150:
            if raw_frames > 0:
                pad_length = 150 - raw_frames
                padding = np.tile(tensor_array[-1], (pad_length, 1, 1))
                tensor_array = np.concatenate((tensor_array, padding), axis=0)
            else:
                tensor_array = np.zeros((150, 17, 3))

        # 🎯 根据动作 ID 执行 100 帧截取
        if is_still_action(episode_num):
            # 完全静止 (101-150): 随便截取 100 帧，这里取最后 100 帧
            final_tensor = tensor_array[-100:, :, :]
        else:
            # 其他所有动作: 剔除前 50 帧的静止期，保留 [50:150] 这 100 帧
            final_tensor = tensor_array[50:150, :, :]

        # 6. 保存为 .npy
        save_name = f"episode_{episode_num:03d}.npy"
        save_path = os.path.join(OUTPUT_DIR, save_name)
        np.save(save_path, final_tensor)
        
        processed_count += 1
        
        # 每处理 50 个打印一次进度，避免刷屏
        if processed_count % 50 == 0:
            print(f"✅ 已处理 {processed_count}/700 个样本... (最新: {save_name}, 形状: {final_tensor.shape})")

    # 打印最终统计
    total_time = time.time() - start_time
    print("\n==================================================")
    print(f"🎉 批量处理彻底完成！")
    print(f"📊 成功生成: {processed_count} 个文件")
    print(f"❌ 失败/跳过: {error_count} 个文件夹")
    print(f"⏱️ 总耗时: {total_time:.2f} 秒 ({total_time/60:.2f} 分钟)")
    print(f"📁 数据已安全存放至: {OUTPUT_DIR}")
    print("==================================================")

if __name__ == "__main__":
    process_all_episodes()