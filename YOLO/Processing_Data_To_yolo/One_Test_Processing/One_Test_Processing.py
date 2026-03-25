# Windows：避免 PyTorch 与 OpenCV/NumPy(MKL) 各自加载 libiomp5md.dll 导致 OMP Error #15。
# 必须在 import cv2 / numpy / torch 之前设置。
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from ultralytics import YOLO

# 1. 初始化姿态估计模型 
# 注意：首次运行会自动从 GitHub 下载该权重文件 (约 6MB)，速度极快。
# 这里使用目前 ultralytics 官方最稳定强大的 yolo11n-pose 架构。
print("⏳ 正在加载 YOLO 姿态模型...")
model = YOLO("yolo11n-pose.pt") 

# 2. 配置你的专属路径 (使用 r 前缀防止 Windows 路径中的 \ 被转义)
INPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\data\episode_520\images"
OUTPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\YOLO\Processing_Data_To_yolo\One_Test_Processing"

# 确保输出目录存在，如果不存在则自动创建
os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_single_episode():
    # 3. 检查输入目录并获取图片
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 错误: 找不到输入目录 {INPUT_DIR}")
        return

    # 筛选 jpg/png 并严格按数字顺序排序 (极其重要，防止时序错乱)
    image_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(('.jpg', '.png'))]
    image_files.sort(key=lambda x: int(x.split('.')[0])) 
    
    if len(image_files) == 0:
        print("❌ 错误: 文件夹中没有找到图片！")
        return
        
    print(f"📂 找到 {len(image_files)} 张图片，开始提取关键点...")
    
    video_keypoints = []
    
    # 4. 遍历每一帧图片
    for img_name in image_files:
        img_path = os.path.join(INPUT_DIR, img_name)
        frame = cv2.imread(img_path)
        
        if frame is None:
            print(f"⚠️ 警告: 无法读取图片 {img_name}")
            continue
            
        # YOLO 推理，verbose=False 关闭每张图的打印刷屏
        results = model(frame, verbose=False) 
        
        # 提取关键点 (如果检测到人)
        if results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
            # 提取画面中第一个人 (索引 0) 的 17 个关键点
            # 形状为 [17, 3]，包含 x, y, 置信度
            person_kpts = results[0].keypoints.data[0].cpu().numpy() 
            video_keypoints.append(person_kpts)
        else:
            # 如果这帧 YOLO 没看到人 (比如被完全遮挡)，复制上一帧或填 0
            if len(video_keypoints) > 0:
                video_keypoints.append(video_keypoints[-1])
            else:
                video_keypoints.append(np.zeros((17, 3)))
                
    # 5. 格式化张量形状 (强制对齐为 150 帧)
    tensor_array = np.array(video_keypoints)
    target_frames = 150
    
    print(f"🧩 原始提取帧数: {len(tensor_array)}")
    
    if len(tensor_array) > target_frames:
        tensor_array = tensor_array[:target_frames] # 截断多余的帧
        print(f"✂️ 已截断至 {target_frames} 帧")
    elif len(tensor_array) < target_frames:
        if len(tensor_array) > 0:
            # 补齐：用最后一帧的状态复制填充不够的帧数
            pad_length = target_frames - len(tensor_array)
            padding = np.tile(tensor_array[-1], (pad_length, 1, 1))
            tensor_array = np.concatenate((tensor_array, padding), axis=0)
            print(f"🩹 帧数不足，已在尾部补齐 {pad_length} 帧")
        else:
             tensor_array = np.zeros((target_frames, 17, 3))
             
    # 6. 保存为 .npy 文件
    save_path = os.path.join(OUTPUT_DIR, "episode_520.npy")
    np.save(save_path, tensor_array)
    
    print("\n========================================")
    print(f"✅ 测试成功！文件已保存至: {save_path}")
    print(f"📊 最终 Numpy 张量形状: {tensor_array.shape}  <-- 预期应为 (150, 17, 3)")
    print("========================================")

if __name__ == "__main__":
    process_single_episode()