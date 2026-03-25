import numpy as np
import os

# 配置你要检查的 npy 文件路径 (默认指向我们刚才测试生成的文件)
FILE_PATH = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\MediaPipe_Holistic\Processing_Data_To_MediaPipe_Holistic\One_Test_Processing\episode_001.npy"

def inspect_npy_file(file_path):
    if not os.path.exists(file_path):
        print(f"❌ 错误: 找不到文件 {file_path}")
        return

    try:
        # 1. 加载二进制矩阵数据
        data = np.load(file_path)
        
        # 2. 打印宏观物理信息
        print("==================================================")
        print("📊 NPY 数据矩阵体检报告")
        print("==================================================")
        print(f"📁 文件路径: {file_path}")
        print(f"📐 矩阵形状 (Shape): {data.shape}  <-- 预期应为 (150, 75, 3)")
        print(f"🗂️ 数据类型 (Dtype): {data.dtype}")
        print(f"⚖️ 文件大小: {os.path.getsize(file_path) / 1024:.2f} KB")
        print("--------------------------------------------------")
        
        # 3. 微观数据抽样 (检查第 80 帧，因为前 50 帧可能是静止的)
        if len(data.shape) == 3 and data.shape[1] == 75:
            print("🧐 核心关键点抽样透视 (以第 80 帧为例):")
            
            frame_idx = 80
            
            # A. 身体点抽样 (Index 0: 鼻子)
            nose = data[frame_idx, 0, :]
            print(f"👉 [身体] 鼻子 (Index 0): X={nose[0]:.4f}, Y={nose[1]:.4f}, 可见度={nose[2]:.4f}")
            
            # B. 左手点抽样 (Index 33: 左手掌根)
            left_wrist = data[frame_idx, 33, :]
            print(f"👉 [左手] 掌根 (Index 33): X={left_wrist[0]:.4f}, Y={left_wrist[1]:.4f}, 置信度={left_wrist[2]:.4f}")
            
            # C. 右手点抽样 (Index 62: 右手食指尖 -> 54是右手起点 + 8是食指尖)
            right_index_tip = data[frame_idx, 62, :]
            print(f"👉 [右手] 食指尖 (Index 62): X={right_index_tip[0]:.4f}, Y={right_index_tip[1]:.4f}, 置信度={right_index_tip[2]:.4f}")
            
            print("--------------------------------------------------")
            print("💡 评估指南：")
            print("- 如果 X 和 Y 都在 0.0 到 1.0 之间，说明归一化非常完美！")
            print("- 如果手的坐标全是 0.0，说明这一帧 MediaPipe 没有看清手（可能是手放下了或被遮挡）。")
        else:
            print("⚠️ 警告: 数据形状不是预期的 (Frames, 75, 3)，请检查提取脚本。")
            
        print("==================================================")
        
    except Exception as e:
        print(f"❌ 读取 NPY 文件时发生严重错误: {e}")

if __name__ == "__main__":
    inspect_npy_file(FILE_PATH)