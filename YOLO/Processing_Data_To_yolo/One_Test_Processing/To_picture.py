# Windows：避免 PyTorch 与 OpenCV 各自加载 libiomp5md.dll 导致 OMP Error #15。
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
from ultralytics import YOLO

def visualize_keypoints():
    print("⏳ 正在加载 YOLO 姿态模型...")
    # 使用与提取数据时相同的模型
    model = YOLO("yolo11n-pose.pt") 
    
    # 1. 路径配置
    INPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\data\episode_520\images"
    OUTPUT_DIR = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\YOLO\Processing_Data_To_yolo\One_Test_Processing\picture"
    
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 2. 读取并排序图片
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 错误: 找不到输入目录 {INPUT_DIR}")
        return
        
    image_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(('.jpg', '.png'))]
    image_files.sort(key=lambda x: int(x.split('.')[0]))
    
    if not image_files:
        print("❌ 错误: 文件夹中没有找到图片！")
        return
        
    print(f"📂 找到 {len(image_files)} 张图片，开始渲染骨架...")
    
    # 3. 遍历图片并渲染
    for img_name in image_files:
        img_path = os.path.join(INPUT_DIR, img_name)
        
        # YOLO 直接读取路径进行推理
        results = model(img_path, verbose=False)
        
        # 核心魔法：.plot() 会自动在原图上画出边界框和 17 个关键点及骨架连线
        # conf=True 显示置信度，kpt_radius=4 设置关键点圆圈的大小，kpt_line=True 画出骨架连线
        annotated_frame = results[0].plot(kpt_radius=5, kpt_line=True)
        
        # 4. 保存渲染后的图片
        save_path = os.path.join(OUTPUT_DIR, img_name)
        cv2.imwrite(save_path, annotated_frame)
        
        # 打印进度（为了不刷屏，可以每 10 帧打印一次，或者全部打印）
        print(f"🖌️ 已渲染并保存: {img_name}")
        
    print("\n========================================")
    print(f"✅ 可视化测试完成！")
    print(f"请打开文件夹查看结果: {OUTPUT_DIR}")
    print("========================================")

if __name__ == "__main__":
    visualize_keypoints()