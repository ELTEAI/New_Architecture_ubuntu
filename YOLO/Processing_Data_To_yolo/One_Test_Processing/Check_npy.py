import numpy as np

# 加载刚刚生成的文件
data = np.load(r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\YOLO\Processing_Data_To_yolo\One_Test_Processing\episode_001.npy")

# 打印一下形状确认
print("数据形状:", data.shape) 

# 查看第 80 帧，第 9 号关键点（左手腕）的 [X, Y, 置信度]
left_wrist = data[80, 9, :]
print(f"第 80 帧左手腕数据: X={left_wrist[0]:.1f}, Y={left_wrist[1]:.1f}, 置信度={left_wrist[2]:.2f}")