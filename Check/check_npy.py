import numpy as np

def read_npy_file(file_path):
    """
    读取.npy文件并返回其中的数据，支持显示全部数据
    
    参数:
        file_path (str): .npy文件的路径（绝对路径或相对路径）
    
    返回:
        numpy.ndarray: 从.npy文件中读取的数组数据
    """
    try:
        # 核心读取操作
        data = np.load(file_path)
        
        # 打印文件基本信息
        print(f"✅ 成功读取文件: {file_path}")
        print(f"📊 数据类型: {data.dtype}")
        print(f"📏 数据形状: {data.shape}")
        print(f"🔢 数据维度: {data.ndim}")
        print(f"📈 数据总数: {data.size}")
        
        # 显示全部数据（优化格式，避免科学计数法）
        print("\n=====================================")
        print("📝 全部数据:")
        print("=====================================")
        # 设置numpy打印选项，显示全部数据且不用科学计数法
        np.set_printoptions(
            suppress=True,    # 禁用科学计数法
            linewidth=150,    # 每行字符数，避免换行混乱
            threshold=np.inf  # 显示全部数据（无截断）
        )
        print(data)
        
        return data
    
    # 处理文件不存在的情况
    except FileNotFoundError:
        print(f"❌ 错误：找不到文件 '{file_path}'，请检查文件路径是否正确")
        return None
    
    # 处理文件损坏或格式错误的情况
    except ValueError:
        print(f"❌ 错误：文件 '{file_path}' 不是有效的.npy文件，或文件已损坏")
        return None
    
    # 处理其他未知错误
    except Exception as e:
        print(f"❌ 读取文件时发生未知错误: {str(e)}")
        return None

# 主程序入口
if __name__ == "__main__":
    # 使用原始字符串写法的路径（避免转义问题）
    npy_file_path = r"D:\unitree_go2_vla_adapter_dataset\New_Architecture\YOLO\Processed_Tensors\episode_001.npy"
    
    # 调用函数读取文件
    npy_data = read_npy_file(npy_file_path)
    
    # 如果读取成功，可继续后续处理
    if npy_data is not None:
        print(f"\n📈 数据平均值: {np.mean(npy_data):.4f}")