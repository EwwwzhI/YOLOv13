import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np

def verify_engine_load(engine_path):
    """验证 TensorRT 引擎是否能正确加载"""
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    
    try:
        # 反序列化引擎
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            engine = runtime.deserialize_cuda_engine(f.read())
        
        if engine is None:
            print("❌ 引擎加载失败")
            return False
        
        print("✅ 引擎加载成功")
        
        num_bindings = engine.num_io_tensors
        print(f"绑定数量: {num_bindings}")
        # 尝试获取每个绑定的详细信息
        print("绑定详细信息:")
        for i in range(num_bindings):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)
            shape = engine.get_tensor_shape(name)
            dtype = engine.get_tensor_dtype(name)
            
            print(f"  绑定 {i}: {name}, 模式: {mode}, 形状: {shape}, 类型: {dtype}")
        
        return True
        
    except Exception as e:
        print(f"❌ 引擎加载错误: {e}")
        return False

# 使用示例
verify_engine_load("../cfg/yolov13x.engine")