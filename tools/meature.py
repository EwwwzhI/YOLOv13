import cv2
import time
import numpy as np
from ultralytics import YOLO

def measure_inference_speed(model_path, image_path, num_iterations=100, warmup_iterations=10):
    """
    测量 YOLO 模型的推理速度
    
    Args:
        model_path (str): YOLO 模型路径
        image_path (str): 测试图像路径
        num_iterations (int): 测量迭代次数
        warmup_iterations (int): 预热迭代次数（不计算在结果内）
    """
    # 加载模型
    model = YOLO(model_path)
    
    # 加载测试图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法加载图像: {image_path}")
        return
    
    # 预热运行（不计算时间）
    print("进行预热运行...")
    for _ in range(warmup_iterations):
        _ = model(image, verbose=False)
    
    # 测量推理时间
    print(f"开始测量 {num_iterations} 次推理...")
    inference_times = []
    
    for i in range(num_iterations):
        start_time = time.perf_counter()
        
        # 执行推理
        results = model(image, verbose=False)
        
        end_time = time.perf_counter()
        inference_time = (end_time - start_time) * 1000  # 转换为毫秒
        inference_times.append(inference_time)
        
        # if (i + 1) % 10 == 0:
        #     print(f"已完成 {i + 1}/{num_iterations} 次推理")
    
    # 计算统计数据
    inference_times = np.array(inference_times)
    avg_time = np.mean(inference_times)
    min_time = np.min(inference_times)
    max_time = np.max(inference_times)
    std_time = np.std(inference_times)
    fps = 1000 / avg_time  # 计算 FPS
    
    # 打印结果
    print("\n=== 推理速度测量结果 ===")
    print(f"测试图像: {image_path}")
    print(f"模型: {model_path}")
    print(f"迭代次数: {num_iterations}")
    print(f"平均推理时间: {avg_time:.2f} ms")
    print(f"最小推理时间: {min_time:.2f} ms")
    print(f"最大推理时间: {max_time:.2f} ms")
    print(f"标准差: {std_time:.2f} ms")
    print(f"FPS: {fps:.2f}")
    
    return {
        "avg_time": avg_time,
        "min_time": min_time,
        "max_time": max_time,
        "std_time": std_time,
        "fps": fps
    }

def measure_video_inference_speed(model_path, video_path, num_frames=100):
    """
    测量视频上的推理速度（包括解码时间）
    """
    # 加载模型
    model = YOLO(model_path)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    num_frames = min(num_frames, total_frames)
    
    print(f"视频总帧数: {total_frames}, 测试帧数: {num_frames}")
    
    # 预热运行
    print("进行预热运行...")
    ret, frame = cap.read()
    for _ in range(5):
        _ = model(frame, verbose=False)
    
    # 重置视频
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # 测量端到端处理时间
    processing_times = []
    
    for i in range(num_frames):
        start_time = time.perf_counter()
        
        # 读取帧
        ret, frame = cap.read()
        if not ret:
            break
        
        # 执行推理
        results = model(frame, verbose=False)
        
        end_time = time.perf_counter()
        processing_time = (end_time - start_time) * 1000  # 转换为毫秒
        processing_times.append(processing_time)
        
        # if (i + 1) % 10 == 0:
        #     print(f"已处理 {i + 1}/{num_frames} 帧")
    
    cap.release()
    
    # 计算统计数据
    processing_times = np.array(processing_times)
    avg_time = np.mean(processing_times)
    fps = 1000 / avg_time
    
    print("\n=== 视频处理速度测量结果 ===")
    print(f"视频: {video_path}")
    print(f"测试帧数: {num_frames}")
    print(f"平均处理时间: {avg_time:.2f} ms")
    print(f"FPS: {fps:.2f}")
    
    return {
        "avg_time": avg_time,
        "fps": fps
    }

if __name__ == "__main__":
    # 测量单图像推理速度
    image_results = measure_inference_speed(
        model_path="../cfg/yolov13x.pt",  # 替换为您的模型路径
        image_path="../datas/run.jpg",  # 替换为测试图像路径
        num_iterations=500,
        warmup_iterations=10
    )
    
    # 测量视频处理速度
    video_results = measure_video_inference_speed(
        model_path="../cfg/yolov13x.pt",  # 替换为您的模型路径
        video_path="../datas/basketball.mp4",  # 替换为测试视频路径
        num_frames=1000
    )