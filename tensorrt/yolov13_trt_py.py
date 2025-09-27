import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import time
import cv2
import warnings
import argparse
import os
from typing import List, Tuple, Optional, Dict, Any
from collections import deque

warnings.filterwarnings("ignore", category=DeprecationWarning, module="numpy.core")

# COCO 类别标签
COCO_CLASSES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
                "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
                "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
                "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
                "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
                "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
                "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
                "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]

# 常量配置
CONF_THRESH = 0.5
IOU_THRESHOLD = 0.4
INPUT_WIDTH = 640
INPUT_HEIGHT = 640

class TRTEngine:
    def __init__(self, engine_path: str):
        """初始化 TensorRT 引擎"""
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine_path = engine_path
        self.engine = None
        self.context = None
        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = cuda.Stream()
        
        self._load_engine()
        self._setup_bindings()
        
    def _load_engine(self):
        """加载 TensorRT 引擎"""
        with open(self.engine_path, "rb") as f:
            engine_data = f.read()
        
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        
        if self.engine is None:
            raise RuntimeError("Failed to deserialize engine.")
            
        self.context = self.engine.create_execution_context()
        
    def _setup_bindings(self):
        """设置输入输出绑定"""
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = self.engine.get_tensor_dtype(name)
            shape = self.engine.get_tensor_shape(name)
            
            # 将 TRT 数据类型转换为 numpy 数据类型
            if dtype == trt.DataType.FLOAT:
                np_dtype = np.float32
            elif dtype == trt.DataType.HALF:
                np_dtype = np.float16
            elif dtype == trt.DataType.INT32:
                np_dtype = np.int32
            elif dtype == trt.DataType.INT8:
                np_dtype = np.int8
            else:
                raise TypeError(f"Unsupported data type: {dtype}")
            
            size = trt.volume(shape)
            host_mem = cuda.pagelocked_empty(size, np_dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self.bindings.append(int(device_mem))

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append({
                    'name': name, 
                    'host': host_mem, 
                    'device': device_mem, 
                    'dtype': np_dtype,
                    'shape': shape
                })
            else:
                self.outputs.append({
                    'name': name, 
                    'host': host_mem, 
                    'device': device_mem, 
                    'dtype': np_dtype,
                    'shape': shape
                })
                
        print(f"Engine loaded: {self.engine_path}")
        print(f"Input: {self.inputs[0]['shape']} ({self.inputs[0]['dtype']})")
        for i, out in enumerate(self.outputs):
            print(f"Output {i}: {out['shape']} ({out['dtype']})")
    
    def infer(self, input_data: np.ndarray) -> List[np.ndarray]:
        """执行推理"""
        # 确保输入数据类型匹配
        if self.inputs[0]['dtype'] != input_data.dtype:
            input_data = input_data.astype(self.inputs[0]['dtype'])
            
        # 拷贝输入数据
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        
        # 设置输入输出绑定
        for inp in self.inputs:
            self.context.set_tensor_address(inp['name'], inp['device'])
        for out in self.outputs:
            self.context.set_tensor_address(out['name'], out['device'])
            
        # 执行推理
        self.context.execute_async_v3(self.stream.handle)
        
        # 拷贝输出数据
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], self.stream)
            
        # 同步流
        self.stream.synchronize()
        
        # 返回输出数据
        return [out['host'].copy().reshape(out['shape']) for out in self.outputs]
    
    def close(self):
        """显式释放资源"""
        # 释放设备内存
        for inp in self.inputs:
            if 'device' in inp and inp['device']:
                inp['device'].free()
                inp['device'] = None
                
        for out in self.outputs:
            if 'device' in out and out['device']:
                out['device'].free()
                out['device'] = None
                
        # 在 PyCUDA 中，Stream 对象不需要显式销毁
        # 只需将其设置为 None，让垃圾回收器处理
        if hasattr(self, 'stream'):
            self.stream = None
            
        # 清理上下文和引擎
        if self.context:
            self.context = None
            
        if self.engine:
            self.engine = None
            
        print("Engine resources released.")
    
    def __enter__(self):
        """支持上下文管理器"""
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文时自动清理"""
        self.close()

def preprocess_image(image: np.ndarray, target_size: Tuple[int, int] = (640, 640)) -> Tuple[np.ndarray, float, Tuple[int, int], Tuple[int, int]]:
    """预处理图像以适应模型输入，保持宽高比"""
    orig_h, orig_w = image.shape[:2]
    
    # 计算缩放比例并调整大小
    r = min(target_size[0] / orig_w, target_size[1] / orig_h)
    new_w = int(orig_w * r)
    new_h = int(orig_h * r)
    
    # 调整大小
    resized = cv2.resize(image, (new_w, new_h))
    
    # 添加填充
    pad_w = (target_size[0] - new_w) // 2
    pad_h = (target_size[1] - new_h) // 2
    
    padded = cv2.copyMakeBorder(
        resized, pad_h, pad_h, pad_w, pad_w, 
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    
    # 转换为通道优先并归一化
    padded = padded.astype(np.float32) / 255.0
    padded = np.transpose(padded, (2, 0, 1))
    
    return np.ascontiguousarray(padded), r, (pad_w, pad_h), (orig_w, orig_h)

def postprocess_detections(output: np.ndarray, ratio: float, pad: Tuple[int, int], orig_size: Tuple[int, int], 
                          conf_threshold: float = 0.5, iou_threshold: float = 0.4) -> List[List[float]]:
    """后处理检测结果"""
    # 假设输出形状为 (84, 8400)
    if output.shape[0] != 84 or output.shape[1] != 8400:
        raise ValueError(f"Unexpected output shape: {output.shape}. Expected (84, 8400)")
    
    # 解析输出
    num_boxes = output.shape[1]
    x_c = output[0, :]  # 中心 x
    y_c = output[1, :]  # 中心 y
    w = output[2, :]    # 宽
    h = output[3, :]    # 高
    conf = output[4:84, :]  # (80, 8400), nc=80

    # 计算最大置信度和类别 ID
    max_conf = np.max(conf, axis=0)  # (8400,)
    cls_id = np.argmax(conf, axis=0)  # (8400,) -> 0-79

    # 过滤低置信度
    keep = max_conf > conf_threshold
    if not np.any(keep):
        return []

    pad_w, pad_h = pad
    orig_w, orig_h = orig_size
    valid_boxes = []
    
    for i in range(num_boxes):
        if keep[i]:
            # 转为左上右下
            x1 = x_c[i] - w[i] / 2
            y1 = y_c[i] - h[i] / 2
            x2 = x_c[i] + w[i] / 2
            y2 = y_c[i] + h[i] / 2

            # 去填充并缩放回原图
            x1 = (x1 - pad_w) / ratio
            y1 = (y1 - pad_h) / ratio
            x2 = (x2 - pad_w) / ratio
            y2 = (y2 - pad_h) / ratio

            # 裁剪到图像边界
            x1 = max(0, min(orig_w, x1))
            y1 = max(0, min(orig_h, y1))
            x2 = max(0, min(orig_w, x2))
            y2 = max(0, min(orig_h, y2))

            if x1 >= x2 or y1 >= y2:
                continue

            cls = int(cls_id[i])
            if cls < 0 or cls >= len(COCO_CLASSES):
                continue

            valid_boxes.append([x1, y1, x2, y2, max_conf[i], cls])

    # NMS
    return non_max_suppression(valid_boxes, iou_threshold)

def non_max_suppression(boxes: List[List[float]], iou_threshold: float) -> List[List[float]]:
    """非极大值抑制"""
    if len(boxes) == 0:
        return []
        
    boxes = sorted(boxes, key=lambda x: x[4], reverse=True)
    keep = []
    
    while boxes:
        current = boxes.pop(0)
        keep.append(current)
        boxes = [box for box in boxes
                 if box[5] != current[5] or iou(current[:4], box[:4]) < iou_threshold]
                
    return keep

def iou(box1: List[float], box2: List[float]) -> float:
    """计算交并比"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    return inter_area / (box1_area + box2_area - inter_area + 1e-6)

def draw_detections(image: np.ndarray, detections: List[List[float]], 
                   inference_fps: float = 0.0, total_fps: float = 0.0,
                   class_names: List[str] = COCO_CLASSES) -> np.ndarray:
    """绘制检测结果和帧率信息"""
    # 绘制帧率信息
    fps_text = f"FPS: {inference_fps:.1f} ({total_fps:.1f} avg)"
    cv2.putText(image, fps_text, (20, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    for box in detections:
        try:
            x1, y1, x2, y2, conf, cls_id = box
            cls_id = int(cls_id)
            
            # 验证参数
            if (cls_id < 0 or cls_id >= len(class_names) or 
                x1 >= x2 or y1 >= y2 or
                conf < 0 or conf > 1):
                continue
            
            # 转换为整数坐标
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            
            # 生成颜色
            color = (0, (cls_id * 50) % 256, (cls_id * 100) % 256)
            
            # 绘制边界框
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签背景
            label = f"{class_names[cls_id]}: {conf:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(image, (x1, y1 - 20), (x1 + w, y1), color, -1)
            
            # 绘制标签文本
            cv2.putText(image, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        except Exception as e:
            print(f"Error drawing box: {e}")
            continue
            
    return image

def process_video(engine_path: str, video_path: str, conf_threshold: float = 0.5, 
                  iou_threshold: float = 0.4, show_display: bool = True, 
                  save_output: bool = False, output_path: str = None):
    """处理视频文件并进行目标检测"""
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频文件: {video_path}")
        return
    
    # 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 创建视频写入器（如果需要保存）
    if save_output:
        if output_path is None:
            output_path = os.path.splitext(video_path)[0] + "_output.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        print(f"视频将保存到: {output_path}")
    
    # 初始化引擎
    with TRTEngine(engine_path) as engine:
        # 帧率统计变量
        frame_count = 0
        total_time = 0
        inference_times = deque(maxlen=30)  # 保存最近30帧的推理时间
        total_times = deque(maxlen=30)      # 保存最近30帧的总处理时间
        
        print(f"开始处理视频，总帧数: {total_frames}")
        
        # 处理视频帧
        while True:
            start_time = time.time()
            
            # 读取帧
            ret, frame = cap.read()
            if not ret:
                break
            
            # 预处理
            preprocess_start = time.time()
            input_image, ratio, pad, orig_size = preprocess_image(frame)
            input_data = np.expand_dims(input_image, axis=0)
            preprocess_time = (time.time() - preprocess_start) * 1000  # 毫秒
            
            # 推理
            inference_start = time.time()
            outputs = engine.infer(input_data)
            inference_time = (time.time() - inference_start) * 1000  # 毫秒
            
            # 后处理
            postprocess_start = time.time()
            detections = postprocess_detections(
                outputs[0][0], ratio, pad, orig_size, conf_threshold, iou_threshold
            )
            postprocess_time = (time.time() - postprocess_start) * 1000  # 毫秒
            
            # 计算总处理时间
            total_process_time = (time.time() - start_time) * 1000  # 毫秒
            
            # 计算帧率
            inference_fps = 1000.0 / (inference_time + 1e-6)
            total_fps = 1000.0 / (total_process_time + 1e-6)
            
            # 更新统计数据
            inference_times.append(inference_time)
            total_times.append(total_process_time)
            
            # 计算平均帧率（最近30帧）
            avg_inference_time = sum(inference_times) / len(inference_times) if inference_times else 0
            avg_total_time = sum(total_times) / len(total_times) if total_times else 0
            
            avg_inference_fps = 1000.0 / (avg_inference_time + 1e-6) if avg_inference_time > 0 else 0
            avg_total_fps = 1000.0 / (avg_total_time + 1e-6) if avg_total_time > 0 else 0
            
            # 绘制检测结果和帧率信息
            result_frame = draw_detections(
                frame.copy(), detections, inference_fps, avg_total_fps
            )
            
            # 保存结果（如果需要）
            if save_output:
                out.write(result_frame)
            
            # 显示结果（如果需要）
            if show_display:
                cv2.imshow("YOLOv13 Detection", result_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # 更新计数器
            frame_count += 1
            total_time += total_process_time
            
            # 显示进度
            if frame_count % 10 == 0:
                print(f"\r处理进度: {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%)", end="")
    
    # 清理资源
    cap.release()
    if save_output:
        out.release()
    if show_display:
        cv2.destroyAllWindows()
    
    print(f"\n视频处理完成，平均FPS: {avg_total_fps:.1f}")

def process_camera(engine_path: str, camera_id: int = 0, conf_threshold: float = 0.5, 
                   iou_threshold: float = 0.4, show_display: bool = True, 
                   save_output: bool = False, output_path: str = None):
    """处理摄像头实时流并进行目标检测"""
    # 打开摄像头
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头: {camera_id}")
        return
    
    # 设置摄像头参数
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # 获取摄像头属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # 创建视频写入器（如果需要保存）
    if save_output:
        if output_path is None:
            output_path = f"camera_{camera_id}_output.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        print(f"视频将保存到: {output_path}")
    
    # 初始化引擎
    with TRTEngine(engine_path) as engine:
        # 帧率统计变量
        frame_count = 0
        start_time = time.time()
        inference_times = deque(maxlen=30)  # 保存最近30帧的推理时间
        total_times = deque(maxlen=30)      # 保存最近30帧的总处理时间
        
        print("开始处理摄像头流，按 'q' 键退出")
        
        # 处理视频帧
        while True:
            frame_start = time.time()
            
            # 读取帧
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取帧")
                break
            
            # 预处理
            preprocess_start = time.time()
            input_image, ratio, pad, orig_size = preprocess_image(frame)
            input_data = np.expand_dims(input_image, axis=0)
            preprocess_time = (time.time() - preprocess_start) * 1000  # 毫秒
            
            # 推理
            inference_start = time.time()
            outputs = engine.infer(input_data)
            inference_time = (time.time() - inference_start) * 1000  # 毫秒
            
            # 后处理
            postprocess_start = time.time()
            detections = postprocess_detections(
                outputs[0][0], ratio, pad, orig_size, conf_threshold, iou_threshold
            )
            postprocess_time = (time.time() - postprocess_start) * 1000  # 毫秒
            
            # 计算总处理时间
            total_process_time = (time.time() - frame_start) * 1000  # 毫秒
            
            # 计算帧率
            inference_fps = 1000.0 / (inference_time + 1e-6)
            total_fps = 1000.0 / (total_process_time + 1e-6)
            
            # 更新统计数据
            inference_times.append(inference_time)
            total_times.append(total_process_time)
            
            # 计算平均帧率（最近30帧）
            avg_inference_time = sum(inference_times) / len(inference_times) if inference_times else 0
            avg_total_time = sum(total_times) / len(total_times) if total_times else 0
            
            avg_inference_fps = 1000.0 / (avg_inference_time + 1e-6) if avg_inference_time > 0 else 0
            avg_total_fps = 1000.0 / (avg_total_time + 1e-6) if avg_total_time > 0 else 0
            
            # 绘制检测结果和帧率信息
            result_frame = draw_detections(
                frame.copy(), detections, inference_fps, avg_total_fps
            )
            
            # 保存结果（如果需要）
            if save_output:
                out.write(result_frame)
            
            # 显示结果
            if show_display:
                cv2.imshow("YOLOv13 Detection", result_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # 更新计数器
            frame_count += 1
            
            # 每30帧显示一次统计信息
            if frame_count % 30 == 0:
                elapsed_time = time.time() - start_time
                current_fps = frame_count / elapsed_time
                print(f"已处理 {frame_count} 帧, 当前FPS: {current_fps:.1f}, 推理FPS: {avg_inference_fps:.1f}")
    
    # 清理资源
    cap.release()
    if save_output:
        out.release()
    cv2.destroyAllWindows()

def visualize_detections(engine_path: str, image_path: str, conf_threshold: float = 0.5, 
                         iou_threshold: float = 0.4, save_result: bool = True) -> Optional[np.ndarray]:
    """可视化 TensorRT 引擎的检测结果"""
    # 加载图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ 无法加载图像: {image_path}")
        return None
    
    orig_image = image.copy()
    
    try:
        # 使用上下文管理器确保资源清理
        with TRTEngine(engine_path) as engine:
            # 预处理图像
            input_image, ratio, pad, orig_size = preprocess_image(image)
            input_data = np.expand_dims(input_image, axis=0)
            
            # 执行推理
            outputs = engine.infer(input_data)
            
            # 后处理
            detections = postprocess_detections(
                outputs[0][0], ratio, pad, orig_size, conf_threshold, iou_threshold
            )
            
            print(f"检测到 {len(detections)} 个对象")
            
            # 绘制检测结果
            result_image = draw_detections(orig_image, detections)
            
            # 显示结果
            cv2.imshow("检测结果", result_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            # 保存结果
            if save_result:
                output_path = "../outs/detection_result.jpg"
                cv2.imwrite(output_path, result_image)
                print(f"✅ 检测结果已保存到: {output_path}")
                
            return result_image
            
    except Exception as e:
        print(f"❌ 检测错误: {e}")
        import traceback
        traceback.print_exc()
        return None

def benchmark_inference(engine_path: str, input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640), 
                       num_iterations: int = 100, warmup_iterations: int = 10) -> Optional[Dict[str, Any]]:
    """基准测试 TensorRT 引擎的推理性能"""
    try:
        # 使用上下文管理器确保资源清理
        with TRTEngine(engine_path) as engine:
            # 准备输入数据
            input_data = np.random.random(input_shape).astype(np.float32)
            
            # 预热运行
            for _ in range(warmup_iterations):
                engine.infer(input_data)
            
            # 测量性能
            times = []
            for _ in range(num_iterations):
                start_time = time.time()
                engine.infer(input_data)
                end_time = time.time()
                times.append((end_time - start_time) * 1000)  # 转换为毫秒
            
            # 计算统计数据
            avg_time = np.mean(times)
            min_time = np.min(times)
            max_time = np.max(times)
            std_time = np.std(times)
            fps = 1000 / avg_time
            
            print("📊 性能基准测试结果:")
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
            
    except Exception as e:
        print(f"❌ 基准测试错误: {e}")
        return None

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv13 TensorRT 检测")
    parser.add_argument("-m", "--mode", type=str, default="image", 
                        choices=["image", "video", "camera", "benchmark"],
                        help="运行模式: image, video, camera, benchmark")
    parser.add_argument("-i", "--input", type=str, default="../datas/run.jpg",
                        help="输入文件路径 (图片或视频)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="输出文件路径")
    parser.add_argument("-c", "--camera", type=int, default=0,
                        help="摄像头设备ID")
    parser.add_argument("-e", "--engine", type=str, default="../cfg/yolov13x_half.engine",
                        help="TensorRT 引擎文件路径")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="置信度阈值")
    parser.add_argument("--nms", type=float, default=0.4,
                        help="NMS 阈值")
    parser.add_argument("--no-display", action="store_true",
                        help="不显示检测结果")
    parser.add_argument("--save", action="store_true",
                        help="保存检测结果")
    parser.add_argument("-b", "--benchmark", type=int, default=100,
                        help="基准测试迭代次数")
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_arguments()
    
    # 根据模式执行不同的处理
    if args.mode == "image":
        visualize_detections(
            args.engine, args.input, args.conf, args.nms, args.save
        )
    elif args.mode == "video":
        process_video(
            args.engine, args.input, args.conf, args.nms, 
            not args.no_display, args.save, args.output
        )
    elif args.mode == "camera":
        process_camera(
            args.engine, args.camera, args.conf, args.nms, 
            not args.no_display, args.save, args.output
        )
    elif args.mode == "benchmark":
        benchmark_inference(args.engine, num_iterations=args.benchmark)