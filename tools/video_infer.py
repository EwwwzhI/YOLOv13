import cv2
from ultralytics import YOLO
import time
from collections import deque

def run_video_detection(model_path, source_video_path, output_video_path=None, conf_threshold=0.5, show=True):
    """
    运行视频目标检测函数

    Args:
        model_path (str): YOLO 模型文件的路径（如：'yolov8n.pt'）
        source_video_path (str): 输入视频路径（0 表示摄像头）
        output_video_path (str, optional): 输出视频路径. Defaults to None.
        conf_threshold (float, optional): 置信度阈值. Defaults to 0.5.
        show (bool, optional): 是否实时显示检测结果. Defaults to True.
    """

    # 加载预训练的模型
    model = YOLO(model_path)

    # 打开视频源
    cap = cv2.VideoCapture(source_video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频源 {source_video_path}")
        return

    # 获取视频的基本属性（宽度、高度、帧率）
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 初始化视频写入器（如果指定了输出路径）
    if output_video_path is not None:
        # 定义编码器并创建 VideoWriter 对象
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 或者使用 'XVID'
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    else:
        out = None

    # 帧率统计变量
    frame_count = 0
    start_time = time.time()
    inference_times = deque(maxlen=30)  # 保存最近30帧的推理时间
    total_times = deque(maxlen=30)      # 保存最近30帧的总处理时间

    print(f"开始处理视频，总帧数: {total_frames}")

    # 逐帧循环处理视频
    while True:
        # 记录帧开始时间
        frame_start = time.time()
        
        # 读取一帧
        success, frame = cap.read()

        if not success:
            print("视频读取完毕或发生错误。")
            break

        # 记录推理开始时间
        inference_start = time.time()
        
        # stream=True 更高效地处理视频流
        results = model(frame, stream=True, conf=conf_threshold, verbose=False) # verbose=False 关闭控制台日志

        # 计算推理时间
        inference_time = time.time() - inference_start
        inference_times.append(inference_time)
        
        # 遍历本帧的所有检测结果（通常只有一帧，所以循环一次）
        for result in results:
            # 绘制检测结果（边界框、标签、置信度）到当前帧上
            annotated_frame = result.plot()  # Ultralytics 提供的便捷绘图函数

        # 计算总处理时间
        total_process_time = time.time() - frame_start
        total_times.append(total_process_time)
        
        # 计算帧率
        inference_fps = 1.0 / (inference_time + 1e-6)
        total_fps = 1.0 / (total_process_time + 1e-6)
        
        # 计算平均帧率（最近30帧）
        avg_inference_time = sum(inference_times) / len(inference_times) if inference_times else 0
        avg_total_time = sum(total_times) / len(total_times) if total_times else 0
        
        avg_inference_fps = 1.0 / (avg_inference_time + 1e-6) if avg_inference_time > 0 else 0
        avg_total_fps = 1.0 / (avg_total_time + 1e-6) if avg_total_time > 0 else 0
        
        # 在图像上绘制帧率信息
        fps_text = f"FPS: {total_fps:.1f} ({avg_total_fps:.1f} avg)"
        cv2.putText(annotated_frame, fps_text, (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 绘制推理时间信息
        inference_text = f"Inference: {inference_time*1000:.1f}ms"
        cv2.putText(annotated_frame, inference_text, (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 如果设置了显示，则显示带标注的帧
        if show:
            cv2.imshow('YOLO Video Detection', annotated_frame)
            
            # 按下 'q' 键退出循环
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # 如果设置了输出，则将带标注的帧写入输出视频文件
        if out is not None:
            out.write(annotated_frame)
            
        # 更新计数器
        frame_count += 1
        
        # 显示进度
        if frame_count % 10 == 0:
            print(f"\r处理进度: {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%)", end="")

    # 计算总处理时间
    total_elapsed_time = time.time() - start_time
    avg_fps = frame_count / total_elapsed_time
    
    print(f"\n处理完成，总耗时: {total_elapsed_time:.2f}秒，平均FPS: {avg_fps:.2f}")

    # 释放资源并关闭窗口
    cap.release()
    if out is not None:
        out.release()
        print(f"输出视频已保存至：{output_video_path}")
    cv2.destroyAllWindows()

if __name__ == "__main__":

    # 1. 使用摄像头实时检测（源路径设为 0）
    # run_video_detection(model_path='yolov8n.pt', source_video_path=0, output_video_path=None, show=True)

    # 2. 处理视频文件并保存结果
    run_video_detection(
        model_path='../cfg/yolov13x.pt',       # 模型路径
        source_video_path='../datas/basketball.mp4', # 输入视频路径
        output_video_path='../outs/out.mp4',             # 输出视频路径，设为 None 则不保存
        conf_threshold=0.7,                 # 只显示置信度大于 0.5 的检测结果
        show=False                           # 实时显示检测窗口
    )