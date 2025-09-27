from ultralytics import YOLO
 
model = YOLO('../cfg/yolov13.pt')   # 加载YOLOv13-N模型权重文件
model.export(format="onnx", half=True)  # 导出onnx格式

