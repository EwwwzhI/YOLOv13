from ultralytics import YOLO

model = YOLO('../cfg/yolov13x.pt')  # 加载YOLOv13-N模型权重文件
source = '../datas/cat.jpg'         # 更改为自己的图片名称和路径
model.predict(source, save=True)    # 运行推理，并附加参数