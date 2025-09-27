# YOLOv13边缘端Jetson AGX Orin 部署

> **wheel文件下载地址：
> pytorch：[https://download.pytorch.org/whl/torch_stable.html](https://download.pytorch.org/whl/torch_stable.html)
> torchvision：[https://download.pytorch.org/whl/torchvision/](https://download.pytorch.org/whl/torchvision/)
> onnxruntime-gpu：**[Jetson Zoo - eLinux.org](https://elinux.org/Jetson_Zoo#ONNX_Runtime)

![Jetson AGX Orin 配置信息](image.png)

Jetson AGX Orin 配置信息

1. 创建虚拟环境yolov13并激活环境

   ```bash
   conda create -n yolov13 python=3.8
   conda activate yolov13
   ```
2. 更新系统包

   ```bash
   sudo apt update
   sudo apt upgrade -y
   ```
3. 安装必要依赖（编译PyTorch）

   ```bash
   sudo apt install -y python3-pip libopenmpi-dev libopenblas-base libomp-dev
   ```
4. 安装 `torch`、`torchvision`、`onnxruntime-gpu`

   - 下载对应版本预编译的 **PyTorch** wheel 文件到本地（torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl），然后到对应目录下pip install

     ```bash
      pip install torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
     ```

   ![image.png](image%201.png)

   <aside>
    💡

   遇到图片问题不用担心，实际上torch已经安装好了，只是有一些相关依赖包（numpy、pillow）缺失，后续都会安装上的。

   </aside>

   - 可以通过以下代码验证torch安装情况

     ```python
     python
     import torch
     print(torch.__version__) # 查看torch版本
     print(torch.cuda.is_available())  # 应该返回True
     print(torch.backends.cudnn.version())  # 查看cuDNN版本

     ```

   ![image.png](1b8cea62-49d4-4b79-ada1-d936ff53c765.png)

   - 下载对应版本预编译的 **torchvision** wheel 文件到本地（torchvision-0.16.0-cp38-cp38-linux_aarch64.whl）网上的教程基本上还是从源码编译，但现在已推出aarch64的预编译包

     ```bash
     pip install torchvision-0.16.0-cp38-cp38-linux_aarch64.whl
     ```

     <aside>
       💡

     在安装完成 torchvision 后，会安装好适合版本的numpy、pillow依赖包，同时发现默认将原来安装好的 torch 2.1.0a0+41361538.nv23.6 卸载了，并安装对应的 torch 2.1.0 ，这时再通过测试发现print(torch.cuda.is_available()) 返回 false ,不用担心，按照上面的操作重新装一遍torch就行了

     </aside>

     ![image.png](image%202.png)
   - 可以通过以下代码验证torchvision安装情况

     ```python
     python
     import torchvision
     print(torchvision.__version__) # 查看torchvision版本
     ```

     ![image.png](image%203.png)
   - 下载对应版本预编译的 **onnxruntime-gpu** wheel 文件到本地（onnxruntime_gpu-1.17.0-cp38-cp38-linux_aarch64.whl），然后到对应目录下pip install

     ```bash
     pip install onnxruntime_gpu-1.17.0-cp38-cp38-linux_aarch64.whl
     ```
   - 可以通过以下代码验证 onnxruntime-gpu ****安装情况

     ```python
     python
     import onnxruntime-gpu
     ```

     ![image.png](image%204.png)

     - 如果出现上图的问题表明您的系统缺少 ONNX Runtime 所需的特定版本的 GLIBCXX 库（GLIBCXX_3.4.29），通常是因为系统自带的 C++ 标准库版本过旧，与预编译的 ONNX Runtime 包不兼容，可以尝试让 Conda 环境使用自带的 libstdc++即可：

       ```bash
       # 在 Conda 环境中安装 libstdcxx-ng
       conda install -c conda-forge libstdcxx-ng
       # 设置环境变量优先使用 Conda 的库
       export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
       ```
5. 安装其他依赖库（yolo目录下），推荐适当调节依赖库版本

   ```bash
   pip install -r requirements.txt
   ```

   <aside>
    💡

   其实到这一步已经可以用在jetson上面运行yolov13模型了（ONNX Runtime 相关的安装其实也只是为了后面的推理引擎部署准备），但是由于缺少 `Flash Attention2`依赖库（针对Transformer的加速库），使得推理速度降低一些些。

   </aside>
6. 安装 `Flash Attention2`，选择从源码编译的方式

   - 从官网上根据CUDA和pytorch下载版本对应的源码文件（v2.1.0）

     ```bash
     git clone -b v2.1.0 https://github.com/Dao-AILab/flash-attention.git
     ```
   - 修改 setup.py 源码，因为Jetson AGX Orin的计算架构是sm87，添加对应编译架构代码

     ![image.png](image%205.png)
   - 自动添加对应CUTLASS 库

     ```bash
     git submodule update --init --recursive
     ```
   - 通过Ninja编译代码，生成对应依赖库

     ```bash
     python setup.py install
     ```
7. pytorch框架下的基准测试：

   ```bash
   python meature.py
   ```

   ![image.png](image%206.png)
8. yolov13模型pytorch框架转换为onnx格式

   ```python
   from ultralytics import YOLO

   model = YOLO('../cfg/yolov13x.pt')   # 加载YOLOv13-X模型权重文件
   model.export(format="onnx", half=False)  # 导出onnx格式，使用全精度
   ```

   ![image.png](image%207.png)
9. 链接TensorRT加速引擎

   > 由于TensorRT是作为系统级包由JetPack SDK安装的，而不是一个普通的PyPI Python包，所以直接在虚拟环境中 `pip install tensorrt`是行不通的，需要在虚拟环境中创建符号链接！！！
   >

   - **确保已激活虚拟环境**（yolov13）：

     ```bash
     conda activate yolov13
     ```
   - 找到系统Python中的TensorRT安装路径：JetPack将TensorRT的Python包安装在系统Python的 `dist-packages`目录下。

     ```bash
     # 查找 tensorrt 相关的目录
     find /usr/lib -name "*tensorrt*" -type d
     ```

     ![image.png](image%208.png)
   - **找到虚拟环境的site-packages目录：**

     ```bash
     python -c "import site; print(site.getsitepackages())"
     ```

     ![image.png](image%209.png)
   - **进入虚拟环境的 site-packages 目录**：

     ```bash
     cd /home/jetsonagx64/anaconda3/envs/yolov13/lib/python3.8/site-packages
     ```
   - **创建指向系统 TensorRT 包的符号链接**：需要链接两个目录：`tensorrt` 和 `tensorrt-8.5.2.2.dist-info`。

     ```bash
     ln -s /usr/lib/python3.8/dist-packages/tensorrt .
     ln -s /usr/lib/python3.8/dist-packages/tensorrt-8.5.2.2.dist-info .
     ```
   - **验证安装**：在虚拟环境中运行 Python 并导入 TensorRT 来验证：

     ```bash
     (yolov13) python -c "import tensorrt; print(tensorrt.__version__)"
     ```

     ![image.png](image%2010.png)
   - 将TensorRT的目录添加到系统的 `PATH` 环境变量

     ```bash
     echo 'export PATH=/path/to/tensorrt/bin:$PATH' >> ~/.bashrc
     source ~/.bashrc
     ```
10. 通过 `trtexec` 工具将ONNX格式转换为Engine格式（大致需要30分钟）

    ```bash
    trtexec --onnx=yolov13x.onnx --saveEngine=yolov13x.engine
    ```

    ![image.png](image%2011.png)
11. 测试TensorRT-python引擎：yolov13_trt_py.py

    - 可能出现依赖库pycuda缺失：

      ![image.png](image%2012.png)
    - 安装对应pycuda依赖库：

      ```bash
      pip install pycuda
      ```
    - 基准测试：（性能没有明显提升！！！）

      ```bash
      python yolov13_trt_py.py -m benchmark --no-display -b 100
      ```

      ![image.png](image%2013.png)
12. 查看cmake版本

    ```bash
    cmake --version
    ```

    - 如果没有输出说明cmake没有安装，通过下面的方式安装：

      ```bash
      # 更新包列表
      sudo apt update

      # 安装 CMake
      sudo apt install cmake
      ```

      ![image.png](image%2014.png)
13. 编译TensorRT C++版本

    1. 修改tensorrt目录下的CMakeLists.txt文件

       ![image.png](image%2015.png)
    2. 修改tensorrt目录下的yolov13_trt.cpp

       ![image.png](image%2016.png)
    3. cmake编译：（**出现问题多借助AI工具！！！**）

       ```bash
       mkdir build
       cd build
       cmake ..
       make
       ```
14. 测试TensorRT C++引擎

    ```bash
    ./yolov13 -m benchmark -b 500 
    ```

    ![image.png](image%2017.png)

# **使用 NVIDIA Nsight Systems 进行 TensorRT 性能分析**
