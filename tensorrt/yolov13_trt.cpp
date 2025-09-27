#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#else
#error "No filesystem support"
#endif

#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>
#include "cuda_utils.h"
#include "logging.h"
#include "model.h"
#include "postprocess.h"
#include "preprocess.h"
#include "utils.h"
#include <chrono>
#include "config.h"
// #include <filesystem>
#include <getopt.h>
#include <NvInferRuntime.h>
#include <NvInferRuntimeCommon.h>

Logger gLogger;
using namespace nvinfer1;

// ============== 用户自定义配置 ==============
const std::vector<std::string> kClassNames = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
};

const int kDefaultCameraIndex = 0;    // 默认摄像头设备号
const int kBoxThickness = 2;           // 检测框线条粗细

// ============== 运行模式枚举 ==============
enum RunMode {
    MODE_CAMERA,        // 摄像头实时检测
    MODE_IMAGE,         // 单张图片检测
    MODE_VIDEO,         // 视频文件检测
    MODE_BENCHMARK      // 基准测试模式
};

// ============== 全局配置变量 ==============
RunMode g_run_mode = MODE_CAMERA;
int g_camera_index = kDefaultCameraIndex;
std::string g_input_path = "";
std::string g_output_path = "";
bool g_show_display = false;
int g_benchmark_iterations = 100;

// ============== 函数声明 ==============
void deserialize_engine(const std::string& engine_name, IRuntime** runtime, 
                       ICudaEngine** engine, IExecutionContext** context);
void prepare_buffers(ICudaEngine* engine, float** input_buffer_device, 
                    float** output_buffer_device, float** output_buffer_host,
                    int& output_size);
void infer_only(IExecutionContext& context, cudaStream_t& stream, void** buffers, 
               float* output_data, int output_size, double& inference_time_ms);
std::vector<Detection> correct_postprocess(float* output, int img_width, int img_height, 
                                          float scale, int pad_w, int pad_h, int num_boxes);
void draw_detections(cv::Mat& img, const std::vector<Detection>& detections, double inference_fps, double total_fps);
cv::Mat preprocess_img(cv::Mat& img, int input_w, int input_h, float& scale, int& pad_w, int& pad_h);
std::vector<Detection> nms_cpu(std::vector<Detection>& detections, float iou_threshold);
void print_usage(const char* program_name);
bool parse_arguments(int argc, char** argv);
void benchmark_mode(IExecutionContext& context, cudaStream_t& stream, void** buffers,
                   float* output_buffer_host, int output_size, int num_boxes);
void process_image_mode(const std::string& image_path, IExecutionContext& context, 
                       cudaStream_t& stream, void** buffers, float* output_buffer_host, 
                       int output_size, int num_boxes);
void process_video_mode(const std::string& video_path, IExecutionContext& context,
                       cudaStream_t& stream, void** buffers, float* output_buffer_host,
                       int output_size, int num_boxes);
void process_camera_mode(int camera_index, IExecutionContext& context,
                        cudaStream_t& stream, void** buffers, float* output_buffer_host,
                        int output_size, int num_boxes);

// ============== 多线程相关结构 (仅摄像头模式使用) ==============
struct FrameData {
    cv::Mat frame;
    cv::Mat preprocessed;
    float scale;
    int pad_w;
    int pad_h;
    std::chrono::time_point<std::chrono::steady_clock> capture_time;
};

std::queue<FrameData> frame_queue;
std::mutex queue_mutex;
std::condition_variable queue_cv;
std::atomic<bool> stop_processing(false);
const int kQueueSize = 4; // 双缓冲队列大小

// ============== 主函数 ==============
int main(int argc, char** argv) {
    // 解析命令行参数
    if (!parse_arguments(argc, argv)) {
        return 1;
    }

    // 打印配置信息
    std::cout << "========== 配置信息 ==========" << std::endl;
    std::cout << "TensorRT 版本: 10.13.0.35" << std::endl;
    
    switch (g_run_mode) {
        case MODE_CAMERA:
            std::cout << "运行模式: 摄像头实时检测" << std::endl;
            std::cout << "摄像头编号: " << g_camera_index << std::endl;
            break;
        case MODE_IMAGE:
            std::cout << "运行模式: 图片检测" << std::endl;
            std::cout << "输入图片: " << g_input_path << std::endl;
            std::cout << "输出路径: " << (g_output_path.empty() ? "不保存" : g_output_path) << std::endl;
            break;
        case MODE_VIDEO:
            std::cout << "运行模式: 视频检测" << std::endl;
            std::cout << "输入视频: " << g_input_path << std::endl;
            std::cout << "输出路径: " << (g_output_path.empty() ? "不保存" : g_output_path) << std::endl;
            break;
        case MODE_BENCHMARK:
            std::cout << "运行模式: 基准测试" << std::endl;
            std::cout << "迭代次数: " << g_benchmark_iterations << std::endl;
            break;
    }
    
    std::cout << "检测框线条粗细: " << kBoxThickness << std::endl;
    std::cout << "检测类别 (" << kClassNames.size() << "个):" << std::endl;
    for (size_t i = 0; i < kClassNames.size(); ++i) {
        std::cout << "  " << i << ": " << kClassNames[i] << std::endl;
    }
    std::cout << "=============================" << std::endl;

    // 初始化CUDA
    cudaSetDevice(kGpuId);
    
    // 加载TensorRT引擎
    std::string engine_name = "/home/wangzh/Model/yolov13/cfg/yolov13x.engine";
    IRuntime* runtime = nullptr;
    ICudaEngine* engine = nullptr;
    IExecutionContext* context = nullptr;
    deserialize_engine(engine_name, &runtime, &engine, &context);

    // 准备缓冲区
    float* input_buffer_device = nullptr;
    float* output_buffer_device = nullptr;
    float* output_buffer_host = nullptr;
    int output_size = 0;
    prepare_buffers(engine, &input_buffer_device, &output_buffer_device, &output_buffer_host, output_size);

    // 动态计算候选框数量
    const int num_classes = kClassNames.size();
    const int elements_per_box = 4 + num_classes;
    
    if (output_size % elements_per_box != 0) {
        std::cerr << "错误: 输出大小(" << output_size << ")不是每个框元素数(" 
                  << elements_per_box << ")的整数倍!" << std::endl;
        return -1;
    }
    
    const int num_boxes = output_size / elements_per_box;
    std::cout << "动态计算候选框数量: " << num_boxes << " (输出大小: " 
              << output_size << ", 每框元素: " << elements_per_box << ")" << std::endl;

    // 创建CUDA流
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cuda_preprocess_init(kInputH * kInputW * 3);

    // 准备缓冲区数组
    void* buffers[2] = {input_buffer_device, output_buffer_device};

    // 根据模式执行不同的处理
    switch (g_run_mode) {
        case MODE_CAMERA:
            process_camera_mode(g_camera_index, *context, stream, buffers, 
                               output_buffer_host, output_size, num_boxes);
            break;
        case MODE_IMAGE:
            process_image_mode(g_input_path, *context, stream, buffers,
                              output_buffer_host, output_size, num_boxes);
            break;
        case MODE_VIDEO:
            process_video_mode(g_input_path, *context, stream, buffers,
                              output_buffer_host, output_size, num_boxes);
            break;
        case MODE_BENCHMARK:
            benchmark_mode(*context, stream, buffers, output_buffer_host, 
                          output_size, num_boxes);
            break;
    }

    // 清理资源
    CUDA_CHECK(cudaFree(input_buffer_device));
    CUDA_CHECK(cudaFree(output_buffer_device));
    delete[] output_buffer_host;
    cuda_preprocess_destroy();
    CUDA_CHECK(cudaStreamDestroy(stream));
    delete context;
    delete engine;
    delete runtime;

    return 0;
}

// ============== 模式处理函数 ==============
void process_camera_mode(int camera_index, IExecutionContext& context,
                        cudaStream_t& stream, void** buffers, float* output_buffer_host,
                        int output_size, int num_boxes) {
    // 初始化摄像头
    cv::VideoCapture cap;
    if(!cap.open(camera_index, cv::CAP_V4L2)) {
        std::cerr << "ERROR: 无法打开摄像头 " << camera_index << std::endl;
        return;
    }

    // 设置摄像头分辨率
    int frame_width = 640;
    int frame_height = 480;
    cap.set(cv::CAP_PROP_FRAME_WIDTH, frame_width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, frame_height);
    cap.set(cv::CAP_PROP_FPS, 60); // 提高摄像头帧率

    // 准备视频写入器（如果需要保存）
    cv::VideoWriter video_writer;
    if (!g_output_path.empty()) {
        int codec = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
        double fps = cap.get(cv::CAP_PROP_FPS);
        if (fps <= 0) fps = 30; // 默认值
        cv::Size frame_size(frame_width, frame_height);
        video_writer.open(g_output_path, codec, fps, frame_size);
        if (!video_writer.isOpened()) {
            std::cerr << "ERROR: 无法创建视频文件 " << g_output_path << std::endl;
        } else {
            std::cout << "视频将保存到: " << g_output_path << std::endl;
        }
    }

    if (g_show_display) {
        cv::namedWindow("YOLOv13 Detection", cv::WINDOW_NORMAL);
    }

    // 帧率统计变量
    double total_time = 0;
    int frame_count = 0;
    double avg_fps = 0;
    double avg_inference_time = 0;

    // 启动预处理线程
    std::thread preprocessing_thread([&]() {
        while (!stop_processing) {
            cv::Mat frame;
            if (!cap.read(frame)) {
                std::cerr << "ERROR: 无法读取帧" << std::endl;
                break;
            }

            auto capture_time = std::chrono::steady_clock::now();
            
            // 预处理 - 使用letterbox保持宽高比
            float scale = 0.0f;
            int pad_w = 0;
            int pad_h = 0;
            cv::Mat preprocessed = preprocess_img(frame, kInputW, kInputH, scale, pad_w, pad_h);
            
            {
                std::unique_lock<std::mutex> lock(queue_mutex);
                queue_cv.wait(lock, []{ return frame_queue.size() < kQueueSize; });
                
                frame_queue.push({frame.clone(), preprocessed.clone(), scale, pad_w, pad_h, capture_time});
            }
            queue_cv.notify_one();
        }
    });

    // 主处理循环
    while (true) {
        FrameData frame_data;
        {
            std::unique_lock<std::mutex> lock(queue_mutex);
            if (queue_cv.wait_for(lock, std::chrono::milliseconds(100), 
                [&]{ return !frame_queue.empty(); })) {
                
                frame_data = frame_queue.front();
                frame_queue.pop();
            } else {
                continue; // 跳过空帧
            }
        }
        queue_cv.notify_one();

        auto total_start = std::chrono::steady_clock::now();
        
        // 将预处理后的图像复制到GPU - 异步执行
        std::vector<cv::Mat> img_batch = {frame_data.preprocessed};
        cuda_batch_preprocess(img_batch, (float*)buffers[0], kInputW, kInputH, stream);

        // 推理
        double inference_time_ms = 0;
        infer_only(context, stream, buffers, output_buffer_host, output_size, inference_time_ms);

        // 后处理 (传递动态计算的num_boxes)
        auto postprocess_start = std::chrono::steady_clock::now();
        std::vector<Detection> detections = correct_postprocess(output_buffer_host, 
                                                              frame_data.frame.cols, 
                                                              frame_data.frame.rows, 
                                                              frame_data.scale, 
                                                              frame_data.pad_w, 
                                                              frame_data.pad_h, 
                                                              num_boxes);
        auto postprocess_end = std::chrono::steady_clock::now();
        double postprocess_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            postprocess_end - postprocess_start).count() / 1000.0;

        // 绘制结果
        auto draw_start = std::chrono::steady_clock::now();
        auto total_end = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            total_end - frame_data.capture_time).count() / 1000.0;
        double total_fps = 1000.0 / (total_ms + 1e-6);
        double inference_fps = 1000.0 / (inference_time_ms + 1e-6);
        
        // 计算平均帧率
        total_time += total_ms;
        avg_inference_time += inference_time_ms;
        frame_count++;
        
        if (frame_count >= 30) {
            avg_fps = 1000.0 / (total_time / frame_count);
            avg_inference_time = avg_inference_time / frame_count;
            frame_count = 0;
            total_time = 0;
            avg_inference_time = 0;
        }
        
        draw_detections(frame_data.frame, detections, inference_fps, avg_fps);
        auto draw_end = std::chrono::steady_clock::now();
        double draw_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            draw_end - draw_start).count() / 1000.0;

        // 保存结果（如果需要）
        if (!g_output_path.empty() && video_writer.isOpened()) {
            video_writer.write(frame_data.frame);
        }

        // 显示（如果需要）
        if (g_show_display) {
            cv::imshow("YOLOv13 Detection", frame_data.frame);
            if (cv::waitKey(1) == 'q') {
                stop_processing = true;
                break;
            }
        }
    }

    // 清理资源
    stop_processing = true;
    preprocessing_thread.join();
    cap.release();
    if (video_writer.isOpened()) {
        video_writer.release();
    }
    if (g_show_display) {
        cv::destroyAllWindows();
    }
}

void process_image_mode(const std::string& image_path, IExecutionContext& context, 
                       cudaStream_t& stream, void** buffers, float* output_buffer_host, 
                       int output_size, int num_boxes) {
    // 读取图像
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "ERROR: 无法读取图像 " << image_path << std::endl;
        return;
    }

    // 预处理
    float scale = 0.0f;
    int pad_w = 0;
    int pad_h = 0;
    cv::Mat preprocessed = preprocess_img(image, kInputW, kInputH, scale, pad_w, pad_h);

    // 将预处理后的图像复制到GPU
    std::vector<cv::Mat> img_batch = {preprocessed};
    cuda_batch_preprocess(img_batch, (float*)buffers[0], kInputW, kInputH, stream);

    // 推理
    double inference_time_ms = 0;
    infer_only(context, stream, buffers, output_buffer_host, output_size, inference_time_ms);

    // 后处理
    std::vector<Detection> detections = correct_postprocess(output_buffer_host, 
                                                          image.cols, 
                                                          image.rows, 
                                                          scale, 
                                                          pad_w, 
                                                          pad_h, 
                                                          num_boxes);

    // 绘制结果
    double inference_fps = 1000.0 / (inference_time_ms + 1e-6);
    draw_detections(image, detections, inference_fps, inference_fps);

    // 保存或显示结果
    if (!g_output_path.empty()) {
        cv::imwrite(g_output_path, image);
        std::cout << "结果已保存到: " << g_output_path << std::endl;
    }

    if (g_show_display) {
        cv::namedWindow("YOLOv13 Detection", cv::WINDOW_NORMAL);
        cv::imshow("YOLOv13 Detection", image);
        cv::waitKey(0);
        cv::destroyAllWindows();
    }
}

void process_video_mode(const std::string& video_path, IExecutionContext& context,
                       cudaStream_t& stream, void** buffers, float* output_buffer_host,
                       int output_size, int num_boxes) {
    // 打开视频文件
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "ERROR: 无法打开视频文件 " << video_path << std::endl;
        return;
    }

    // 获取视频属性
    int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

    // 准备视频写入器（如果需要保存）
    cv::VideoWriter video_writer;
    if (!g_output_path.empty()) {
        int codec = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
        cv::Size frame_size(frame_width, frame_height);
        video_writer.open(g_output_path, codec, fps, frame_size);
        if (!video_writer.isOpened()) {
            std::cerr << "ERROR: 无法创建视频文件 " << g_output_path << std::endl;
        } else {
            std::cout << "视频将保存到: " << g_output_path << std::endl;
        }
    }

    if (g_show_display) {
        cv::namedWindow("YOLOv13 Detection", cv::WINDOW_NORMAL);
    }

    std::cout << "开始处理视频，总帧数: " << total_frames << std::endl;

    // 处理视频帧
    int frame_count = 0;
    double total_time = 0;
    double avg_fps = 0;

    while (true) {
        cv::Mat frame;
        if (!cap.read(frame)) {
            break; // 视频结束
        }

        auto start_time = std::chrono::steady_clock::now();

        // 预处理
        float scale = 0.0f;
        int pad_w = 0;
        int pad_h = 0;
        cv::Mat preprocessed = preprocess_img(frame, kInputW, kInputH, scale, pad_w, pad_h);

        // 将预处理后的图像复制到GPU
        std::vector<cv::Mat> img_batch = {preprocessed};
        cuda_batch_preprocess(img_batch, (float*)buffers[0], kInputW, kInputH, stream);

        // 推理
        double inference_time_ms = 0;
        infer_only(context, stream, buffers, output_buffer_host, output_size, inference_time_ms);

        // 后处理
        std::vector<Detection> detections = correct_postprocess(output_buffer_host, 
                                                              frame.cols, 
                                                              frame.rows, 
                                                              scale, 
                                                              pad_w, 
                                                              pad_h, 
                                                              num_boxes);

        // 绘制结果
        double inference_fps = 1000.0 / (inference_time_ms + 1e-6);
        auto end_time = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            end_time - start_time).count() / 1000.0;
        double total_fps = 1000.0 / (total_ms + 1e-6);
        
        total_time += total_ms;
        frame_count++;
        if (frame_count >= 30) {
            avg_fps = 1000.0 / (total_time / frame_count);
            frame_count = 0;
            total_time = 0;
        }
        
        draw_detections(frame, detections, inference_fps, avg_fps);

        // 保存结果（如果需要）
        if (!g_output_path.empty() && video_writer.isOpened()) {
            video_writer.write(frame);
        }

        // 显示进度
        int current_frame = static_cast<int>(cap.get(cv::CAP_PROP_POS_FRAMES));
        std::cout << "\r处理进度: " << current_frame << "/" << total_frames 
                  << " (" << (current_frame * 100 / total_frames) << "%)" << std::flush;

        // 显示（如果需要）
        if (g_show_display) {
            cv::imshow("YOLOv13 Detection", frame);
            if (cv::waitKey(1) == 'q') {
                break;
            }
        }
    }

    std::cout << std::endl << "视频处理完成" << std::endl;

    // 清理资源
    cap.release();
    if (video_writer.isOpened()) {
        video_writer.release();
    }
    if (g_show_display) {
        cv::destroyAllWindows();
    }
}

void benchmark_mode(IExecutionContext& context, cudaStream_t& stream, void** buffers,
                   float* output_buffer_host, int output_size, int num_boxes) {
    std::cout << "开始基准测试，迭代次数: " << g_benchmark_iterations << std::endl;
    
    // 创建随机测试图像
    cv::Mat test_image = cv::Mat::zeros(480, 640, CV_8UC3);
    cv::randu(test_image, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
    
    // 预处理
    float scale = 0.0f;
    int pad_w = 0;
    int pad_h = 0;
    cv::Mat preprocessed = preprocess_img(test_image, kInputW, kInputH, scale, pad_w, pad_h);
    
    // 将预处理后的图像复制到GPU
    std::vector<cv::Mat> img_batch = {preprocessed};
    cuda_batch_preprocess(img_batch, (float*)buffers[0], kInputW, kInputH, stream);
    
    // 预热运行
    std::cout << "预热运行..." << std::endl;
    for (int i = 0; i < 10; i++) {
        double inference_time_ms = 0;
        infer_only(context, stream, buffers, output_buffer_host, output_size, inference_time_ms);
    }
    
    // 基准测试
    std::cout << "开始基准测试..." << std::endl;
    std::vector<double> inference_times;
    inference_times.reserve(g_benchmark_iterations);
    
    for (int i = 0; i < g_benchmark_iterations; i++) {
        double inference_time_ms = 0;
        infer_only(context, stream, buffers, output_buffer_host, output_size, inference_time_ms);
        inference_times.push_back(inference_time_ms);
        
        if ((i + 1) % 10 == 0) {
            std::cout << "\r已完成: " << (i + 1) << "/" << g_benchmark_iterations << std::flush;
        }
    }
    std::cout << std::endl;
    
    // 计算统计数据
    double total_time = 0;
    double min_time = std::numeric_limits<double>::max();
    double max_time = 0;
    
    for (double time : inference_times) {
        total_time += time;
        if (time < min_time) min_time = time;
        if (time > max_time) max_time = time;
    }
    
    double avg_time = total_time / g_benchmark_iterations;
    double avg_fps = 1000.0 / avg_time;
    
    // 计算标准差
    double variance = 0;
    for (double time : inference_times) {
        variance += (time - avg_time) * (time - avg_time);
    }
    variance /= g_benchmark_iterations;
    double std_dev = std::sqrt(variance);
    
    // 输出结果
    std::cout << "========== 基准测试结果 ==========" << std::endl;
    std::cout << "迭代次数: " << g_benchmark_iterations << std::endl;
    std::cout << "平均推理时间: " << avg_time << " ms" << std::endl;
    std::cout << "最快推理时间: " << min_time << " ms" << std::endl;
    std::cout << "最慢推理时间: " << max_time << " ms" << std::endl;
    std::cout << "标准差: " << std_dev << " ms" << std::endl;
    std::cout << "平均FPS: " << avg_fps << std::endl;
    std::cout << "==================================" << std::endl;
    
    // 保存结果到文件（如果需要）
    if (!g_output_path.empty()) {
        std::ofstream out_file(g_output_path);
        if (out_file.is_open()) {
            out_file << "迭代次数,推理时间(ms)" << std::endl;
            for (int i = 0; i < inference_times.size(); i++) {
                out_file << i + 1 << "," << inference_times[i] << std::endl;
            }
            out_file.close();
            std::cout << "详细结果已保存到: " << g_output_path << std::endl;
        } else {
            std::cerr << "无法打开文件保存结果: " << g_output_path << std::endl;
        }
    }
}

// ============== 命令行参数解析 ==============
void print_usage(const char* program_name) {
    std::cout << "用法: " << program_name << " [选项]" << std::endl;
    std::cout << "选项:" << std::endl;
    std::cout << "  -m, --mode MODE      运行模式 (camera, image, video, benchmark)" << std::endl;
    std::cout << "  -i, --input PATH     输入文件路径 (图片或视频)" << std::endl;
    std::cout << "  -o, --output PATH    输出文件路径" << std::endl;
    std::cout << "  -c, --camera ID      摄像头设备ID (默认: " << kDefaultCameraIndex << ")" << std::endl;
    std::cout << "  -b, --benchmark N    基准测试迭代次数 (默认: 100)" << std::endl;
    std::cout << "  -n, --no-display     不显示检测结果" << std::endl;
    std::cout << "  -h, --help           显示此帮助信息" << std::endl;
    std::cout << std::endl;
    std::cout << "示例:" << std::endl;
    std::cout << "  " << program_name << " -m camera -c 0 -o output.avi" << std::endl;
    std::cout << "  " << program_name << " -m image -i input.jpg -o output.jpg" << std::endl;
    std::cout << "  " << program_name << " -m video -i input.mp4 -o output.avi" << std::endl;
    std::cout << "  " << program_name << " -m benchmark -b 500 -o results.csv" << std::endl;
}

bool parse_arguments(int argc, char** argv) {
    const char* const short_opts = "m:i:o:c:b:n:h";
    const option long_opts[] = {
        {"mode", required_argument, nullptr, 'm'},
        {"input", required_argument, nullptr, 'i'},
        {"output", required_argument, nullptr, 'o'},
        {"camera", required_argument, nullptr, 'c'},
        {"benchmark", required_argument, nullptr, 'b'},
        {"no-display", no_argument, nullptr, 'n'},
        {"help", no_argument, nullptr, 'h'},
        {nullptr, no_argument, nullptr, 0}
    };

    while (true) {
        const auto opt = getopt_long(argc, argv, short_opts, long_opts, nullptr);
        if (opt == -1) break;

        switch (opt) {
            case 'm':
                if (std::string(optarg) == "camera") {
                    g_run_mode = MODE_CAMERA;
                } else if (std::string(optarg) == "image") {
                    g_run_mode = MODE_IMAGE;
                } else if (std::string(optarg) == "video") {
                    g_run_mode = MODE_VIDEO;
                } else if (std::string(optarg) == "benchmark") {
                    g_run_mode = MODE_BENCHMARK;
                } else {
                    std::cerr << "错误: 未知模式 '" << optarg << "'" << std::endl;
                    return false;
                }
                break;
            case 'i':
                g_input_path = optarg;
                break;
            case 'o':
                g_output_path = optarg;
                break;
            case 'c':
                g_camera_index = std::stoi(optarg);
                break;
            case 'b':
                g_benchmark_iterations = std::stoi(optarg);
                break;
            case 'n':
                g_show_display = false;
                break;
            case 'h':
                print_usage(argv[0]);
                exit(0);
            default:
                print_usage(argv[0]);
                return false;
        }
    }

    // 验证参数
    if (g_run_mode == MODE_IMAGE || g_run_mode == MODE_VIDEO) {
        if (g_input_path.empty()) {
            std::cerr << "错误: 图片或视频模式需要指定输入文件路径" << std::endl;
            return false;
        }
        
        if (!fs::exists(g_input_path)) {
            std::cerr << "错误: 输入文件不存在: " << g_input_path << std::endl;
            return false;
        }
    }
    
    if (g_run_mode == MODE_BENCHMARK && g_benchmark_iterations <= 0) {
        std::cerr << "错误: 基准测试迭代次数必须大于0" << std::endl;
        return false;
    }

    return true;
}

// ============== 函数实现 ==============
void deserialize_engine(const std::string& engine_name, IRuntime** runtime, 
                       ICudaEngine** engine, IExecutionContext** context) {
    std::ifstream file(engine_name, std::ios::binary);
    if (!file.good()) {
        std::cerr << "Failed to read engine file: " << engine_name << std::endl;
        exit(1);
    }
    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);
    char* serialized_engine = new char[size];
    file.read(serialized_engine, size);
    file.close();

    *runtime = createInferRuntime(gLogger);
    if (!*runtime) {
        std::cerr << "Failed to create InferRuntime" << std::endl;
        exit(1);
    }
    
    *engine = (*runtime)->deserializeCudaEngine(serialized_engine, size);
    if (!*engine) {
        std::cerr << "Failed to deserialize CUDA engine" << std::endl;
        exit(1);
    }
    
    *context = (*engine)->createExecutionContext();
    if (!*context) {
        std::cerr << "Failed to create execution context" << std::endl;
        exit(1);
    }
    
    delete[] serialized_engine;
}

void prepare_buffers(ICudaEngine* engine, float** input_buffer_device, 
                    float** output_buffer_device, float** output_buffer_host,
                    int& output_size) {
    const int num_bindings = engine->getNbIOTensors();
    
    if (num_bindings != 2) {
        std::cerr << "Error: Expected 2 bindings, got " << num_bindings << std::endl;
        exit(1);
    }
    
    // 获取输入输出张量名称
    const char* input_tensor_name = engine->getIOTensorName(0);
    const char* output_tensor_name = engine->getIOTensorName(1);
    
    // 分配输入缓冲区
    Dims input_dims = engine->getTensorShape(input_tensor_name);
    int input_size = 1;
    for (int j = 0; j < input_dims.nbDims; j++) {
        input_size *= input_dims.d[j];
    }
    CUDA_CHECK(cudaMalloc((void**)input_buffer_device, input_size * sizeof(float)));
    
    // 分配输出缓冲区
    Dims output_dims = engine->getTensorShape(output_tensor_name);
    output_size = 1;
    for (int j = 0; j < output_dims.nbDims; j++) {
        output_size *= output_dims.d[j];
    }
    
    CUDA_CHECK(cudaMalloc((void**)output_buffer_device, output_size * sizeof(float)));
    *output_buffer_host = new float[output_size];
    
    // 输出维度信息用于调试
    std::cout << "输出维度信息: [";
    for (int i = 0; i < output_dims.nbDims; ++i) {
        std::cout << output_dims.d[i];
        if (i < output_dims.nbDims - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
}

void infer_only(IExecutionContext& context, cudaStream_t& stream, void** buffers, 
               float* output_data, int output_size, double& inference_time_ms) {
    auto start = std::chrono::steady_clock::now();
    
    // 设置输入和输出张量的设备指针
    // 首先需要获取张量名称
    const char* input_tensor_name = context.getEngine().getIOTensorName(0);
    const char* output_tensor_name = context.getEngine().getIOTensorName(1);
    
    context.setTensorAddress(input_tensor_name, buffers[0]);
    context.setTensorAddress(output_tensor_name, buffers[1]);
    
    // 执行推理
    if (!context.enqueueV3(stream)) {  // 使用 enqueueV3
        std::cerr << "ERROR: 推理执行失败" << std::endl;
        return;
    }
    
    // 异步拷贝输出数据
    CUDA_CHECK(cudaMemcpyAsync(output_data, buffers[1], output_size * sizeof(float), 
               cudaMemcpyDeviceToHost, stream));
    
    // 等待流完成
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    auto end = std::chrono::steady_clock::now();
    inference_time_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;
}

cv::Mat preprocess_img(cv::Mat& img, int input_w, int input_h, float& scale, int& pad_w, int& pad_h) {
    // 计算缩放比例 (保持宽高比)
    int img_w = img.cols;
    int img_h = img.rows;
    scale = std::min(static_cast<float>(input_w) / img_w, 
                    static_cast<float>(input_h) / img_h);
    
    // 计算新尺寸
    int new_w = static_cast<int>(img_w * scale);
    int new_h = static_cast<int>(img_h * scale);
    
    // 计算填充
    pad_w = (input_w - new_w) / 2;
    pad_h = (input_h - new_h) / 2;
    
    // 缩放图像
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h));
    
    // 创建填充后的图像
    cv::Mat out = cv::Mat::zeros(input_h, input_w, CV_8UC3);
    out.setTo(cv::Scalar(114, 114, 114));
    resized.copyTo(out(cv::Rect(pad_w, pad_h, new_w, new_h)));
    
    return out;
}

// 优化后的后处理函数
std::vector<Detection> correct_postprocess(float* output, int img_width, int img_height, 
                                          float scale, int pad_w, int pad_h, int num_boxes) {
    std::vector<Detection> detections;
    detections.reserve(num_boxes); // 预分配内存
    
    // 获取类别数量
    const int num_classes = kClassNames.size();
    const int elements_per_box = 4 + num_classes;
    
    // 提前计算逆缩放因子
    const float inv_scale = 1.0f / scale;
    
    for (int i = 0; i < num_boxes; ++i) {
        // 直接访问数组元素，避免多次指针计算
        const float* box_ptr = output + i;
        const float x_c = box_ptr[0];
        const float y_c = box_ptr[num_boxes];
        const float w = box_ptr[2 * num_boxes];
        const float h = box_ptr[3 * num_boxes];
        
        // 找到最高置信度的类别
        float max_conf = 0;
        int class_id = -1;
        
        // 使用指针直接访问类别分数部分
        const float* scores_ptr = output + 4 * num_boxes;
        for (int c = 0; c < num_classes; ++c) {
            const float cls_conf = scores_ptr[c * num_boxes + i];
            if (cls_conf > max_conf) {
                max_conf = cls_conf;
                class_id = c;
            }
        }
        
        // 提前过滤低置信度的检测
        if (max_conf < kConfThresh || class_id == -1) continue;
        
        // 坐标转换: 从letterbox坐标转回原始图像坐标
        const float x_center = (x_c - pad_w) * inv_scale;
        const float y_center = (y_c - pad_h) * inv_scale;
        const float abs_w = w * inv_scale;
        const float abs_h = h * inv_scale;
        
        // 计算边界框坐标
        float x1 = x_center - abs_w / 2;
        float y1 = y_center - abs_h / 2;
        float x2 = x_center + abs_w / 2;
        float y2 = y_center + abs_h / 2;
        
        // 边界检查
        x1 = std::max(0.0f, std::min(x1, static_cast<float>(img_width - 1)));
        y1 = std::max(0.0f, std::min(y1, static_cast<float>(img_height - 1)));
        x2 = std::max(0.0f, std::min(x2, static_cast<float>(img_width - 1)));
        y2 = std::max(0.0f, std::min(y2, static_cast<float>(img_height - 1)));
        
        // 检查边界框有效性
        if (x1 >= x2 || y1 >= y2) continue;
        
        detections.push_back({
            {x1, y1, x2, y2},
            max_conf,
            class_id
        });
    }
    
    // 应用NMS
    if (!detections.empty()) {
        return nms_cpu(detections, kNmsThresh);
    }
    return detections;
}

// 优化后的NMS实现
std::vector<Detection> nms_cpu(std::vector<Detection>& detections, float iou_threshold) {
    if (detections.empty()) return {};
    
    // 按置信度降序排序
    std::sort(detections.begin(), detections.end(), 
             [](const Detection& a, const Detection& b) { 
                 return a.conf > b.conf; 
             });
    
    // 预计算所有区域
    std::vector<float> areas;
    areas.reserve(detections.size());
    for (const auto& det : detections) {
        const float w = det.bbox[2] - det.bbox[0];
        const float h = det.bbox[3] - det.bbox[1];
        areas.push_back(w * h);
    }
    
    std::vector<bool> keep(detections.size(), true);
    std::vector<Detection> final_detections;
    final_detections.reserve(detections.size() / 2); // 预分配内存
    
    for (size_t i = 0; i < detections.size(); ++i) {
        if (!keep[i]) continue;
        
        final_detections.push_back(detections[i]);
        
        for (size_t j = i + 1; j < detections.size(); ++j) {
            if (!keep[j] || detections[i].class_id != detections[j].class_id) 
                continue;
            
            const float* bbox_i = detections[i].bbox;
            const float* bbox_j = detections[j].bbox;
            
            // 计算交集
            const float inter_x1 = std::max(bbox_i[0], bbox_j[0]);
            const float inter_y1 = std::max(bbox_i[1], bbox_j[1]);
            const float inter_x2 = std::min(bbox_i[2], bbox_j[2]);
            const float inter_y2 = std::min(bbox_i[3], bbox_j[3]);
            
            const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
            const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
            const float inter_area = inter_w * inter_h;
            
            const float iou = inter_area / (areas[i] + areas[j] - inter_area + 1e-6f);
            
            if (iou > iou_threshold) {
                keep[j] = false;
            }
        }
    }
    
    return final_detections;
}

// 优化后的绘制函数
void draw_detections(cv::Mat& img, const std::vector<Detection>& detections, double inference_fps, double avg_fps) {
    // 显示帧率信息
    std::string fps_info = cv::format("FPS: %.1f (%.1f avg)", inference_fps, avg_fps);
    cv::putText(img, fps_info, cv::Point(20, 30), 
               cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
    
    // 显示摄像头编号
    std::string cam_info = cv::format("Cam %d", g_camera_index);
    cv::putText(img, cam_info, cv::Point(20, 60), 
               cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);

    // 为每个类别定义不同颜色
    static const std::vector<cv::Scalar> colors = {
        cv::Scalar(0, 0, 255),   
        cv::Scalar(0, 255, 0),   
        cv::Scalar(255, 0, 0),   
        cv::Scalar(0, 255, 255), 
        cv::Scalar(255, 0, 255), 
        cv::Scalar(255, 255, 0)  
    };

    for (const auto& det : detections) {
        int class_id = det.class_id;
        if (class_id < 0 || class_id >= kClassNames.size()) continue;

        int x1 = static_cast<int>(det.bbox[0]);
        int y1 = static_cast<int>(det.bbox[1]);
        int x2 = static_cast<int>(det.bbox[2]);
        int y2 = static_cast<int>(det.bbox[3]);

        // 为每个类别分配颜色
        cv::Scalar color = colors[class_id % colors.size()];
        
        // 绘制边界框
        cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), color, kBoxThickness);
        
        // 创建标签文本
        std::string label = cv::format("%s %.2f", kClassNames[class_id].c_str(), det.conf);
        
        // 计算文本大小和背景位置
        int baseline;
        cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::Rect text_bg(x1, y1 - text_size.height - 5, text_size.width, text_size.height + 5);
        
        // 绘制文本背景
        cv::rectangle(img, text_bg, color, cv::FILLED);
        
        // 绘制文本
        cv::putText(img, label, cv::Point(x1, y1 - 5), 
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }
}
