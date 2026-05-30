#include <dlfcn.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <ctime>
#include <cstdint>
#include <sys/time.h>

#include <getopt.h>
#include <sys/stat.h>

#include "RuntimeAPI.h"
#include "post_process.h"

#include "opencv2/core/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"

#include <android/log.h>

#include "yolo_config.h"

#define OBJ_NUMB_MAX_SIZE 64
#define BOX_LEN 4

#define LOG_TAG "MyNativeLib"  // 自定义日志标签（便于过滤）
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, ##__VA_ARGS__);
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, ##__VA_ARGS__);


float scale;
int pad_left, pad_top;

int img_width = 0;
int img_height = 0;

void * handle;
void * runtime = nullptr;

cv::Mat letterbox(cv::Mat &src, int h, int w, float& scale, int& pad_left, int& pad_top) {
    struct timeval start_time, stop_time;
    gettimeofday(&start_time, NULL);

    int in_w = src.cols;
    int in_h = src.rows;
    scale = std::min((float)h / in_h, (float)w / in_w);

    int inside_w = (int)std::round(in_w * scale);
    int inside_h = (int)std::round(in_h * scale);

    pad_left = (w - inside_w) / 2;
    pad_top = (h - inside_h) / 2;

    cv::Mat resized;
    if (inside_w == in_w && inside_h == in_h) {
        resized = src;
    } else {
        cv::resize(src, resized, cv::Size(inside_w, inside_h));
    }

    cv::Mat bordered;
    cv::copyMakeBorder(
            resized, bordered,
            pad_top, h - inside_h - pad_top,
            pad_left, w - inside_w - pad_left,
            cv::BORDER_CONSTANT,
            cv::Scalar(114, 114, 114)
    );

    gettimeofday(&stop_time, NULL);
    LOGI("letterbox方法处理时间(微秒): %ld", (stop_time.tv_sec - start_time.tv_sec) * 1000000  + stop_time.tv_usec - start_time.tv_usec);

    return bordered;
}

void * load_func(void * handle, const char * func_name) {
    /* Load the function specified by func_name, and exit if the loading is failed. */

    void * func_ptr = dlsym(handle, func_name);

    if (func_name == nullptr) {
        exit(2);
    }
    return func_ptr;
}

int create(char *model_path) {


    // 加载MTK Runtime库
//    handle = dlopen("/vendor/lib64/libneuron_runtime.7.so", RTLD_LAZY);
//    if (!handle) {
//        LOGE("Load MTK Runtime failed: %s", dlerror());
//        return -1;
//    }

    // MTK Runtime函数指针声明
    typedef int (*NeuronRuntime_create)(const EnvOptions* options, void** runtime);
    typedef int (*NeuronRuntime_loadNetworkFromFile)(void* runtime, const char* pathToDlaFile);
    typedef int (*NeuronRuntime_loadNetworkFromBuffer)(void* runtime, const void* buffer, size_t size);
    typedef int (*NeuronRuntime_setInput)(void* runtime, uint64_t handle, const void* buffer, size_t length, BufferAttribute attr);
    typedef int (*NeuronRuntime_setSingleInput)(void* runtime, const void* buffer, size_t length, BufferAttribute attr);
    typedef int (*NeuronRuntime_setOutput)(void* runtime, uint64_t handle, void* buffer, size_t length, BufferAttribute attr);
    typedef int (*NeuronRuntime_setSingleOutput)(void* runtime, void* buffer, size_t length, BufferAttribute attr);
    typedef int (*NeuronRuntime_setQoSOption)(void* runtime, const QoSOptions* qosOption);
    typedef int (*NeuronRuntime_getInputSize)(void* runtime, uint64_t handle, size_t* size);
    typedef int (*NeuronRuntime_getSingleInputSize)(void* runtime, size_t* size);
    typedef int (*NeuronRuntime_getOutputSize)(void* runtime, uint64_t handle, size_t* size);
    typedef int (*NeuronRuntime_getSingleOutputSize)(void* runtime, size_t* size);
    typedef int (*NeuronRuntime_getProfiledQoSData)(void* runtime, ProfiledQoSData** profiledQoSData, uint8_t* execBoostValue);
    typedef int (*NeuronRuntime_inference)(void* runtime);
    typedef void (*NeuronRuntime_release)(void* runtime);
    typedef int (*NeuronRuntime_getOutputNumber)(void* runtime, size_t* size);


    // Setup the environment options for the Neuron Runtime
    EnvOptions envOptions = {};
    envOptions.deviceKind = kEnvOptHardware;
    envOptions.suppressInputConversion = false;
    envOptions.suppressOutputConversion = false;
    envOptions.MDLACoreOption = Single;

    // Setup the QoS options for the Neuron Runtime
    // Please refer to the explanation above for details
    QoSOptions qosOptions = {
            NEURONRUNTIME_PREFER_PERFORMANCE,  // Preference
            NEURONRUNTIME_PRIORITY_MED,  // Priority
            NEURONRUNTIME_BOOSTVALUE_MAX,  // Boost value
            0,  // Deadline
            0,  // Abort time
            0,  // Profiled QoS Data
    };

    // Declare function pointer to each functions,
    // and load the function address into function pointer
//使用宏定义 批量加载动态库中的函数，并将其转换为函数指针，以便后续调用
#define LOAD_FUNCTIONS(FUNC_NAME, VARIABLE_NAME) \
        FUNC_NAME VARIABLE_NAME = reinterpret_cast<FUNC_NAME>(load_func(handle, #FUNC_NAME));
    LOAD_FUNCTIONS(NeuronRuntime_create, rt_create)
    LOAD_FUNCTIONS(NeuronRuntime_loadNetworkFromFile, loadNetworkFromFile)
    LOAD_FUNCTIONS(NeuronRuntime_setInput, setInput)
    LOAD_FUNCTIONS(NeuronRuntime_setSingleInput, setSingleInput)
    LOAD_FUNCTIONS(NeuronRuntime_setOutput, setOutput)
    LOAD_FUNCTIONS(NeuronRuntime_setSingleOutput, setSingleOutput)
    LOAD_FUNCTIONS(NeuronRuntime_setQoSOption, setQoSOption);
    LOAD_FUNCTIONS(NeuronRuntime_inference, inference)
    LOAD_FUNCTIONS(NeuronRuntime_release, release)
    LOAD_FUNCTIONS(NeuronRuntime_getInputSize, getInputSize)
    LOAD_FUNCTIONS(NeuronRuntime_getSingleInputSize, getSingleInputSize)
    LOAD_FUNCTIONS(NeuronRuntime_getOutputSize, getOutputSize)
    LOAD_FUNCTIONS(NeuronRuntime_getSingleOutputSize, getSingleOutputSize)
    LOAD_FUNCTIONS(NeuronRuntime_getProfiledQoSData, getProfiledQoSData);
    LOAD_FUNCTIONS(NeuronRuntime_getOutputNumber, getOutputNumber);
#undef LOAD_FUNCTIONS


    int err_code = (*rt_create)(&envOptions, &runtime);// rt_create：函数指针，指向动态加载的 NeuronRuntime_create 函数
    //int err_code = NeuronRuntime_create(&envOptions, &runtime);
    if (err_code != NEURONRUNTIME_NO_ERROR) {
//        std::cerr << "Failed to create Neuron runtime." << std::endl;
        exit(3);
    }

    err_code = (*loadNetworkFromFile)(runtime, model_path);
    //err_code = NeuronRuntime_loadNetworkFromFile(runtime, model_path);


    if (err_code != NEURONRUNTIME_NO_ERROR) {

        exit(3);
    }

    // (Optional) Check the required input buffer size
    size_t required_size;
    err_code = (*getSingleInputSize)(runtime, &required_size);
    //err_code = NeuronRuntime_getSingleInputSize(runtime, &required_size);


    if (err_code != NEURONRUNTIME_NO_ERROR) {
//        std::cerr << "Failed to get single input size for network." << std::endl;
        exit(3);
    }
//    std::cout << "The required size of the input buffer is " << required_size << std::endl;

    // Step 3. Set the input buffer with our memory buffer (pixels inside)
//    std::cout << "Step 3. Set the input buffer with our memory buffer (pixels inside) " << std::endl;
//    BufferAttribute attr {-1};
//    err_code = (*setSingleInput)(runtime, static_cast<void *>(byte_buffer.get()), 3 * INPUT_SIZE * INPUT_SIZE, attr);
//
//    if (err_code != NEURONRUNTIME_NO_ERROR) {
//        std::cerr << "Failed to set single input for network. err_code: " << err_code << std::endl;
//        exit(3);
//    }


    return 0;
}

void destroy() {
    // 释放资源

//    // 加载MTK Runtime库
//    handle = dlopen("/vendor/lib64/libneuron_runtime.7.so", RTLD_LAZY);
//    if (!handle) {
//        LOGE("Load MTK Runtime failed: %s", dlerror());
//        return ;
//    }

    // typedef to the functions pointer signatures.
    typedef void (*NeuronRuntime_release)(void* runtime);

#define LOAD_FUNCTIONS(FUNC_NAME, VARIABLE_NAME) \
        FUNC_NAME VARIABLE_NAME = reinterpret_cast<FUNC_NAME>(load_func(handle, #FUNC_NAME));
    LOAD_FUNCTIONS(NeuronRuntime_release, release)
#undef LOAD_FUNCTIONS

    // Step 6. Release the runtime resource
    (*release)(runtime); // 释放运行时资源
}

void preprocess_image(
        const cv::Mat& input_image,
        uint8_t* output_image,
        int width,
        int height,
        float scale,
        int zero_point
) {
    CV_Assert(input_image.type() == CV_8UC3);
    CV_Assert(input_image.cols == width && input_image.rows == height);

    struct timeval start, end;
    gettimeofday(&start, NULL);

    const int channel_size = height * width;
    const float alpha = 1.0f / (255.0f * scale);
    const float beta = static_cast<float>(zero_point) * alpha;
    static float cached_scale = -1.0f;
    static int cached_zero_point = 0;
    static uint8_t quant_lut[256];
    if (cached_scale != scale || cached_zero_point != zero_point) {
        for (int value = 0; value < 256; ++value) {
            int q = static_cast<int>(std::round(value * alpha + beta));
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            quant_lut[value] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
        cached_scale = scale;
        cached_zero_point = zero_point;
    }

    uint8_t* out_r = output_image;
    uint8_t* out_g = output_image + channel_size;
    uint8_t* out_b = output_image + channel_size * 2;

#ifdef USE_OPENMP
#pragma omp parallel for
#endif
    for (int y = 0; y < height; ++y) {
        const uint8_t* row = input_image.ptr<uint8_t>(y);
        const int row_offset = y * width;
        for (int x = 0; x < width; ++x) {
            const int src_offset = x * 3;
            const int dst_offset = row_offset + x;

            out_r[dst_offset] = quant_lut[row[src_offset]];
            out_g[dst_offset] = quant_lut[row[src_offset + 1]];
            out_b[dst_offset] = quant_lut[row[src_offset + 2]];
        }
    }

    gettimeofday(&end, NULL);
    LOGI("优化后预处理时间(微秒): %ld", (end.tv_sec - start.tv_sec) * 1000000 + (end.tv_usec - start.tv_usec));
}

cv::Mat convertYUV420PtoRGB(const uint8_t* yuvData, int width, int height) {
    // 构造包含完整YUV数据的Mat
    cv::Mat yuvMat(height * 3/2, width, CV_8UC1, (void*)yuvData);

    // 转换为RGB（I420对应YUV420P）
    cv::Mat rgbMat;
    cv::cvtColor(yuvMat, rgbMat, cv::COLOR_YUV2RGB_I420);

    return rgbMat;
}


bool run_yolo(char *inDataRaw, char *y0, char *y1, char *y2, const char *format, int width, int height) {
    struct timeval run_yolo_start_time, run_yolo_stop_time;
    gettimeofday(&run_yolo_start_time, NULL);
    const float    nms_threshold      = g_config.nms_thresh;
    const float    box_conf_threshold = g_config.box_thresh;

    struct timeval start_time, stop_time;
    struct timeval pre_start_time, pre_stop_time;

    struct timeval opencv_start_time, opencv_stop_time;


    int i;

    // Setup the QoS options for the Neuron Runtime
    // Please refer to the explanation above for details
    QoSOptions qosOptions = {
            NEURONRUNTIME_PREFER_PERFORMANCE,  // Preference
            NEURONRUNTIME_PRIORITY_MED,  // Priority
            NEURONRUNTIME_BOOSTVALUE_MAX,  // Boost value
            0,  // Deadline
            0,  // Abort time
            0,  // Profiled QoS Data
    };

#ifdef PREIMAGE_BY_PC_FOR_DEBUG

#else
    gettimeofday(&pre_start_time, NULL);

    //图像预处理
    gettimeofday(&opencv_start_time, NULL);
//    int height = 720;
//    int width = 1280;
//    int height = 1080;
//    int width = 1920;
    if (!inDataRaw) {
        LOGE("Input data is null!");
        return false; // 或者根据上下文处理错误
    }


    cv::Mat rgbMat = convertYUV420PtoRGB((uint8_t *)inDataRaw,width,height);
    img_width  = rgbMat.cols;
    img_height = rgbMat.rows;
    LOGI("img_width: %d, img_height: %d", img_width, img_height);


    //保存图片 以时间为文件名，格式jpg
//    std::string fileName = std::to_string(opencv_start_time.tv_sec) + std::to_string(opencv_start_time.tv_usec) + ".jpg";
//    std::string filePath = "/sdcard/Pictures/";
//    fileName = filePath + fileName;
//    LOGI("save image for debug fileName=%s", fileName.c_str());
//    cv::imwrite(fileName, rgbMat);


    gettimeofday(&opencv_stop_time, NULL);

    LOGI("inDataRaw到转为RGB格式处理时间(微秒): %ld", (opencv_stop_time.tv_sec - opencv_start_time.tv_sec) * 1000000 + opencv_stop_time.tv_usec - opencv_start_time.tv_usec);

    // Letterbox预处理：保持比例缩放并填充到固定尺寸 (INPUT_SIZE x INPUT_SIZE)
    cv::Mat resizeimg = letterbox(rgbMat, g_config.input_size, g_config.input_size, scale, pad_left, pad_top);

    // 图像归一化与量化（适配模型输入）

    const size_t input_buffer_size = 1 * 3 * g_config.input_size * g_config.input_size * sizeof(uint8_t);
    static std::vector<uint8_t> byte_buffer;
    if (byte_buffer.size() != input_buffer_size) {
        byte_buffer.resize(input_buffer_size);
    }

    // 预处理图像，直接写入模型输入buffer，避免每帧额外malloc和memcpy。
    preprocess_image(resizeimg, byte_buffer.data(), g_config.input_size, g_config.input_size,
                     g_config.input_scale, g_config.input_zero_point);

    gettimeofday(&pre_stop_time, NULL);
    LOGI("前处理时间: %ld", (pre_stop_time.tv_sec - pre_start_time.tv_sec) * 1000000 + pre_stop_time.tv_usec - pre_start_time.tv_usec);
#endif
    // typedef to the functions pointer signatures.
    typedef int (*NeuronRuntime_create)(const EnvOptions* options, void** runtime);
    typedef int (*NeuronRuntime_loadNetworkFromFile)(void* runtime, const char* pathToDlaFile);
    typedef int (*NeuronRuntime_loadNetworkFromBuffer)(void* runtime, const void* buffer, size_t size);
    typedef int (*NeuronRuntime_setInput)(void* runtime, uint64_t handle, const void* buffer, size_t length, BufferAttribute attr);
    typedef int (*NeuronRuntime_setSingleInput)(void* runtime, const void* buffer, size_t length, BufferAttribute attr);
    typedef int (*NeuronRuntime_setOutput)(void* runtime, uint64_t handle, void* buffer, size_t length, BufferAttribute attr);
    typedef int (*NeuronRuntime_setSingleOutput)(void* runtime, void* buffer, size_t length, BufferAttribute attr);
    typedef int (*NeuronRuntime_setQoSOption)(void* runtime, const QoSOptions* qosOption);
    typedef int (*NeuronRuntime_getInputSize)(void* runtime, uint64_t handle, size_t* size);
    typedef int (*NeuronRuntime_getSingleInputSize)(void* runtime, size_t* size);
    typedef int (*NeuronRuntime_getOutputSize)(void* runtime, uint64_t handle, size_t* size);
    typedef int (*NeuronRuntime_getSingleOutputSize)(void* runtime, size_t* size);
    typedef int (*NeuronRuntime_getProfiledQoSData)(void* runtime, ProfiledQoSData** profiledQoSData, uint8_t* execBoostValue);
    typedef int (*NeuronRuntime_inference)(void* runtime);
    typedef void (*NeuronRuntime_release)(void* runtime);
    typedef int (*NeuronRuntime_getOutputNumber)(void* runtime, size_t* size);

    //使用宏定义 批量加载动态库中的函数，并将其转换为函数指针，以便后续调用
#define LOAD_FUNCTIONS(FUNC_NAME, VARIABLE_NAME) \
        FUNC_NAME VARIABLE_NAME = reinterpret_cast<FUNC_NAME>(load_func(handle, #FUNC_NAME));
    LOAD_FUNCTIONS(NeuronRuntime_create, rt_create)
    LOAD_FUNCTIONS(NeuronRuntime_loadNetworkFromFile, loadNetworkFromFile)
    LOAD_FUNCTIONS(NeuronRuntime_setInput, setInput)
    LOAD_FUNCTIONS(NeuronRuntime_setSingleInput, setSingleInput)
    LOAD_FUNCTIONS(NeuronRuntime_setOutput, setOutput)
    LOAD_FUNCTIONS(NeuronRuntime_setSingleOutput, setSingleOutput)
    LOAD_FUNCTIONS(NeuronRuntime_setQoSOption, setQoSOption);
    LOAD_FUNCTIONS(NeuronRuntime_inference, inference)
    LOAD_FUNCTIONS(NeuronRuntime_release, release)
    LOAD_FUNCTIONS(NeuronRuntime_getInputSize, getInputSize)
    LOAD_FUNCTIONS(NeuronRuntime_getSingleInputSize, getSingleInputSize)
    LOAD_FUNCTIONS(NeuronRuntime_getOutputSize, getOutputSize)
    LOAD_FUNCTIONS(NeuronRuntime_getSingleOutputSize, getSingleOutputSize)
    LOAD_FUNCTIONS(NeuronRuntime_getProfiledQoSData, getProfiledQoSData);
    LOAD_FUNCTIONS(NeuronRuntime_getOutputNumber, getOutputNumber);
#undef LOAD_FUNCTIONS

    gettimeofday(&start_time, NULL);

    // (Optional) Check the required input buffer size
    size_t required_size;
    int err_code = (*getSingleInputSize)(runtime, &required_size);
    if (err_code != NEURONRUNTIME_NO_ERROR) {
        exit(3);
    }
    LOGI("The required size of the input buffer is %d", required_size);

    // Step 3. Set the input buffer with our memory buffer (pixels inside)
    BufferAttribute attr {-1}; // -1, the buffer is a non-ION buffer
    // 设置输入缓冲区（预处理后的图像数据）

    err_code = (*setSingleInput)(
            runtime,                                // The address of the created neuron runtime instance.
            static_cast<void *>(byte_buffer.data()), // The input buffer
            3 * g_config.input_size * g_config.input_size,            // The input buffer size
            attr                                    // The buffer attribute for setting ION
    );

    if (err_code != NEURONRUNTIME_NO_ERROR) {
        exit(3);
    }

    // (Optional) Check the required output buffer size
    // 设置输出缓冲区（分配内存并绑定）
    size_t outputNumber = 1001;

    err_code = getOutputNumber(runtime, &outputNumber);

    LOGI("outputNumber: %d", outputNumber);

    float * out_buf[outputNumber];
    int out_buf_size[outputNumber];

    for(i = 0; i < outputNumber;i++){
        err_code = (*getOutputSize)(runtime, i, &required_size);
        LOGI("output %d : required_size: %d", i, required_size);
        out_buf[i] = (float *)malloc(required_size);
        //out_object[i] = (Object *)malloc(sizeof(Object));
        out_buf_size[i] = required_size;
        memset((char *)out_buf[i],0x00,required_size);

        err_code = (*setOutput)(runtime, i, static_cast<void *>(out_buf[i]), required_size, attr);
    }
    // 输入：将预处理后的图像数据传递给模型。
    // 输出：为每个输出层分配内存，并绑定到运行时。


    if (err_code != NEURONRUNTIME_NO_ERROR) {
        LOGE("Failed to set single output for network.");
        exit(3);
    }

    // (Optional) Set QoS Option
    err_code = (*setQoSOption)(runtime, &qosOptions);
    if (err_code != NEURONRUNTIME_NO_ERROR) {
        LOGE("Failed to set QoS option, using default setting instead");
    }


    // Step 5. Do the inference with Neuron Runtime
    LOGI("begin to inference .");
    err_code = (*inference)(runtime); // 执行推理
    if (err_code != NEURONRUNTIME_NO_ERROR) {
        LOGE("Failed to inference the input. error code: %d", err_code);
        exit(3);
    }

    gettimeofday(&stop_time, NULL);

    // 确保输出数量为3
    if (outputNumber != 3) {
        LOGE("Error: Expected 3 outputs, got %d", outputNumber);
        return false;
    }

    // 将输出数据复制到y0, y1, y2
    memcpy(y0, out_buf[0], out_buf_size[0]);
    memcpy(y1, out_buf[1], out_buf_size[1]);
    memcpy(y2, out_buf[2], out_buf_size[2]);

    // 释放动态分配的输出缓冲区内存
    for (i = 0; i < outputNumber; i++) {
        free(out_buf[i]);
    }
    LOGI("inference end.");

    LOGI("推理时间: %ld", (stop_time.tv_sec - start_time.tv_sec) * 1000000 + stop_time.tv_usec - start_time.tv_usec);

    gettimeofday(&run_yolo_stop_time, NULL);
    LOGI("c++中run_yolo方法运行时间(微秒): %ld", (run_yolo_stop_time.tv_sec - run_yolo_start_time.tv_sec) * 1000000 + run_yolo_stop_time.tv_usec - run_yolo_start_time.tv_usec);
    return true;
}

int yolo_post_process(char *grid0_buf, char *grid1_buf, char *grid2_buf,
                      int *ids, float *scores, float *boxes) {

    struct timeval post_start_time, post_stop_time;
    gettimeofday(&post_start_time, NULL);

    int ret;

    float scale_w = scale;
    float scale_h = scale;
    LOGI("装箱的scale: %f",scale);

    detect_result_group_t detect_result_group;
    std::vector<float>    out_scales = {g_config.output_scale[0], g_config.output_scale[1], g_config.output_scale[2]};
    std::vector<int32_t>  out_zps = {g_config.output_zero_point[0], g_config.output_zero_point[1], g_config.output_zero_point[2]};

    // 后处理：解析输出层数据，生成检测结果
    ret = post_process((int8_t*)grid0_buf, (int8_t*)grid1_buf, (int8_t*)grid2_buf,
                       g_config.input_size, g_config.input_size, g_config.box_thresh, g_config.nms_thresh,
                       scale_w, scale_h, out_zps, out_scales, &detect_result_group);

    if (ret < 0) {
        LOGE("yolo_post_process: post process failed!");
        return -1;
    }

    // 在调用 post_process 后添加坐标修正逻辑
    for (int i = 0; i < detect_result_group.count; i++) {
        detect_result_t* det = &(detect_result_group.results[i]);

//        LOGI("在调用 post_process 后 det->box.left: %d",det->box.left);
//        LOGI("在调用 post_process 后 det->box.top: %d",det->box.top);
//        LOGI("在调用 post_process 后 det->box.right: %d",det->box.right);
//        LOGI("在调用 post_process 后 det->box.bottom: %d",det->box.bottom);

        // Step 1: 去除填充影响（模型输出坐标基于填充后的图像）
        det->box.left -= pad_left;
        det->box.top -= pad_top;
        det->box.right -= pad_left;
        det->box.bottom -= pad_top;

//        LOGI("pad_left: %d",pad_left);
//        LOGI("pad_top: %d",pad_top);
//
//        LOGI("Step 1: 去除填充影响 后 det->box.left: %d",det->box.left);
//        LOGI("Step 1: 去除填充影响 后 det->box.top: %d",det->box.top);
//        LOGI("Step 1: 去除填充影响 后 det->box.right: %d",det->box.right);
//        LOGI("Step 1: 去除填充影响 后 det->box.bottom: %d",det->box.bottom);

        // Step 2: 确保坐标在有效区域（基于缩放后的图像区域）
        int effective_width = g_config.input_size - 2 * pad_left;
        int effective_height = g_config.input_size - 2 * pad_top;
        det->box.left = std::max(0, std::min(det->box.left, effective_width - 1));
        det->box.top = std::max(0, std::min(det->box.top, effective_height - 1));
        det->box.right = std::max(0, std::min(det->box.right, effective_width - 1));
        det->box.bottom = std::max(0, std::min(det->box.bottom, effective_height - 1));

        // Step 3: 映射到原图坐标系（基于实际缩放比例）
        det->box.left = (int)(det->box.left / scale);
        det->box.top = (int)(det->box.top / scale);
        det->box.right = (int)(det->box.right / scale);
        det->box.bottom = (int)(det->box.bottom / scale);

//        LOGI("scale: %f",scale);//1.2 = 1536/1280
//        LOGI("Step 3: 映射到原图坐标系（基于实际缩放比例） 后 det->box.left: %d",det->box.left);
//        LOGI("Step 3: 映射到原图坐标系（基于实际缩放比例） 后 det->box.top: %d",det->box.top);
//        LOGI("Step 3: 映射到原图坐标系（基于实际缩放比例） 后 det->box.right: %d",det->box.right);
//        LOGI("Step 3: 映射到原图坐标系（基于实际缩放比例） 后 det->box.bottom: %d",det->box.bottom);

        // Step 4: 边界检查（防止超出原图）
        det->box.left = std::max(0, std::min(det->box.left, img_width - 1));
        det->box.top = std::max(0, std::min(det->box.top, img_height - 1));
        det->box.right = std::max(0, std::min(det->box.right, img_width - 1));
        det->box.bottom = std::max(0, std::min(det->box.bottom, img_height - 1));

        // 存储结果
        ids[i] = det->class_id;
        scores[i] = det->prop;
        boxes[i*4+0] = det->box.left;
        boxes[i*4+1] = det->box.top;
        boxes[i*4+2] = det->box.right;
        boxes[i*4+3] = det->box.bottom;

//        LOGI("存储结果 det->box.left: %d",det->box.left);
//        LOGI("存储结果 det->box.top: %d",det->box.top);
//        LOGI("存储结果 det->box.right: %d",det->box.right);
//        LOGI("存储结果 det->box.bottom: %d",det->box.bottom);
    }


    gettimeofday(&post_stop_time, NULL);
    LOGI("后处理时间(微秒): %ld", (post_stop_time.tv_sec - post_start_time.tv_sec)*1000000 + post_stop_time.tv_usec - post_start_time.tv_usec);

    return detect_result_group.count;
}
