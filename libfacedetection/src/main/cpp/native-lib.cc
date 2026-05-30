#include <jni.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <sched.h>
#include <android/log.h>

#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

#include "face_post_process.h"
#include "RuntimeAPI.h"

#define LOG_TAG "FaceNativeLib"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, ##__VA_ARGS__);
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, ##__VA_ARGS__);

// Error code check helper
#define CHECK_ERROR(err) ((err) != 0)

static void* handle = nullptr;
static void* runtime = nullptr;

// Model input constants
#define FACE_MODEL_INPUT_WIDTH  300
#define FACE_MODEL_INPUT_HEIGHT 300
#define FACE_INPUT_CHANNEL      3

// Preprocessing parameters (matching Linux tensor_transform)
#define INPUT_SCALE  127.5f
#define INPUT_ZERO_POINT 127

// MTK Runtime function pointer types
typedef int (*NeuronRuntime_create_t)(const EnvOptions* options, void** runtime);
typedef int (*NeuronRuntime_loadNetworkFromFile_t)(void* runtime, const char* pathToDlaFile);
typedef int (*NeuronRuntime_setInput_t)(void* runtime, uint64_t handle, const void* buffer, size_t length, BufferAttribute attr);
typedef int (*NeuronRuntime_setSingleInput_t)(void* runtime, const void* buffer, size_t length, BufferAttribute attr);
typedef int (*NeuronRuntime_setOutput_t)(void* runtime, uint64_t handle, void* buffer, size_t length, BufferAttribute attr);
typedef int (*NeuronRuntime_setSingleOutput_t)(void* runtime, void* buffer, size_t length, BufferAttribute attr);
typedef int (*NeuronRuntime_inference_t)(void* runtime);
typedef void (*NeuronRuntime_release_t)(void* runtime);
typedef int (*NeuronRuntime_getInputSize_t)(void* runtime, uint64_t handle, size_t* size);
typedef int (*NeuronRuntime_getOutputSize_t)(void* runtime, uint64_t handle, size_t* size);
typedef int (*NeuronRuntime_getInputNumber_t)(void* runtime, size_t* size);
typedef int (*NeuronRuntime_getOutputNumber_t)(void* runtime, size_t* size);

// Function pointers
static NeuronRuntime_create_t rt_create = nullptr;
static NeuronRuntime_loadNetworkFromFile_t loadNetworkFromFile = nullptr;
static NeuronRuntime_setInput_t setInput = nullptr;
static NeuronRuntime_setSingleInput_t setSingleInput = nullptr;
static NeuronRuntime_setOutput_t setOutput = nullptr;
static NeuronRuntime_setSingleOutput_t setSingleOutput = nullptr;
static NeuronRuntime_inference_t inference = nullptr;
static NeuronRuntime_release_t release = nullptr;
static NeuronRuntime_getInputSize_t getInputSize = nullptr;
static NeuronRuntime_getOutputSize_t getOutputSize = nullptr;
static NeuronRuntime_getInputNumber_t getInputNumber = nullptr;
static NeuronRuntime_getOutputNumber_t getOutputNumber = nullptr;

// Letterbox parameters (need to be accessible for post-processing)
static float g_scale = 0.0f;
static float g_pad_left = 0.0f;
static float g_pad_top = 0.0f;

void* load_func(void* h, const char* func_name) {
    void* func = dlsym(h, func_name);
    if (!func) {
        LOGE("Cannot find function: %s", func_name);
    }
    return func;
}

// YUV420SP to RGB conversion (NV12/NV21 format)
static void yuv420sp_to_rgb(const uint8_t* yuv, uint8_t* rgb, int width, int height) {
    const uint8_t* y_plane = yuv;
    const uint8_t* uv_plane = yuv + width * height;

    for (int j = 0; j < height; j++) {
        for (int i = 0; i < width; i++) {
            int y_idx = j * width + i;
            int uv_idx = (j / 2) * width + (i & ~1);  // aligned to even

            int y = y_plane[y_idx];
            int u = uv_plane[uv_idx] - 128;
            int v = uv_plane[uv_idx + 1] - 128;

            // BT.601 conversion
            int r = y + 1.402 * v;
            int g = y - 0.344 * u - 0.714 * v;
            int b = y + 1.772 * u;

            rgb[y_idx * 3 + 0] = (r < 0) ? 0 : (r > 255) ? 255 : r;
            rgb[y_idx * 3 + 1] = (g < 0) ? 0 : (g > 255) ? 255 : g;
            rgb[y_idx * 3 + 2] = (b < 0) ? 0 : (b > 255) ? 255 : b;
        }
    }
}

// Letterbox resize: maintain aspect ratio, pad to target size
static void letterbox_resize(const uint8_t* src, int src_w, int src_h,
                             uint8_t* dst, int dst_w, int dst_h) {
    g_scale = std::min((float)dst_w / src_w, (float)dst_h / src_h);
    int inside_w = (int)std::round(src_w * g_scale);
    int inside_h = (int)std::round(src_h * g_scale);
    g_pad_left = (dst_w - inside_w) / 2.0f;
    g_pad_top = (dst_h - inside_h) / 2.0f;

    // First scale to temporary buffer
    std::vector<uint8_t> temp(inside_w * inside_h * 3);
    float inv_scale_x = (float)src_w / inside_w;
    float inv_scale_y = (float)src_h / inside_h;

    for (int y = 0; y < inside_h; y++) {
        for (int x = 0; x < inside_w; x++) {
            int src_x = (int)(x * inv_scale_x);
            int src_y = (int)(y * inv_scale_y);
            src_x = std::min(src_x, src_w - 1);
            src_y = std::min(src_y, src_h - 1);

            int src_idx = (src_y * src_w + src_x) * 3;
            int dst_idx = (y * inside_w + x) * 3;

            temp[dst_idx + 0] = src[src_idx + 0];
            temp[dst_idx + 1] = src[src_idx + 1];
            temp[dst_idx + 2] = src[src_idx + 2];
        }
    }

    // Copy to destination with padding (fill with 114 gray = (0-127.5)/127.5 ≈ -1)
    memset(dst, 114, dst_w * dst_h * 3);

    for (int y = 0; y < inside_h; y++) {
        for (int x = 0; x < inside_w; x++) {
            int dst_idx = ((y + (int)g_pad_top) * dst_w + (x + (int)g_pad_left)) * 3;
            int src_idx = (y * inside_w + x) * 3;
            dst[dst_idx + 0] = temp[src_idx + 0];
            dst[dst_idx + 1] = temp[src_idx + 1];
            dst[dst_idx + 2] = temp[src_idx + 2];
        }
    }

    LOGI("letterbox: scale=%.4f pad_left=%.2f pad_top=%.2f", g_scale, g_pad_left, g_pad_top);
}

// Preprocess: normalize to [-1, 1] range (matching TFLite interleaved format)
static void preprocess_input(const uint8_t* input, float* output, int width, int height) {
    const int total_pixels = width * height;

    // TFLite uses interleaved format: [R0, G0, B0, R1, G1, B1, R2, G2, B2, ...]
    for (int i = 0; i < total_pixels; i++) {
        float r = (float)input[i * 3 + 0];
        float g = (float)input[i * 3 + 1];
        float b = (float)input[i * 3 + 2];

        output[i * 3 + 0] = (r - 127.5f) / 127.5f;
        output[i * 3 + 1] = (g - 127.5f) / 127.5f;
        output[i * 3 + 2] = (b - 127.5f) / 127.5f;
    }
}

int create(char* model_path, char* box_priors_path) {
    // Load box priors first (needed for post-processing)
    if (!load_box_priors(box_priors_path)) {
        LOGE("Failed to load box priors from: %s", box_priors_path);
        return -1;
    }
    LOGI("Box priors loaded successfully");

    // Load MTK Neuron Runtime - try bundled v8 library first (in APK lib dir), then v7, then vendor path
    LOGI("Attempting to load v8 library from APK lib dir");
    handle = dlopen("libneuron_runtime.8.so", RTLD_LAZY);
    if (!handle) {
        LOGI("APK v8 library not found (errno=%d), trying bundled v7 library", errno);
        handle = dlopen("libneuron_runtime.7.so", RTLD_LAZY);
    } else {
        LOGI("Successfully loaded v8 library from APK lib dir");
    }
    if (!handle) {
        LOGI("Bundled v7 not found, trying device v8 at /vendor/lib64/mt8189/libneuron_runtime.8.so");
        handle = dlopen("/vendor/lib64/mt8189/libneuron_runtime.8.so", RTLD_LAZY);
    }
    if (!handle) {
        LOGE("Load neuron_runtime failed: %s, falling back to TFLite", dlerror());
        return -2;  // Return -2 to indicate fallback needed
    }
    LOGI("neuron_runtime loaded successfully");
    fflush(stdout);

    // Load NeuronRuntime functions
    rt_create = (NeuronRuntime_create_t)(load_func(handle, "NeuronRuntime_create"));
    loadNetworkFromFile = (NeuronRuntime_loadNetworkFromFile_t)(load_func(handle, "NeuronRuntime_loadNetworkFromFile"));
    setInput = (NeuronRuntime_setInput_t)(load_func(handle, "NeuronRuntime_setInput"));
    setSingleInput = (NeuronRuntime_setSingleInput_t)(load_func(handle, "NeuronRuntime_setSingleInput"));
    setOutput = (NeuronRuntime_setOutput_t)(load_func(handle, "NeuronRuntime_setOutput"));
    setSingleOutput = (NeuronRuntime_setSingleOutput_t)(load_func(handle, "NeuronRuntime_setSingleOutput"));
    inference = (NeuronRuntime_inference_t)(load_func(handle, "NeuronRuntime_inference"));
    release = (NeuronRuntime_release_t)(load_func(handle, "NeuronRuntime_release"));
    getInputSize = (NeuronRuntime_getInputSize_t)(load_func(handle, "NeuronRuntime_getInputSize"));
    getOutputSize = (NeuronRuntime_getOutputSize_t)(load_func(handle, "NeuronRuntime_getOutputSize"));
    getInputNumber = (NeuronRuntime_getInputNumber_t)(load_func(handle, "NeuronRuntime_getInputNumber"));
    getOutputNumber = (NeuronRuntime_getOutputNumber_t)(load_func(handle, "NeuronRuntime_getOutputNumber"));

    if (!rt_create || !loadNetworkFromFile || !setInput || !setOutput ||
        !inference || !release || !getInputSize || !getOutputSize) {
        LOGE("Failed to load NeuronRuntime functions, falling back to TFLite");
        dlclose(handle);
        handle = nullptr;
        return -2;
    }

    // Setup environment options
    EnvOptions envOptions = {};
    envOptions.deviceKind = kEnvOptHardware;
    envOptions.suppressInputConversion = true;  // Get raw input without conversion
    envOptions.suppressOutputConversion = true;  // Get raw output without conversion
    envOptions.MDLACoreOption = Single;

    // Create runtime
    int ret = rt_create(&envOptions, &runtime);
    if (ret != 0) {
        LOGE("Failed to create NeuronRuntime: %d, falling back to TFLite", ret);
        dlclose(handle);
        handle = nullptr;
        return -2;
    }
    LOGI("NeuronRuntime created successfully");

    // Load model from file
    LOGI("About to load model from: %s", model_path);
    fflush(stdout);
    ret = loadNetworkFromFile(runtime, model_path);
    LOGI("loadNetworkFromFile returned: %d", ret);
    fflush(stdout);
    if (ret != 0) {
        LOGE("Failed to load network from file: %d, falling back to TFLite", ret);
        if (release) release(runtime);
        runtime = nullptr;
        dlclose(handle);
        handle = nullptr;
        return -2;
    }
    LOGI("Face detection model loaded successfully");
    fflush(stdout);

    return 0;
}

void destroy() {
    if (runtime) {
        release(runtime);
        runtime = nullptr;
    }
    if (handle) {
        dlclose(handle);
        handle = nullptr;
    }
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_agenew_libfacedetection_FaceDetectionWrapper_native_1init(
        JNIEnv *env, jobject obj, jstring model_path, jstring box_priors_path) {
    char* model_path_p = nullptr;
    char* box_priors_path_p = nullptr;

    // Get model path
    jclass clsstring = env->FindClass("java/lang/String");
    jstring strencode = env->NewStringUTF("utf-8");
    jmethodID mid = env->GetMethodID(clsstring, "getBytes", "(Ljava/lang/String;)[B");

    jbyteArray barr = (jbyteArray)env->CallObjectMethod(model_path, mid, strencode);
    jsize alen = env->GetArrayLength(barr);
    jbyte* ba = env->GetByteArrayElements(barr, JNI_FALSE);
    if (alen > 0) {
        model_path_p = new char[alen + 1];
        memcpy(model_path_p, ba, alen);
        model_path_p[alen] = 0;
    }
    env->ReleaseByteArrayElements(barr, ba, JNI_ABORT);

    // Get box priors path
    barr = (jbyteArray)env->CallObjectMethod(box_priors_path, mid, strencode);
    alen = env->GetArrayLength(barr);
    ba = env->GetByteArrayElements(barr, JNI_FALSE);
    if (alen > 0) {
        box_priors_path_p = new char[alen + 1];
        memcpy(box_priors_path_p, ba, alen);
        box_priors_path_p[alen] = 0;
    }
    env->ReleaseByteArrayElements(barr, ba, JNI_ABORT);

    int ret = create(model_path_p, box_priors_path_p);
    LOGI("create() returned: %d", ret);

    delete[] model_path_p;
    delete[] box_priors_path_p;

    return ret;
}

extern "C"
JNIEXPORT void JNICALL
Java_com_agenew_libfacedetection_FaceDetectionWrapper_native_1deinit(
        JNIEnv *env, jobject obj) {
    destroy();
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_agenew_libfacedetection_FaceDetectionWrapper_native_1run(
        JNIEnv *env, jobject obj,
        jbyteArray in,
        jint width, jint height,
        jintArray ids,
        jfloatArray scores,
        jfloatArray boxes) {

    if (!runtime) {
        LOGE("Runtime not initialized");
        return -1;
    }

    jboolean inputCopy = JNI_FALSE;
    jbyte* inData = env->GetByteArrayElements(in, &inputCopy);

    jint* ids_out = env->GetIntArrayElements(ids, &inputCopy);
    jfloat* scores_out = env->GetFloatArrayElements(scores, &inputCopy);
    jfloat* boxes_out = env->GetFloatArrayElements(boxes, &inputCopy);

    // Step 1: YUV420SP → RGB
    std::vector<uint8_t> rgb_data(width * height * 3);
    yuv420sp_to_rgb((const uint8_t*)inData, rgb_data.data(), width, height);

    // Step 2: Letterbox resize to 300x300
    std::vector<uint8_t> resized_data(FACE_MODEL_INPUT_WIDTH * FACE_MODEL_INPUT_HEIGHT * 3);
    letterbox_resize(rgb_data.data(), width, height,
                    resized_data.data(), FACE_MODEL_INPUT_WIDTH, FACE_MODEL_INPUT_HEIGHT);

    // Step 3: Preprocess to [-1, 1] range (matching Linux tensor_transform)
    std::vector<float> input_buffer(FACE_MODEL_INPUT_WIDTH * FACE_MODEL_INPUT_HEIGHT * FACE_INPUT_CHANNEL);
    preprocess_input(resized_data.data(), input_buffer.data(),
                    FACE_MODEL_INPUT_WIDTH, FACE_MODEL_INPUT_HEIGHT);

    // Get output info
    size_t output_num = 0;
    getOutputNumber(runtime, &output_num);

    std::vector<size_t> output_sizes(output_num);
    std::vector<std::vector<char>> output_bufs(output_num);
    for (size_t i = 0; i < output_num; i++) {
        getOutputSize(runtime, i, &output_sizes[i]);
        output_bufs[i].resize(output_sizes[i]);
    }

    // Use NON_ION_FD to indicate this is NOT an ION buffer, avoid ION fd validation errors
    BufferAttribute attr = {};
    attr.ionFd = NON_ION_FD;

    // Set input using setSingleInput (direct memory pointer, not handle-based)
    int ret = setSingleInput(runtime, input_buffer.data(), input_buffer.size() * sizeof(float), attr);
    if (ret != 0) {
        LOGE("Failed to set input: %d", ret);
        env->ReleaseByteArrayElements(in, inData, JNI_ABORT);
        env->ReleaseIntArrayElements(ids, ids_out, JNI_ABORT);
        env->ReleaseFloatArrayElements(scores, scores_out, JNI_ABORT);
        env->ReleaseFloatArrayElements(boxes, boxes_out, JNI_ABORT);
        return -1;
    }

    // Set outputs using setOutput with index
    for (size_t i = 0; i < output_num; i++) {
        ret = setOutput(runtime, i, output_bufs[i].data(), output_sizes[i], attr);
        if (ret != 0) {
            LOGE("Failed to set output %zu: %d", i, ret);
            env->ReleaseByteArrayElements(in, inData, JNI_ABORT);
            env->ReleaseIntArrayElements(ids, ids_out, JNI_ABORT);
            env->ReleaseFloatArrayElements(scores, scores_out, JNI_ABORT);
            env->ReleaseFloatArrayElements(boxes, boxes_out, JNI_ABORT);
            return -1;
        }
    }

    // Run inference
    ret = inference(runtime);
    if (ret != 0) {
        LOGE("Inference failed: %d", ret);
        env->ReleaseByteArrayElements(in, inData, JNI_ABORT);
        env->ReleaseIntArrayElements(ids, ids_out, JNI_ABORT);
        env->ReleaseFloatArrayElements(scores, scores_out, JNI_ABORT);
        env->ReleaseFloatArrayElements(boxes, boxes_out, JNI_ABORT);
        return -1;
    }

    // Post-process with the NORMAL (non-swapped) interpretation
    int count = face_post_process(output_bufs[0].data(), output_bufs[1].data(),
                                  ids_out, scores_out, boxes_out,
                                  g_scale, g_pad_left, g_pad_top);

    env->ReleaseByteArrayElements(in, inData, JNI_ABORT);
    env->ReleaseIntArrayElements(ids, ids_out, 0);
    env->ReleaseFloatArrayElements(scores, scores_out, 0);
    env->ReleaseFloatArrayElements(boxes, boxes_out, 0);

    return count;
}