# 这个 CMakeLists.txt 文件用于构建 Android 原生库
# 这个 CMakeLists.txt 实现了一个 Android JNI 库的编译，



# For more information about using CMake with Android Studio, read the documentation: https://d.android.com/studio/projects/add-native-code.html

cmake_minimum_required(VERSION 3.4.1)
project(mtk_yolov5_android_apk_demo)

# 设置 C++ 标准及库
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++")

# ${ANDROID_ABI} 是 CMake 在 Android 构建过程中自动定义的变量，
# 表示当前编译的目标 CPU 架构和 ABI（Application Binary Interface）的名称。
# 它的值会根据你构建的 ABI 类型自动变化，例如：
#   arm64-v8a（64 位 ARM 架构）
#   armeabi-v7a（32 位 ARM 架构）
#   x86（32 位 Intel 架构）
#   x86_64（64 位 Intel 架构）

# 设置库文件搜索路径
link_directories(
        ${CMAKE_SOURCE_DIR}/src/main/jniLibs/${ANDROID_ABI}
)

# 添加头文件搜索路径，使得编译器可以找到 src/main/cpp/rga 目录下的头文件（如 RGA 相关头文件）
include_directories(src/main/cpp/rga)
include_directories(src/main/cpp/include)

add_library(
        mtknp7
        SHARED

    # Provides a relative path to your source file(s).
    src/main/cpp/native-lib.cc
    src/main/cpp/post_process.cc
    src/main/cpp/yolo_image.cc
    src/main/cpp/rknn_api.h
    src/main/cpp/object_tracker/track_link.cc
    src/main/cpp/object_tracker/objects_tracker.cc
    src/main/cpp/object_tracker/objects_update.cc
    src/main/cpp/RuntimeAPI.h
)

set(OpenCV_DIR ${CMAKE_SOURCE_DIR}/src/main/cpp/3rdparty/opencv/OpenCV-android-sdk/sdk/native/jni/abi-${ANDROID_ABI})

#用于查找并加载 外部依赖包（Package） 的配置。
#包通常是 复杂项目（如 OpenCV、Boost 等），可能包含多个库、头文件路径、依赖项和其他 CMake 变量。
find_package(OpenCV REQUIRED)

find_library(log-lib log) # 查找系统库


target_link_libraries( # Specifies the target library.
        mtknp7

        neuron_runtime.7
        base
        c++
        dmabufheap
        cutils
        ${log-lib}
        ${OpenCV_LIBS}  # 链接 OpenCV 库。
        c++_shared  # 关键：添加 libc++_shared

)



