cmake_minimum_required(VERSION 3.4.1)
project(mtk_facedetection)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++")

# Set library path for neuron_runtime
link_directories(
        ${CMAKE_SOURCE_DIR}/src/main/jniLibs/${ANDROID_ABI}
)

# Add include directories
include_directories(src/main/cpp)
include_directories(src/main/cpp/rga)

add_library(
        mtknp7_fd
        SHARED

    src/main/cpp/native-lib.cc
    src/main/cpp/face_post_process.cc
    src/main/cpp/RuntimeAPI.h
)

add_library(
        mtknp7_pose
        SHARED

    src/main/cpp/native-lib-pose.cc
    src/main/cpp/pose_post_process.cc
    src/main/cpp/RuntimeAPI.h
)

find_library(log-lib log)

# Note: Face and Pose use dlopen to load neuron_runtime.8.so at runtime
# Only YOLOv5 uses neuron_runtime.7 for RKNN

target_link_libraries(
        mtknp7_fd
        dl
        ${log-lib}
        c++_shared
)

target_link_libraries(
        mtknp7_pose
        dl
        ${log-lib}
        c++_shared
)