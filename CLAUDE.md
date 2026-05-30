# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build Commands

```bash
# Build entire project (including native libraries via CMake)
cd USBCamera_yolov
./gradlew assembleDebug

# Build specific module
./gradlew :libyolov5 build

# Clean build
./gradlew clean assembleDebug

# Install debug APK to connected device
./gradlew installDebug
```

## Project Architecture

### Core Modules
- **libuvccamera** - USB camera capture library (UVC protocol), provides `UVCCamera`, `USBMonitor` classes
- **libyolov5** - YOLOv5 object detection with RKNN runtime; native C++ code in `src/main/cpp/`, Java wrapper in `src/main/java/`
- **libfacedetection** - Face detection using TensorFlow Lite; `FaceDetectionWrapper.java` and `PoseEstimationWrapper.java`
- **usbCameraCommon** - Shared encoder/muxer utilities for video recording
- **app** - Main application that combines USB camera + face detection + pose estimation

### Data Flow
1. `UVCCamera` captures frame via USB → `IFrameCallback.onFrame()` receives raw YUV
2. Frame passed to `FaceDetectionWrapper` (TensorFlow Lite) or `NativeEntry` (RKNN/YOLOv5)
3. Results returned as `InferenceResult` objects with bounding boxes and keypoints

### Native Libraries
- **libyolov5**: Links against `neuron_runtime.7`, OpenCV, RGA; sources in `src/main/cpp/`
- **libfacedetection**: Minimal CMake (TensorFlow Lite loaded via Java API instead of JNI)
- **libuvccamera**: Contains libjpeg-turbo, libuvc, libusb for USB protocol handling

## Key Files
- `app/src/main/java/com/agenew/usbcamera/MainActivity.java` - Main entry point
- `libyolov5/src/main/cpp/native-lib.cc` - YOLOv5 RKNN inference entry
- `libuvccamera/src/main/java/com/agenew/usb/UVCCamera.java` - Camera API