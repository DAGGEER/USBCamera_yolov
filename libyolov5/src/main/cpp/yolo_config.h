//
// Created by youjianhao on 2025/6/12.
//

#ifndef MONITOR_YOLOV5_YOLO_CONFIG_H
#define MONITOR_YOLOV5_YOLO_CONFIG_H

struct YoloConfig {

    int obj_class_num;
    int input_size;

    float input_scale;
    int input_zero_point;

    float output_scale[3];
    int output_zero_point[3];

    int prob_box_size;
    float nms_thresh;
    float box_thresh;

    int preview_width;
    int preview_height;
};

// 声明全局变量
extern YoloConfig g_config;

#endif //MONITOR_YOLOV5_YOLO_CONFIG_H
