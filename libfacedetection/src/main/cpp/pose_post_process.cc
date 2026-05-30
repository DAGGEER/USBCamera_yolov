#include <cmath>
#include <android/log.h>

#define LOG_TAG "PosePostProcess"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, ##__VA_ARGS__);
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, ##__VA_ARGS__);

#define POSE_HEATMAP_WIDTH  9
#define POSE_HEATMAP_HEIGHT 9
#define POSE_NUM_KEYPOINTS  17
#define CONF_THRESHOLD 0.5f

// COCO keypoint names
static const char* KEYPOINT_NAMES[] = {
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
};

static float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

int pose_post_process(float* heatmap, float* offset,
                      float* keypoints_out,
                      float scale, float pad_left, float pad_top) {
    int count = 0;

    LOGI("pose_post_process: scale=%.4f pad_left=%.2f pad_top=%.2f",
         scale, pad_left, pad_top);

    for (int k = 0; k < POSE_NUM_KEYPOINTS; k++) {
        float max_val = 0;
        int max_y = 0, max_x = 0;

        // Find max location in heatmap for this keypoint
        // heatmap layout: [y][x][k] = flatten as y * WIDTH * KEYPOINTS + x * KEYPOINTS + k
        for (int y = 0; y < POSE_HEATMAP_HEIGHT; y++) {
            for (int x = 0; x < POSE_HEATMAP_WIDTH; x++) {
                float val = sigmoid(heatmap[y * POSE_HEATMAP_WIDTH * POSE_NUM_KEYPOINTS + x * POSE_NUM_KEYPOINTS + k]);
                if (val > max_val) {
                    max_val = val;
                    max_y = y;
                    max_x = x;
                }
            }
        }

        if (max_val < CONF_THRESHOLD) {
            // Invalid keypoint, set to 0
            keypoints_out[k * 3 + 0] = 0;
            keypoints_out[k * 3 + 1] = 0;
            keypoints_out[k * 3 + 2] = 0;
            continue;
        }

        // Get offset at max location
        // offsets shape: [9][9][34] = [y][x][k] or [y][x][k+17]
        // offsetY at [y][x][k], offsetX at [y][x][k+17]
        int base = max_y * POSE_HEATMAP_WIDTH * POSE_NUM_KEYPOINTS * 2 + max_x * POSE_NUM_KEYPOINTS * 2;
        float offset_y = offset[base + k];
        float offset_x = offset[base + k + POSE_NUM_KEYPOINTS];

        // Calculate position in model coordinates (257x257)
        // stride = model_size / (heatmap_size - 1) = 257 / 8 = 32.125
        // maxX ranges 0-8, mapping to 0-257
        float stride_x = 257.0f / (POSE_HEATMAP_WIDTH - 1);
        float stride_y = 257.0f / (POSE_HEATMAP_HEIGHT - 1);
        float pos_x = max_x * stride_x + offset_x;
        float pos_y = max_y * stride_y + offset_y;

        LOGI("kp[%d] max(%d,%d) stride(%.2f,%.2f) offset(%.2f,%.2f) -> model(%.2f,%.2f)",
             k, max_x, max_y, stride_x, stride_y, offset_x, offset_y, pos_x, pos_y);

        // Remove letterbox padding and map to original video coordinates
        // Using letterbox inverse: (pos - pad) / scale
        pos_x = (pos_x - pad_left) / scale;
        pos_y = (pos_y - pad_top) / scale;

        // Clamp to video bounds
        pos_x = fmaxf(0, fminf(pos_x, 640.0f));
        pos_y = fmaxf(0, fminf(pos_y, 480.0f));

        LOGI("kp[%d] final video(%.2f,%.2f) conf=%.4f", k, pos_x, pos_y, max_val);

        keypoints_out[k * 3 + 0] = pos_x;
        keypoints_out[k * 3 + 1] = pos_y;
        keypoints_out[k * 3 + 2] = max_val;

        count++;
    }

    return count;
}