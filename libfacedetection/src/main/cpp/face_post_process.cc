#include "face_post_process.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <android/log.h>

#define LOG_TAG "FacePostProcess"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, ##__VA_ARGS__);

float face_box_priors[4][FACE_DETECTION_MAX];

bool load_box_priors(const char* file_path) {
    FILE* fp = fopen(file_path, "r");
    if (!fp) {
        LOGI("Failed to open box priors file: %s", file_path);
        return false;
    }

    static char line[35000];
    int line_num = 0;

    while (fgets(line, sizeof(line), fp) && line_num < 4) {
        int col = 0;
        char* token = strtok(line, " \t\n");
        while (token && col < FACE_DETECTION_MAX) {
            face_box_priors[line_num][col] = atof(token);
            col++;
            token = strtok(NULL, " \t\n");
        }
        LOGI("Box priors line %d: loaded %d values", line_num, col);
        line_num++;
    }

    fclose(fp);
    LOGI("Box priors loaded: %d lines", line_num);
    return line_num > 0;
}

static float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

int face_post_process(
    char* grid0_buf,
    char* grid1_buf,
    int* ids,
    float* scores,
    float* boxes,
    float scale,
    float pad_left,
    float pad_top) {

    float* boxes_out = (float*)grid0_buf;
    float* detections = (float*)grid1_buf;

    // First pass: collect all candidates above threshold
    float candidates_x[FACE_DETECTION_MAX];
    float candidates_y[FACE_DETECTION_MAX];
    float candidates_w[FACE_DETECTION_MAX];
    float candidates_h[FACE_DETECTION_MAX];
    float candidates_score[FACE_DETECTION_MAX];
    int candidates_count = 0;

    LOGI("face_post_process: scale=%.4f pad_left=%.2f pad_top=%.2f",
         scale, pad_left, pad_top);

    for (int d = 0; d < FACE_DETECTION_MAX; d++) {
        float y_prior = face_box_priors[0][d];
        float x_prior = face_box_priors[1][d];
        float h_prior = face_box_priors[2][d];
        float w_prior = face_box_priors[3][d];

        float ycenter = boxes_out[d * 4 + 0] / FACE_Y_SCALE * h_prior + y_prior;
        float xcenter = boxes_out[d * 4 + 1] / FACE_X_SCALE * w_prior + x_prior;
        float h = expf(boxes_out[d * 4 + 2] / FACE_H_SCALE) * h_prior;
        float w = expf(boxes_out[d * 4 + 3] / FACE_W_SCALE) * w_prior;

        float ymin = ycenter - h * 0.5f;
        float xmin = xcenter - w * 0.5f;
        float ymax = ycenter + h * 0.5f;
        float xmax = xcenter + w * 0.5f;

        // Clamp to [0, 1]
        ymin = fmaxf(0.0f, fminf(ymin, 1.0f));
        xmin = fmaxf(0.0f, fminf(xmin, 1.0f));
        ymax = fmaxf(0.0f, fminf(ymax, 1.0f));
        xmax = fmaxf(0.0f, fminf(xmax, 1.0f));

        // Score from face class (index 1) - using softmax
        float raw_score = detections[d * 2 + 1];
        float raw_score_bg = detections[d * 2 + 0];
        float exp_bg = expf(raw_score_bg);
        float exp_face = expf(raw_score);
        float score = exp_face / (exp_bg + exp_face);

        if (score < FACE_THRESHOLD_SCORE) {
            continue;
        }

        // Convert from [0,1] normalized (300x300 letterbox) to pixel coords
        float box_x = xmin * FACE_MODEL_INPUT_WIDTH;
        float box_y = ymin * FACE_MODEL_INPUT_HEIGHT;
        float box_w = (xmax - xmin) * FACE_MODEL_INPUT_WIDTH;
        float box_h = (ymax - ymin) * FACE_MODEL_INPUT_HEIGHT;

        // Apply letterbox inverse: subtract pad, divide by scale
        box_x = (box_x - pad_left) / scale;
        box_y = (box_y - pad_top) / scale;
        box_w = box_w / scale;
        box_h = box_h / scale;

        candidates_x[candidates_count] = box_x;
        candidates_y[candidates_count] = box_y;
        candidates_w[candidates_count] = box_w;
        candidates_h[candidates_count] = box_h;
        candidates_score[candidates_count] = score;
        candidates_count++;
    }

    // NMS - sort by score descending and remove overlapping boxes
    int kept_count = 0;
    bool suppressed[FACE_DETECTION_MAX] = {0};

    // Log first few candidates before NMS
    for (int i = 0; i < candidates_count && i < 5; i++) {
        LOGI("CAND[%d] score=%.4f box=(%.1f,%.1f,%.1f,%.1f)",
             i, candidates_score[i],
             candidates_x[i], candidates_y[i],
             candidates_w[i], candidates_h[i]);
    }

    // Sort candidates by score descending (bubble sort)
    for (int i = 0; i < candidates_count; i++) {
        for (int j = i + 1; j < candidates_count; j++) {
            if (candidates_score[j] > candidates_score[i]) {
                // Swap all fields
                float tmp = candidates_score[i];
                candidates_score[i] = candidates_score[j];
                candidates_score[j] = tmp;

                tmp = candidates_x[i];
                candidates_x[i] = candidates_x[j];
                candidates_x[j] = tmp;

                tmp = candidates_y[i];
                candidates_y[i] = candidates_y[j];
                candidates_y[j] = tmp;

                tmp = candidates_w[i];
                candidates_w[i] = candidates_w[j];
                candidates_w[j] = tmp;

                tmp = candidates_h[i];
                candidates_h[i] = candidates_h[j];
                candidates_h[j] = tmp;
            }
        }
    }

    // NMS: suppress boxes that overlap OR are close to higher-scoring boxes
    // Use larger suppression radius for face detection since face parts cluster together
    float suppression_radius = 50.0f;  // pixels - boxes within this distance will suppress each other

    for (int i = 0; i < candidates_count; i++) {
        if (suppressed[i]) continue;

        for (int j = i + 1; j < candidates_count; j++) {
            if (suppressed[j]) continue;

            // Calculate IoU
            float x1 = candidates_x[i];
            float y1 = candidates_y[i];
            float w1 = candidates_w[i];
            float h1 = candidates_h[i];
            float x2 = candidates_x[j];
            float y2 = candidates_y[j];
            float w2 = candidates_w[j];
            float h2 = candidates_h[j];

            float left = fmaxf(x1, x2);
            float top = fmaxf(y1, y2);
            float right = fminf(x1 + w1, x2 + w2);
            float bottom = fminf(y1 + h1, y2 + h2);

            float inter_w = right - left;
            float inter_h = bottom - top;

            float iou = 0.0f;
            if (inter_w > 0 && inter_h > 0) {
                float inter_area = inter_w * inter_h;
                float union_area = w1 * h1 + w2 * h2 - inter_area;
                iou = inter_area / union_area;
            }

            // Calculate center distance
            float cx1 = x1 + w1 * 0.5f;
            float cy1 = y1 + h1 * 0.5f;
            float cx2 = x2 + w2 * 0.5f;
            float cy2 = y2 + h2 * 0.5f;
            float dx = cx1 - cx2;
            float dy = cy1 - cy2;
            float center_dist = sqrtf(dx * dx + dy * dy);

            // Average box size as reference
            float avg_size = (sqrtf(w1 * h1) + sqrtf(w2 * h2)) * 0.5f;
            float dist_threshold = fmaxf(avg_size * 0.8f, suppression_radius);

            // Suppress if boxes overlap significantly OR centers are close
            if (iou > 0.3f || center_dist < dist_threshold) {
                suppressed[j] = 1;
            }
        }
    }

    // Collect final results
    int count = 0;
    for (int i = 0; i < candidates_count; i++) {
        if (suppressed[i]) continue;
        if (count >= FACE_DETECTION_MAX) break;

        ids[count] = 1;
        scores[count] = candidates_score[i];
        boxes[count * 4 + 0] = candidates_x[i];
        boxes[count * 4 + 1] = candidates_y[i];
        boxes[count * 4 + 2] = candidates_w[i];
        boxes[count * 4 + 3] = candidates_h[i];
        count++;
    }

    // Log first few final results after NMS
    for (int i = 0; i < count && i < 5; i++) {
        LOGI("FINAL[%d] score=%.4f box=(%.1f,%.1f,%.1f,%.1f)",
             i, scores[i],
             boxes[i * 4 + 0], boxes[i * 4 + 1],
             boxes[i * 4 + 2], boxes[i * 4 + 3]);
    }

    LOGI("face_post_process: candidates=%d, after NMS(distance+IoU): %d", candidates_count, count);
    return count;
}