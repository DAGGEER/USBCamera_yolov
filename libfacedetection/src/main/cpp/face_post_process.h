#ifndef FACE_POST_PROCESS_H
#define FACE_POST_PROCESS_H

#ifdef __cplusplus
extern "C" {
#endif

#define FACE_MODEL_INPUT_WIDTH  300
#define FACE_MODEL_INPUT_HEIGHT 300
#define FACE_DETECTION_MAX      1917
#define FACE_BOX_SIZE           4
#define FACE_LABEL_SIZE         2

#define FACE_THRESHOLD_SCORE 0.7f
#define FACE_THRESHOLD_IOU   0.4f

#define FACE_Y_SCALE  10.0f
#define FACE_X_SCALE  10.0f
#define FACE_H_SCALE  5.0f
#define FACE_W_SCALE  5.0f

// Box priors data - 4 rows, 1917 columns
extern float face_box_priors[4][FACE_DETECTION_MAX];

// Load box priors from file (returns true on success)
bool load_box_priors(const char* file_path);

// Post-process face detection output
// Returns number of detected faces
int face_post_process(
    char* grid0_buf,   // boxes: [4, 1, 1917, 1] float32
    char* grid1_buf,   // labels: [2, 1917, 1, 1] float32
    int* ids,          // output: class ids
    float* scores,      // output: confidence scores
    float* boxes,       // output: [x, y, width, height] * count
    float scale,        // letterbox scale factor
    float pad_left,    // letterbox left pad
    float pad_top      // letterbox top pad
);

#ifdef __cplusplus
}
#endif

#endif // FACE_POST_PROCESS_H