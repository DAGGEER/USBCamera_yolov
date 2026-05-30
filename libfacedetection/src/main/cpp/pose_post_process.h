#pragma once

int pose_post_process(float* heatmap, float* offset,
                      float* keypoints_out,
                      float scale, float pad_left, float pad_top);
