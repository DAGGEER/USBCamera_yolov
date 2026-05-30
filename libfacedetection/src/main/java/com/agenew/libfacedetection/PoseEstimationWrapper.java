package com.agenew.libfacedetection;

import android.content.Context;
import android.graphics.RectF;
import android.util.Log;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.nnapi.NnApiDelegate;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Arrays;

/**
 * Pose estimation wrapper using PoseNet model.
 * Supports both DLA (neuron_runtime) and TFLite backends.
 * DLA is preferred, TFLite is fallback.
 */
public class PoseEstimationWrapper {
    private static final String TAG = "PoseEstimationWrapper";

    // Model parameters
    private static final int MODEL_INPUT_WIDTH = 257;
    private static final int MODEL_INPUT_HEIGHT = 257;
    private static final int HEATMAP_WIDTH = 9;
    private static final int HEATMAP_HEIGHT = 9;
    private static final int NUM_KEYPOINTS = 17;
    private static final float CONF_THRESHOLD = 0.5f;

    // Keypoint names (COCO format)
    private static final String[] KEYPOINT_NAMES = {
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle"
    };

    // Skeleton connections for drawing
    public static final int[][] SKELETON_CONNECTIONS = {
        {0, 1}, {0, 2}, {1, 3}, {2, 4},     // face: nose-eye-ear
        {5, 6},                             // shoulders
        {5, 7}, {7, 9},                     // left arm
        {6, 8}, {8, 10},                    // right arm
        {5, 11}, {6, 12},                   // shoulders to hips
        {11, 12},                           // hip connection
        {11, 13}, {13, 15},                 // left leg
        {12, 14}, {14, 16}                  // right leg
    };

    private String fileDirPath;
    private Interpreter tflite;
    private String dlaModelPath;
    private String tfliteModelPath;

    // Letterbox parameters for coordinate mapping
    private float padLeft;
    private float padTop;
    private float scale;

    // Output buffers
    private float[][][][] outputHeatmaps;
    private float[][][][] outputOffsets;

    // Native DLA inference
    private boolean useDla = false;

    // TFLite failure flag
    private boolean tfliteFailed = false;

    public static native int native_init(String model_path);
    public static native void native_deinit();
    public static native int native_run(byte[] in, int width, int height, float[] keypoints);

    static {
        try {
            System.loadLibrary("mtknp7_pose");
        } catch (UnsatisfiedLinkError e) {
            Log.e(TAG, "Failed to load pose native library: " + e.getMessage());
        }
    }

    public static class Keypoint {
        private final String name;
        private final float x;
        private final float y;
        private final float confidence;

        public Keypoint(String name, float x, float y, float confidence) {
            this.name = name;
            this.x = x;
            this.y = y;
            this.confidence = confidence;
        }

        public String getName() { return name; }
        public float getX() { return x; }
        public float getY() { return y; }
        public float getConfidence() { return confidence; }
    }

    public static class PoseResult {
        private final Keypoint[] keypoints;
        private final float score;

        public PoseResult(Keypoint[] keypoints, float score) {
            this.keypoints = keypoints;
            this.score = score;
        }

        public Keypoint[] getKeypoints() { return keypoints; }
        public float getScore() { return score; }
    }

    public PoseEstimationWrapper(String modelName, Context context) throws Exception {
        Log.d(TAG, "PoseEstimationWrapper: starting init...");
        initModel(modelName, context);
        Log.d(TAG, "PoseEstimationWrapper: init completed, useDla=" + useDla);
    }

    private void initModel(String modelName, Context context) throws Exception {
        fileDirPath = context.getCacheDir().getAbsolutePath();

        // DLA model (converted from TFLite using ncc-tflite --arch=mdla5.0)
        dlaModelPath = fileDirPath + "/posenet_mdla50.dla";

        // Extract TFLite model
        createFile(modelName, R.raw.posenet_model, context);
        tfliteModelPath = fileDirPath + "/" + modelName;

        // Extract DLA model
        createFile("posenet_mdla50.dla", R.raw.posenet_mdla50, context);

        Log.d(TAG, "dlaModelPath=" + dlaModelPath + ", exists=" + new File(dlaModelPath).exists());
        Log.d(TAG, "tfliteModelPath=" + tfliteModelPath);

        // Use DLA mode if available
        useDla = initDla();
        if (useDla) {
            Log.d(TAG, "Using DLA mode for pose estimation");
        } else {
            Log.d(TAG, "DLA not available, using TFLite fallback");
            initTflite();
        }
    }

    private void initTflite() throws Exception {
        File modelFile = new File(tfliteModelPath);
        Log.d(TAG, "tfliteModel.exists=" + modelFile.exists() + ", size=" + modelFile.length());

        // Initialize TensorFlow Lite interpreter
        Interpreter.Options options = new Interpreter.Options();

        NnApiDelegate nnApiDelegate = null;
        try {
            nnApiDelegate = new NnApiDelegate();
            options.addDelegate(nnApiDelegate);
            Log.d(TAG, "NNAPI delegate enabled");
        } catch (Exception e) {
            Log.w(TAG, "NNAPI delegate not available, using CPU: " + e.getMessage());
        }

        options.setNumThreads(4);

        try {
            tflite = new Interpreter(loadModelFile(tfliteModelPath), options);
            Log.d(TAG, "TensorFlow Lite interpreter initialized");
        } catch (Exception e) {
            Log.e(TAG, "TFLite initialization also failed: " + e.getMessage());
            tfliteFailed = true;
            throw e;
        }

        // Allocate output buffers
        outputHeatmaps = new float[1][HEATMAP_HEIGHT][HEATMAP_WIDTH][NUM_KEYPOINTS];
        outputOffsets = new float[1][HEATMAP_HEIGHT][HEATMAP_WIDTH][NUM_KEYPOINTS * 2];
    }

    private MappedByteBuffer loadModelFile(String modelPath) throws IOException {
        FileInputStream fis = new FileInputStream(modelPath);
        FileChannel fileChannel = fis.getChannel();
        long startOffset = fileChannel.position();
        long declaredLength = fileChannel.size();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }

    private boolean initDla() {
        File dlaFile = new File(dlaModelPath);
        Log.d(TAG, "initDla: checking " + dlaModelPath + ", exists=" + dlaFile.exists());
        if (!dlaFile.exists()) {
            Log.w(TAG, "DLA model file not found: " + dlaModelPath);
            return false;
        }
        int ret = native_init(dlaModelPath);
        Log.d(TAG, "native_init returned: " + ret);
        if (ret == 0) {
            Log.d(TAG, "DLA runtime initialized successfully");
            return true;
        } else {
            Log.w(TAG, "DLA initialization failed with code: " + ret);
            return false;
        }
    }

    private void createFile(String fileName, int id, Context context) {
        String filePath = fileDirPath + "/" + fileName;
        try {
            File dir = new File(fileDirPath);
            if (!dir.exists()) {
                dir.mkdirs();
            }
            File file = new File(filePath);
            if (!file.exists()) {
                InputStream ins = context.getResources().openRawResource(id);
                java.io.FileOutputStream fos = new java.io.FileOutputStream(file);
                byte[] buffer = new byte[8192];
                int count;
                while ((count = ins.read(buffer)) > 0) {
                    fos.write(buffer, 0, count);
                }
                fos.close();
                ins.close();
                Log.d(TAG, "Created " + filePath);
            }
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    public void destroy() {
        if (useDla) {
            native_deinit();
        } else if (tflite != null) {
            tflite.close();
            tflite = null;
        }
    }

    /**
     * Run pose estimation inference.
     * @param inData YUV420SP image data
     * @param width image width
     * @param height image height
     * @return ArrayList of PoseResult
     */
    public ArrayList<PoseResult> runModel(byte[] inData, int width, int height) {
        Log.d(TAG, "runModel: useDla=" + useDla + ", tflite=" + (tflite != null));
        if (useDla) {
            return runModelDla(inData, width, height);
        } else {
            return runModelTflite(inData, width, height);
        }
    }

    private ArrayList<PoseResult> runModelDla(byte[] inData, int width, int height) {
        float[] keypoints = new float[NUM_KEYPOINTS * 3];
        int count = native_run(inData, width, height, keypoints);

        ArrayList<PoseResult> poses = new ArrayList<>();
        if (count > 0) {
            Keypoint[] kps = new Keypoint[NUM_KEYPOINTS];
            float totalScore = 0;
            int validCount = 0;
            for (int i = 0; i < NUM_KEYPOINTS; i++) {
                float x = keypoints[i * 3 + 0];
                float y = keypoints[i * 3 + 1];
                float conf = keypoints[i * 3 + 2];
                if (conf > 0) {
                    kps[i] = new Keypoint(KEYPOINT_NAMES[i], x, y, conf);
                    totalScore += conf;
                    validCount++;
                } else {
                    kps[i] = new Keypoint(KEYPOINT_NAMES[i], 0, 0, 0);
                }
            }
            if (validCount > 0) {
                poses.add(new PoseResult(kps, totalScore / validCount));
            }
        }
        return poses;
    }

    private ArrayList<PoseResult> runModelTflite(byte[] inData, int width, int height) {
        if (tflite == null) {
            Log.e(TAG, "runModel called but tflite is null");
            return new ArrayList<>();
        }
        Log.d(TAG, "runModel TFLite: starting inference...");

        // Preprocess: YUV420SP to RGB
        byte[] rgbData = yuv420spToRgb(inData, width, height);

        // Preprocess: Letterbox resize to 257x257
        byte[] resizedData = letterboxResize(rgbData, width, height, MODEL_INPUT_WIDTH, MODEL_INPUT_HEIGHT);

        // Preprocess: normalize to [-1, 1]
        ByteBuffer inputBuffer = ByteBuffer.allocateDirect(1 * MODEL_INPUT_HEIGHT * MODEL_INPUT_WIDTH * 3 * 4);
        inputBuffer.order(ByteOrder.nativeOrder());
        for (int i = 0; i < MODEL_INPUT_HEIGHT * MODEL_INPUT_WIDTH * 3; i += 3) {
            float r = (float)(resizedData[i] & 0xFF);
            float g = (float)(resizedData[i + 1] & 0xFF);
            float b = (float)(resizedData[i + 2] & 0xFF);

            inputBuffer.putFloat((r - 127.5f) / 127.5f);
            inputBuffer.putFloat((g - 127.5f) / 127.5f);
            inputBuffer.putFloat((b - 127.5f) / 127.5f);
        }
        inputBuffer.rewind();

        // Run inference
        Object[] inputs = {inputBuffer};
        java.util.Map<Integer, Object> outputs = new java.util.HashMap<>();
        outputs.put(0, outputHeatmaps);
        outputs.put(1, outputOffsets);

        tflite.runForMultipleInputsOutputs(inputs, outputs);
        Log.d(TAG, "runModel TFLite: inference completed");

        // Extract keypoints
        ArrayList<PoseResult> poses = extractKeypoints(width, height);

        Log.d(TAG, "Found " + poses.size() + " poses");
        return poses;
    }

    private ArrayList<PoseResult> extractKeypoints(int videoWidth, int videoHeight) {
        ArrayList<PoseResult> poses = new ArrayList<>();

        Keypoint[] keypoints = new Keypoint[NUM_KEYPOINTS];
        float totalScore = 0;
        int validCount = 0;

        for (int index = 0; index < NUM_KEYPOINTS; index++) {
            float maxVal = 0;
            int maxY = 0, maxX = 0;

            // Find max value in heatmap
            for (int y = 0; y < HEATMAP_HEIGHT; y++) {
                for (int x = 0; x < HEATMAP_WIDTH; x++) {
                    float val = sigmoid(outputHeatmaps[0][y][x][index]);
                    if (val > maxVal) {
                        maxVal = val;
                        maxY = y;
                        maxX = x;
                    }
                }
            }

            if (maxVal < CONF_THRESHOLD) {
                keypoints[index] = new Keypoint(KEYPOINT_NAMES[index], 0, 0, 0);
                continue;
            }

            // Get offset
            float offsetY = outputOffsets[0][maxY][maxX][index];
            float offsetX = outputOffsets[0][maxY][maxX][index + NUM_KEYPOINTS];

            // Calculate position in model coordinates (257x257 with letterbox padding)
            float posX = (maxX / (float)(HEATMAP_WIDTH - 1)) * MODEL_INPUT_WIDTH + offsetX;
            float posY = (maxY / (float)(HEATMAP_HEIGHT - 1)) * MODEL_INPUT_HEIGHT + offsetY;

            // Remove letterbox padding and map to original video coordinates
            posX = (posX - padLeft) / scale;
            posY = (posY - padTop) / scale;

            // Clamp to video bounds
            posX = Math.max(0, Math.min(posX, videoWidth - 1));
            posY = Math.max(0, Math.min(posY, videoHeight - 1));

            keypoints[index] = new Keypoint(KEYPOINT_NAMES[index], posX, posY, maxVal);
            totalScore += maxVal;
            validCount++;
        }

        if (validCount > 0) {
            float avgScore = totalScore / validCount;
            poses.add(new PoseResult(keypoints, avgScore));
        }

        return poses;
    }

    private byte[] yuv420spToRgb(byte[] yuv, int width, int height) {
        byte[] rgb = new byte[width * height * 3];
        int yIdx = 0;
        int rgbIdx = 0;

        for (int j = 0; j < height; j++) {
            for (int i = 0; i < width; i++) {
                int y = yuv[yIdx] & 0xFF;
                int uvIdx = (j / 2) * width + (i & ~1);
                int u = yuv[uvIdx] & 0xFF;
                int v = yuv[uvIdx + 1] & 0xFF;

                int r = (int)(y + 1.402 * (v - 128));
                int g = (int)(y - 0.344 * (u - 128) - 0.714 * (v - 128));
                int b = (int)(y + 1.772 * (u - 128));

                rgb[rgbIdx++] = (byte)Math.max(0, Math.min(255, r));
                rgb[rgbIdx++] = (byte)Math.max(0, Math.min(255, g));
                rgb[rgbIdx++] = (byte)Math.max(0, Math.min(255, b));
                yIdx++;
            }
        }
        return rgb;
    }

    private byte[] letterboxResize(byte[] src, int srcW, int srcH, int dstW, int dstH) {
        byte[] dst = new byte[dstW * dstH * 3];

        scale = Math.min((float)dstW / srcW, (float)dstH / srcH);
        int insideW = (int)Math.round(srcW * scale);
        int insideH = (int)Math.round(srcH * scale);
        padLeft = (dstW - insideW) / 2.0f;
        padTop = (dstH - insideH) / 2.0f;

        byte[] temp = new byte[insideW * insideH * 3];
        float invScaleX = (float)srcW / insideW;
        float invScaleY = (float)srcH / insideH;

        for (int y = 0; y < insideH; y++) {
            for (int x = 0; x < insideW; x++) {
                int srcX = Math.min((int)(x * invScaleX), srcW - 1);
                int srcY = Math.min((int)(y * invScaleY), srcH - 1);

                int srcIdx = (srcY * srcW + srcX) * 3;
                int dstIdx = (y * insideW + x) * 3;

                temp[dstIdx] = src[srcIdx];
                temp[dstIdx + 1] = src[srcIdx + 1];
                temp[dstIdx + 2] = src[srcIdx + 2];
            }
        }

        Arrays.fill(dst, (byte)114);
        for (int y = 0; y < insideH; y++) {
            for (int x = 0; x < insideW; x++) {
                int dstIdx = ((y + (int)padTop) * dstW + (x + (int)padLeft)) * 3;
                int srcIdx = (y * insideW + x) * 3;
                dst[dstIdx] = temp[srcIdx];
                dst[dstIdx + 1] = temp[srcIdx + 1];
                dst[dstIdx + 2] = temp[srcIdx + 2];
            }
        }

        return dst;
    }

    private float sigmoid(float x) {
        return (float)(1.0 / (1.0 + Math.exp(-x)));
    }

    public int getModelInputWidth() { return MODEL_INPUT_WIDTH; }
    public int getModelInputHeight() { return MODEL_INPUT_HEIGHT; }
    public float getScale() { return scale; }
    public float getPadLeft() { return padLeft; }
    public float getPadTop() { return padTop; }
}