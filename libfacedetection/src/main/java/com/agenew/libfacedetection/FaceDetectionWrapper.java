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
 * Face detection wrapper using MobileNet-SSD based model.
 * Supports both DLA (neuron_runtime) and TFLite backends.
 * DLA is preferred, TFLite is fallback.
 */
public class FaceDetectionWrapper {
    private static final String TAG = "FaceDetectionWrapper";

    // Model parameters
    private static final int MODEL_INPUT_WIDTH = 300;
    private static final int MODEL_INPUT_HEIGHT = 300;
    private static final int DETECTION_MAX = 1917;
    private static final float THRESHOLD_SCORE = 0.5f;
    private static final float THRESHOLD_IOU = 0.5f;

    // Scale factors for SSD decoding
    private static final float Y_SCALE = 10.0f;
    private static final float X_SCALE = 10.0f;
    private static final float H_SCALE = 5.0f;
    private static final float W_SCALE = 5.0f;

    private String[] labels;
    private ArrayList<float[]> boxPriors;
    private String fileDirPath;
    private Interpreter tflite;
    private String dlaModelPath;
    private String tfliteModelPath;
    private String boxPriorsPath;

    // Output buffers - TFLite model outputs
    private float[][][][] outputBoxes;
    private float[][][] outputDetections;

    // Native DLA inference
    private boolean useDla = false;

    // Letterbox parameters
    private float padLeft;
    private float padTop;
    private float scale;

    // TFLite failure flag
    private boolean tfliteFailed = false;

    public static native int native_init(String model_path, String box_priors_path);
    public static native void native_deinit();
    public static native int native_run(byte[] in, int width, int height, int[] ids, float[] scores, float[] boxes);

    static {
        try {
            System.loadLibrary("mtknp7_fd");
        } catch (UnsatisfiedLinkError e) {
            Log.e(TAG, "Failed to load native library: " + e.getMessage());
        }
    }

    public static class Recognition {
        private final int classId;
        private final float confidence;
        private final RectF location;

        public Recognition(int classId, float confidence, RectF location) {
            this.classId = classId;
            this.confidence = confidence;
            this.location = location;
        }

        public int getClassId() { return classId; }
        public float getConfidence() { return confidence; }
        public RectF getLocation() { return location; }
    }

    public FaceDetectionWrapper(String modelName, Context context) throws Exception {
        Log.d(TAG, "FaceDetectionWrapper: starting init...");
        initModel(modelName, context);
        Log.d(TAG, "FaceDetectionWrapper: init completed successfully");
    }

    public String[] getLabels() {
        return labels;
    }

    private void initModel(String modelName, Context context) throws Exception {
        fileDirPath = context.getCacheDir().getAbsolutePath();

        // Extract DLA model (mdla5.0 compiled without quantization - float32 output)
        createFile("detect_face.dla", R.raw.detect_face_mdla50_float, context);
        dlaModelPath = fileDirPath + "/detect_face.dla";

        // Extract TFLite model as fallback
        createFile(modelName, R.raw.detect_face, context);
        tfliteModelPath = fileDirPath + "/" + modelName;

        // Extract box priors
        createFile("box_priors.txt", R.raw.box_priors, context);
        boxPriorsPath = fileDirPath + "/box_priors.txt";

        Log.d(TAG, "dlaModelPath=" + dlaModelPath);
        Log.d(TAG, "tfliteModelPath=" + tfliteModelPath);
        Log.d(TAG, "boxPriorsPath=" + boxPriorsPath);

        labels = new String[2];
        labels[0] = "???\n";
        labels[1] = "face\n";

        // Load box priors
        loadBoxPriors(boxPriorsPath);

        // Try DLA first (v8 library from APK lib dir)
        int ret = native_init(dlaModelPath, boxPriorsPath);
        if (ret == 0) {
            useDla = true;
            Log.d(TAG, "DLA initialization successful (v8 from APK)");
            // Also init TFLite as fallback in case DLA runtime fails later
            try {
                initTflite();
                Log.d(TAG, "TFLite pre-initialized as fallback for DLA runtime failures");
            } catch (Exception e) {
                Log.w(TAG, "TFLite fallback init failed: " + e.getMessage());
            }
        } else {
            Log.w(TAG, "DLA initialization failed: " + ret + ", using TFLite");
            useDla = false;
            initTflite();
        }
    }

    private void initTflite() throws Exception {
        File modelFile = new File(tfliteModelPath);
        File priorsFile = new File(boxPriorsPath);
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

        outputBoxes = new float[1][DETECTION_MAX][1][4];
        outputDetections = new float[1][DETECTION_MAX][2];
    }

    private MappedByteBuffer loadModelFile(String modelPath) throws IOException {
        FileInputStream fis = new FileInputStream(modelPath);
        FileChannel fileChannel = fis.getChannel();
        long startOffset = fileChannel.position();
        long declaredLength = fileChannel.size();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }

    private void loadBoxPriors(String filePath) {
        boxPriors = new ArrayList<>();
        try {
            java.io.BufferedReader reader = new java.io.BufferedReader(
                    new java.io.FileReader(filePath));
            String line;
            int lineNum = 0;
            while ((line = reader.readLine()) != null) {
                String[] parts = line.trim().split("\\s+");
                float[] data = new float[parts.length];
                for (int i = 0; i < parts.length; i++) {
                    data[i] = Float.parseFloat(parts[i]);
                }
                boxPriors.add(data);
                lineNum++;
            }
            reader.close();
            Log.d(TAG, "Box priors loaded: " + boxPriors.size() + " rows");
        } catch (Exception e) {
            e.printStackTrace();
            Log.e(TAG, "Failed to load box priors: " + e.getMessage());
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
        boxPriors = null;
        labels = null;
    }

    /**
     * Run face detection inference.
     */
    public ArrayList<Recognition> runModel(byte[] inData, int width, int height) {
        if (useDla) {
            return runModelDla(inData, width, height);
        } else {
            return runModelTflite(inData, width, height);
        }
    }

    private ArrayList<Recognition> runModelDla(byte[] inData, int width, int height) {
        int[] ids = new int[DETECTION_MAX];
        float[] scores = new float[DETECTION_MAX];
        float[] boxes = new float[DETECTION_MAX * 4];

        int count = native_run(inData, width, height, ids, scores, boxes);

        ArrayList<Recognition> recognitions = new ArrayList<>();

        // If DLA returns error or negative count, fall back to TFLite
        if (count < 0) {
            Log.w(TAG, "DLA inference failed: " + count + ", falling back to TFLite");
            useDla = false;
            if (tflite != null && boxPriors != null) {
                return runModelTflite(inData, width, height);
            }
            return recognitions;
        }

        if (count <= 0) {
            return recognitions;
        }

        // Convert DLA output to Recognition
        // Note: native code now outputs pixel coords with letterbox inverse applied
        for (int i = 0; i < count; i++) {
            float score = sigmoid(scores[i]);
            if (score < THRESHOLD_SCORE) continue;

            // boxes format from native: [x, y, width, height] in pixel coords
            float x = boxes[i * 4];
            float y = boxes[i * 4 + 1];
            float w = boxes[i * 4 + 2];
            float h = boxes[i * 4 + 3];

            RectF rect = new RectF(x, y, x + w, y + h);
            recognitions.add(new Recognition(1, score, rect));
        }

        return recognitions;
    }

    private ArrayList<Recognition> runModelTflite(byte[] inData, int width, int height) {
        if (tflite == null || boxPriors == null) {
            Log.e(TAG, "runModel called but tflite=" + tflite + " or boxPriors=" + boxPriors);
            return new ArrayList<>();
        }

        // Preprocess: YUV420SP to RGB
        byte[] rgbData = yuv420spToRgb(inData, width, height);

        // Preprocess: Letterbox resize to 300x300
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
        outputs.put(0, outputBoxes);
        outputs.put(1, outputDetections);

        tflite.runForMultipleInputsOutputs(inputs, outputs);

        // Post-process
        ArrayList<Recognition> recognitions = new ArrayList<>();
        ArrayList<float[]> candidates = new ArrayList<>();

        for (int d = 0; d < DETECTION_MAX; d++) {
            float yPrior = boxPriors.get(0)[d];
            float xPrior = boxPriors.get(1)[d];
            float hPrior = boxPriors.get(2)[d];
            float wPrior = boxPriors.get(3)[d];

            float ycenter = outputBoxes[0][d][0][0] / Y_SCALE * hPrior + yPrior;
            float xcenter = outputBoxes[0][d][0][1] / X_SCALE * wPrior + xPrior;
            float h = (float)Math.exp(outputBoxes[0][d][0][2] / H_SCALE) * hPrior;
            float w = (float)Math.exp(outputBoxes[0][d][0][3] / W_SCALE) * wPrior;

            float ymin = ycenter - h / 2.0f;
            float xmin = xcenter - w / 2.0f;
            float ymax = ycenter + h / 2.0f;
            float xmax = xcenter + w / 2.0f;

            ymin = Math.max(0, Math.min(ymin, 1));
            xmin = Math.max(0, Math.min(xmin, 1));
            ymax = Math.max(0, Math.min(ymax, 1));
            xmax = Math.max(0, Math.min(xmax, 1));

            float x = xmin * MODEL_INPUT_WIDTH;
            float y = ymin * MODEL_INPUT_HEIGHT;
            float boxW = (xmax - xmin) * MODEL_INPUT_WIDTH;
            float boxH = (ymax - ymin) * MODEL_INPUT_HEIGHT;

            x = (x - padLeft) / scale;
            y = (y - padTop) / scale;
            boxW = boxW / scale;
            boxH = boxH / scale;

            x = Math.max(0, Math.min(x, 639));
            y = Math.max(0, Math.min(y, 479));
            boxW = Math.max(0, Math.min(boxW, 640 - x));
            boxH = Math.max(0, Math.min(boxH, 480 - y));

            float rawScore1 = outputDetections[0][d][1];
            float score = sigmoid(rawScore1);

            if (score < THRESHOLD_SCORE) {
                continue;
            }

            float[] candidate = new float[6];
            candidate[0] = x;
            candidate[1] = y;
            candidate[2] = boxW;
            candidate[3] = boxH;
            candidate[4] = score;
            candidate[5] = 1;
            candidates.add(candidate);
        }

        if (candidates.isEmpty()) {
            return recognitions;
        }

        int[] kept = nms(candidates);

        for (int i = 0; i < kept.length; i++) {
            float[] c = candidates.get(kept[i]);
            RectF rect = new RectF(c[0], c[1], c[0] + c[2], c[1] + c[3]);
            recognitions.add(new Recognition((int)c[5], c[4], rect));
        }

        return recognitions;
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

    private float iou(float[] a, float[] b) {
        float x1 = Math.max(a[0], b[0]);
        float y1 = Math.max(a[1], b[1]);
        float x2 = Math.min(a[0] + a[2], b[0] + b[2]);
        float y2 = Math.min(a[1] + a[3], b[1] + b[3]);

        if (x2 < x1 || y2 < y1) {
            return 0;
        }

        float interArea = (x2 - x1) * (y2 - y1);
        float unionArea = a[2] * a[3] + b[2] * b[3] - interArea;

        return interArea / unionArea;
    }

    private int[] nms(ArrayList<float[]> candidates) {
        candidates.sort((a, b) -> Float.compare(b[4], a[4]));

        boolean[] suppressed = new boolean[candidates.size()];
        int[] kept = new int[candidates.size()];
        int keptCount = 0;

        for (int i = 0; i < candidates.size(); i++) {
            if (suppressed[i]) continue;

            kept[keptCount++] = i;

            for (int j = i + 1; j < candidates.size(); j++) {
                if (suppressed[j]) continue;

                if (iou(candidates.get(i), candidates.get(j)) > THRESHOLD_IOU) {
                    suppressed[j] = true;
                }
            }
        }

        return Arrays.copyOf(kept, keptCount);
    }

    public int getModelInputWidth() { return MODEL_INPUT_WIDTH; }
    public int getModelInputHeight() { return MODEL_INPUT_HEIGHT; }
    public float getScale() { return scale; }
    public float getPadLeft() { return padLeft; }
    public float getPadTop() { return padTop; }
}