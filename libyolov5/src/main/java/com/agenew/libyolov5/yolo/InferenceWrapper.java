package com.agenew.libyolov5.yolo;

import android.content.Context;
import android.graphics.RectF;
import android.util.Log;

import com.agenew.libyolov5.ConfigManager;
import com.agenew.libyolov5.InferenceResult;
import com.agenew.libyolov5.InferenceResult.OutputBuffer;
import com.agenew.libyolov5.InferenceResult.Recognition;
import com.agenew.libyolov5.InferenceResult.DetectResultGroup;
import com.agenew.libyolov5.NativeEntry;
import com.agenew.libyolov5.R;
import com.agenew.libyolov5.tracker.ObjectTracker;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;

public class InferenceWrapper {
    private final String TAG = "InferenceWrapper";

    static {
        System.loadLibrary("mtknp7");
    }

    private OutputBuffer mOutputs;
    DetectResultGroup mDetectResults;

    private String format;
    private int width;
    private int height;

    private String[] labels;

    public String[] getLabels() {
        return labels;
    }

    private InferenceResult inferenceResult = new InferenceResult();
    private TimingBreakdown lastTimingBreakdown = new TimingBreakdown();

    private String fileDirPath;

    public InferenceResult getInferenceResult() {
        return inferenceResult;
    }

    public int getWidth() {
        return width;
    }

    public void setWidth(int width) {
        this.width = width;
    }

    public int getHeight() {
        return height;
    }

    public void setHeight(int height) {
        this.height = height;
    }

    public String getFormat() {
        return format;
    }

    public void setFormat(String format) {
        this.format = format;
    }

    public int OBJ_NUMB_MAX_SIZE = 64;

    public InferenceWrapper(String modelName, Context context) throws Exception {
        initModel(modelName, context);
    }

    public static class TimingBreakdown {
        public long nativeRunNs;
        public long setResultNs;
        public long postProcessNs;
        public long addLabelNs;
        public long totalNs;
        public int recognitionCount;

        private static String toMs(long durationNs) {
            return String.format("%.2f", durationNs / 1_000_000.0);
        }

        public String toSummary() {
            return "native=" + toMs(nativeRunNs) + "ms"
                    + ", copyOut=" + toMs(setResultNs) + "ms"
                    + ", post=" + toMs(postProcessNs) + "ms"
                    + ", label=" + toMs(addLabelNs) + "ms"
                    + ", total=" + toMs(totalNs) + "ms"
                    + ", det=" + recognitionCount;
        }
    }

    public TimingBreakdown getLastTimingBreakdown() {
        return lastTimingBreakdown;
    }

    public ArrayList<Recognition> runModel(byte[] mImage, InferenceWrapper inferenceWrapper) {
        long totalBegin = System.nanoTime();

        long nativeBegin = System.nanoTime();
        InferenceResult.OutputBuffer outputs = inferenceWrapper.run(mImage);
        long nativeEnd = System.nanoTime();

        long copyBegin = System.nanoTime();
        inferenceResult.setResult(outputs);
        long copyEnd = System.nanoTime();

        long postBegin = System.nanoTime();
        ArrayList<Recognition> recognitions = inferenceResult.getResult(inferenceWrapper);
        long postEnd = System.nanoTime();

        long labelBegin = System.nanoTime();
        ArrayList<Recognition> labeledRecognitions = inferenceResult.addLabel(recognitions, this.labels);
        long labelEnd = System.nanoTime();

        TimingBreakdown timing = new TimingBreakdown();
        timing.nativeRunNs = nativeEnd - nativeBegin;
        timing.setResultNs = copyEnd - copyBegin;
        timing.postProcessNs = postEnd - postBegin;
        timing.addLabelNs = labelEnd - labelBegin;
        timing.totalNs = labelEnd - totalBegin;
        timing.recognitionCount = labeledRecognitions != null ? labeledRecognitions.size() : 0;
        lastTimingBreakdown = timing;

        Log.d(TAG, "timing " + timing.toSummary());

        return labeledRecognitions;
    }

    public ArrayList<Recognition> trackRecognitions(ArrayList<Recognition> recognitions, ObjectTracker mSSDObjectTracker) {
        return mSSDObjectTracker.tracker(recognitions);
    }

    private String[] loadLabelsFromAsset(Context context, String filename) {
        List<String> labelList = new ArrayList<>();

        try {
            BufferedReader reader = new BufferedReader(
                    new InputStreamReader(context.getAssets().open(filename))
            );

            String line;
            while ((line = reader.readLine()) != null) {
                labelList.add(line.trim());  // 去掉可能的换行符和空格
            }

            reader.close();
        } catch (IOException e) {
            e.printStackTrace();  // 实际项目中建议使用日志框架处理
        }

        return labelList.toArray(new String[0]);
    }
    private int initModel(String modelName, Context context) throws Exception {

        NativeEntry.init(context);

        fileDirPath = context.getCacheDir().getAbsolutePath();
        createFile(modelName, R.raw.yolov5s_int8_mtk, context);

        try {
            inferenceResult.init(context.getAssets());
        } catch (IOException e) {
            e.printStackTrace();
        }

        String modelPath = fileDirPath + "/" + modelName;
        Log.d(TAG, "modelPath=" + modelPath);

        mOutputs = new InferenceResult.OutputBuffer();

        // 读取配置文件字符串
        String jsonStr = ConfigManager.loadConfig(context, "config.json");

        try {
            JSONObject json = new JSONObject(jsonStr);
            int objClassNum = json.getInt("obj_class_num");
            int inputSize = json.getInt("input_size");

            this.width = json.getInt("preview_width");
            this.height = json.getInt("preview_height");
            this.format = json.getString("format");

            int mGrid0OutSize = (3*(objClassNum+5)) * (inputSize/8) * (inputSize/8);
            int mGrid1OutSize = (3*(objClassNum+5)) * (inputSize/16) * (inputSize/16);
            int mGrid2OutSize = (3*(objClassNum+5)) * (inputSize/32) * (inputSize/32);

            mOutputs.mGrid0Out = new byte[mGrid0OutSize];
            mOutputs.mGrid1Out = new byte[mGrid1OutSize];
            mOutputs.mGrid2Out = new byte[mGrid2OutSize];

            if (navite_init(modelPath) != 0) {
                throw new IOException("init model fail!");
            }

            this.labels = loadLabelsFromAsset(context, "labels_list.txt");

            return 0;

        } catch (JSONException e) {
            e.printStackTrace();
            throw new Exception("init model fail!");
        }
    }

    private void createFile(String fileName, int id, Context context) {
        String filePath = fileDirPath + "/" + fileName;
        try {
            File dir = new File(fileDirPath);

            if (!dir.exists()) {
                dir.mkdirs();
            }

            // 目录存在，则将apk中raw中的需要的文档复制到该目录下
            File file = new File(filePath);

            if (!file.exists()) {

                InputStream ins = context.getResources().openRawResource(id);// 通过raw得到数据资源
                FileOutputStream fos = new FileOutputStream(file);
                byte[] buffer = new byte[8192];
                int count = 0;

                while ((count = ins.read(buffer)) > 0) {
                    fos.write(buffer, 0, count);
                }

                fos.close();
                ins.close();

                Log.d(TAG, "Create " + filePath);
            }
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    public void destroy() {
        native_deinit();
        mOutputs.mGrid0Out = null;
        mOutputs.mGrid1Out = null;
        mOutputs.mGrid2Out = null;
        mOutputs = null;
        labels = null;
    }

    public InferenceResult.OutputBuffer run(byte[] inData) {
        native_run(inData, mOutputs.mGrid0Out, mOutputs.mGrid1Out, mOutputs.mGrid2Out, format, width, height);
        return  mOutputs;
    }

    public ArrayList<InferenceResult.Recognition> postProcess(InferenceResult.OutputBuffer outputs) {
        ArrayList<Recognition> recognitions = new ArrayList<Recognition>();

        mDetectResults = new DetectResultGroup();
        mDetectResults.count = 0;
        mDetectResults.ids = new int[OBJ_NUMB_MAX_SIZE];
        mDetectResults.scores = new float[OBJ_NUMB_MAX_SIZE];
        mDetectResults.boxes = new float[4 * OBJ_NUMB_MAX_SIZE];

        if (null == outputs ||
                null == outputs.mGrid0Out || null == outputs.mGrid1Out || null == outputs.mGrid2Out) {
            return recognitions;
        }

        int count = native_post_process(outputs.mGrid0Out, outputs.mGrid1Out, outputs.mGrid2Out,
                mDetectResults.ids, mDetectResults.scores, mDetectResults.boxes);
        if (count < 0) {
            Log.w(TAG, "post_process may fail.");
            mDetectResults.count = 0;
        } else {
            mDetectResults.count = count;
        }

        for (int i = 0; i < count; ++i) {
            RectF rect = new RectF();
            rect.left = mDetectResults.boxes[i*4+0];
            rect.top = mDetectResults.boxes[i*4+1];
            rect.right = mDetectResults.boxes[i*4+2];
            rect.bottom = mDetectResults.boxes[i*4+3];

            Recognition recog = new InferenceResult.Recognition(mDetectResults.ids[i],
                    mDetectResults.scores[i], rect);
            recognitions.add(recog);
        }

        return recognitions;
    }

    private native int navite_init(String modelPath);
    private native void native_deinit();
    private native int native_run(byte[] inData, byte[] grid0Out, byte[] grid1Out, byte[] grid2Out,
                                  String format, int width, int height);
    private native int native_post_process(byte[] grid0Out, byte[] grid1Out, byte[] grid2Out,
                                           int[] ids, float[] scores, float[] boxes);
}
