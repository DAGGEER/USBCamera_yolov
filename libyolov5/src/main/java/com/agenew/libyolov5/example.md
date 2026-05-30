package com.agenew.libyolov5;

//import static com.agenew.libyolov5.HALDefine.CAMERA_PREVIEW_HEIGHT;
//import static com.agenew.libyolov5.HALDefine.CAMERA_PREVIEW_WIDTH;
import static java.lang.Thread.sleep;

import android.content.SharedPreferences;
import android.content.res.Resources;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.PorterDuff;
import android.graphics.PorterDuffXfermode;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.graphics.Typeface;
import android.os.Bundle;
import android.os.Handler;
import android.os.Message;
import android.util.Log;
import android.view.Gravity;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.WindowManager;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;

import com.agenew.libyolov5.ffmpeg.OnGetImageCallback;
import com.agenew.libyolov5.tracker.ObjectTracker;
import com.agenew.libyolov5.yolo.InferenceWrapper;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.text.DecimalFormat;
import java.util.ArrayList;

import androidx.appcompat.app.AppCompatActivity;
import com.agenew.libyolov5.ffmpeg.rtspmuiltplayer;

public class RtspPreviewActivity extends AppCompatActivity implements SurfaceHolder.Callback {

    private final String TAG = "RtspPreviewActivity";

    //private String rtspurl = "rtsp://admin:a1234567@192.168.1.45:554";
    //private String rtspurl = "rtsp://admin:Wl02456209806@192.168.149.250:554";
    private String rtspurl = "rtsp://admin:a1234567@192.168.188.40:554";
    private rtspmuiltplayer  mRtspmuiltplayer;
    private static final int MAGIC_TEXTURE_ID = 10;

    TSurfaceHolderCallback mSurfaceHolderCallback = null;

    private SurfaceView mSurfaceView = null;
    public SurfaceTexture mSurfaceTexture = null;
    private SurfaceHolder mSurfaceHolder = null;
    public int flip = -1;

    private boolean mIsCameraOpened = false;

    public byte textureBuffer[];

    // for inference
    private String mModelName = "yolov5s_int8_mtk";
    private String platform = "mt6989";
    private InferenceWrapper inferenceWrapper;

    private ObjectTracker objectTracker;
    private String fileDirPath;     // file dir to store model cache
    private ImageBufferQueue mImageBufferQueue;    // intermedia between camera thread and  inference thread
    //private InferenceResult mInferenceResult = new InferenceResult();  // detection result
    private int mWidth;    //surface width
    private int mHeight;    //surface height
    private volatile boolean mStopInference = false;

    //draw result
    private TextView mFpsNum1;
    private TextView mFpsNum2;
    private TextView mFpsNum3;
    private TextView mFpsNum4;
    private ImageView mTrackResultView;
    private Bitmap mTrackResultBitmap = null;
    private Canvas mTrackResultCanvas = null;
    private Paint mTrackResultPaint = null;
    private Paint mTrackResultTextPaint = null;

    private PorterDuffXfermode mPorterDuffXfermodeClear;
    private PorterDuffXfermode mPorterDuffXfermodeSRC;


    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        //去掉title全屏显示
        getWindow().setFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN, WindowManager.LayoutParams.FLAG_FULLSCREEN);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        mFpsNum1 = (TextView) findViewById(R.id.fps_num1);
        mFpsNum2 = (TextView) findViewById(R.id.fps_num2);
        mFpsNum3 = (TextView) findViewById(R.id.fps_num3);
        mFpsNum4 = (TextView) findViewById(R.id.fps_num4);
        mTrackResultView = (ImageView) findViewById(R.id.canvasView);

        fileDirPath = getCacheDir().getAbsolutePath();

        platform = getPlatform();//mt6989
        Log.d(TAG, "get soc platform:" + platform);

        try {
            inferenceWrapper = new InferenceWrapper(mModelName, RtspPreviewActivity.this);
        } catch (Exception e) {
            throw new RuntimeException(e);
        }

        objectTracker = new ObjectTracker(inferenceWrapper.getWidth(), inferenceWrapper.getHeight(), 3);
    }

    @Override
    protected void onDestroy() {
        Log.d(TAG, "onDestroy");

        destroyPreviewView();
        super.onDestroy();
    }

    @Override
    protected void onPause() {
        Log.d(TAG, "onPause");
        stopTrack();
        stopCamera();
        destroyPreviewView();
        super.onPause();
    }

    @Override
    protected void onResume() {
        Log.d(TAG, "onResume");

        createPreviewView();
        super.onResume();

    }
    public static byte[] bitmapToNV21(Bitmap bitmap) {
        int width = bitmap.getWidth();
        int height = bitmap.getHeight();

        int frameSize = width * height;
        int[] argb = new int[frameSize];

        bitmap.getPixels(argb, 0, width, 0, 0, width, height);

        byte[] yuv = new byte[frameSize + (frameSize >> 1)];

        encodeYUV420SP(yuv, argb, width, height);

        return yuv;
    }

    private static void encodeYUV420SP(byte[] yuvData, int[] argb, int width, int height) {
        final int frameSize = width * height;

        for (int j = 0, yp = 0; j < height; j++) {
            int uvp = frameSize + (j >> 1) * width, u = 0, v = 0;
            for (int i = 0; i < width; i++, yp++) {
                int rgb = argb[yp];
                int r = (rgb >> 16) & 0xFF;
                int g = (rgb >> 8) & 0xFF;
                int b = (rgb) & 0xFF;

                int y = (int) ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
                if (y < 0) y = 0; else if (y > 255) y = 255;
                yuvData[yp] = (byte) y;

                if ((i & 1) == 0 && (j & 1) == 0) {
                    u = (int) ((-38 * r - 74 * g + 112 * b + 128) >> 8);
                    v = (int) ((112 * r - 94 * g - 18 * b + 128) >> 8);
                    u = (u < 0 ? 0 : (u > 127 ? 127 : u));
                    v = (v < 0 ? 0 : (v > 127 ? 127 : v));
                    yuvData[uvp++] = (byte) v;
                    yuvData[uvp++] = (byte) u;
                }
            }
        }
    }

    byte[] bitmapToByteArray(Bitmap bitmap) {
        int bytes = bitmap.getByteCount();
        ByteBuffer buf = ByteBuffer.allocate(bytes);
        bitmap.copyPixelsToBuffer(buf);
        byte[] data = buf.array();
        return data;
    }
    private boolean createPreviewView() {
        mSurfaceView = findViewById(R.id.surfaceViewCamera1);

        mRtspmuiltplayer = new rtspmuiltplayer(this, mSurfaceView);

        mRtspmuiltplayer.getCurrentImage(new OnGetImageCallback() {
            @Override
            public void onFrameArrived(byte[] frame) {
                if (frame != null) {

//                    if("".equals(inferenceWrapper.getFormat())) {
//                        String format = mRtspmuiltplayer.getPixelFormat();
//                        Log.d(TAG, "检测到实际RTSP参数: format=" + format);
//
//                        inferenceWrapper.setFormat(format);
//                    }

                    ImageBufferQueue.ImageBuffer imageBuffer = mImageBufferQueue.getFreeBuffer();//获取空闲缓冲区

                    if (imageBuffer != null) {
                        imageBuffer.mImage = frame;
                        mImageBufferQueue.postBuffer(imageBuffer);//提交到推理队列
                    }
                }
            }
        });

        mSurfaceHolder = mSurfaceView.getHolder();

        mSurfaceTexture = new SurfaceTexture(MAGIC_TEXTURE_ID);

        mSurfaceHolderCallback = new TSurfaceHolderCallback();
        mSurfaceHolder.addCallback(mSurfaceHolderCallback);

        return true;
    }

    private void destroyPreviewView() {
        if (mSurfaceHolder != null) {
            mSurfaceHolder.removeCallback(mSurfaceHolderCallback);
            mSurfaceHolderCallback = null;
            mSurfaceHolder = null;
        }
    }

    @Override
    public void surfaceCreated(@NonNull SurfaceHolder surfaceHolder) {

    }

    @Override
    public void surfaceChanged(@NonNull SurfaceHolder surfaceHolder, int i, int i1, int i2) {

    }

    @Override
    public void surfaceDestroyed(@NonNull SurfaceHolder surfaceHolder) {

    }
    private class TSurfaceHolderCallback implements SurfaceHolder.Callback {

        @Override
        public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
            Log.d(TAG, "surfaceChanged");
            mWidth = width;
            mHeight = height;

            textureBuffer=new byte[inferenceWrapper.getWidth() * inferenceWrapper.getHeight() * 4];
        }

        @Override
        public void surfaceCreated(SurfaceHolder holder) {
            Log.d(TAG, "surfaceCreated");

            startCamera();
            startTrack();
        }

        @Override
        public void surfaceDestroyed(SurfaceHolder holder) {
            Log.d(TAG, "surfaceDestroyed");

            stopTrack();
            stopCamera();
        }
    }

    private void startCamera() {
        if (mIsCameraOpened) {
            Log.d(TAG, "camera is opened");
            return;
        }

//        Log.d(TAG, "startCamera");
//        new Thread(new Runnable() {
//            @Override
//            public void run() {
                Log.d(TAG, "startrtsp");
                mRtspmuiltplayer.prepare(rtspurl);
                mRtspmuiltplayer.start();
//            }
//        });

        mIsCameraOpened = true;
    }

    private void stopCamera() {
        if (mIsCameraOpened) {
            mIsCameraOpened = false;
            mRtspmuiltplayer.stop();
        }
    }

    private void startTrack() {
        //inferenceWrapper.getInferenceResult().reset(inferenceWrapper.getWidth(), inferenceWrapper.getHeight());
        mImageBufferQueue = new ImageBufferQueue(3, inferenceWrapper.getWidth(), inferenceWrapper.getHeight());
        mStopInference = false;
        mInferenceThread = new Thread(mInferenceRunnable);
        mInferenceThread.start();
    }

    private void stopTrack() {

        mStopInference = true;
        try {
            mInferenceThread.join();
        } catch (InterruptedException e) {
            e.printStackTrace();
        }

        if (mImageBufferQueue != null) {
            mImageBufferQueue.release();
            mImageBufferQueue = null;
        }
    }

    private Thread mInferenceThread;
    //推理线程，流程：持续处理图像，调用模型推理，更新检测结果。
    private Runnable mInferenceRunnable = new Runnable() {
        public void run() {

            updateMainUI(1, 0);

            while (!mStopInference) {
                ImageBufferQueue.ImageBuffer buffer = mImageBufferQueue.getReadyBuffer();

                if (buffer == null) {
                    try {
//                        Log.w(TAG, "buffer is null.");
                        sleep(10);
                    } catch (InterruptedException e) {
                        e.printStackTrace();
                    }
                    continue;
                }

                //推理
                ArrayList<InferenceResult.Recognition> recognitions = inferenceWrapper.runModel(buffer.mImage, inferenceWrapper);
                Log.d(TAG, "推理 recognitions = " + recognitions);

                recognitions = inferenceWrapper.trackRecognitions(recognitions, objectTracker);

                Log.d(TAG, "追踪 recognitions = " + recognitions);
//                InferenceResult.OutputBuffer outputs = yolov5Util.getInferenceWrapper().run(buffer.mImage);
//
//                yolov5Util.getInferenceResult().setResult(outputs);

                mImageBufferQueue.releaseBuffer(buffer);

                // 更新UI
                updateMainUI(1, 0);
            }

            inferenceWrapper.destroy();
        }
    };

    // UI线程，用于更新处理结果
    private Handler mHandler = new Handler()
    {
        public void handleMessage(Message msg)
        {
            if (msg.what == 0) {
                float fps = (float) msg.obj;

                DecimalFormat decimalFormat = new DecimalFormat("00.00");
                String fpsStr = decimalFormat.format(fps);
                mFpsNum1.setText(String.valueOf(fpsStr.charAt(0)));
                mFpsNum2.setText(String.valueOf(fpsStr.charAt(1)));
                mFpsNum3.setText(String.valueOf(fpsStr.charAt(3)));
                mFpsNum4.setText(String.valueOf(fpsStr.charAt(4)));
            } else {
                showTrackSelectResults();
            }
        }
    };

    private void updateMainUI(int type, Object data) {
        Message msg = mHandler.obtainMessage();
        msg.what = type;
        msg.obj = data;
        mHandler.sendMessage(msg);
    }

    public static int sp2px(float spValue) {
        Resources r = Resources.getSystem();
        final float scale = r.getDisplayMetrics().scaledDensity;
        return (int) (spValue * scale + 0.5f);
    }

    // 在 Android 界面上绘制目标跟踪/检测结果的私有函数。
    // 它通过将算法推理结果（如物体检测框、跟踪ID、类别标签等）绘制到 Bitmap 画布上，最终显示在 ImageView 控件中。
    private void showTrackSelectResults() {

        int width = inferenceWrapper.getWidth();
        int height = inferenceWrapper.getHeight();

        if (mTrackResultBitmap == null) { //1. 初始化绘图资源，首次调用时创建 Bitmap 和 Canvas 对象，用于后续绘图。

            //mTrackResultBitmap：ARGB_8888 格式的 Bitmap，支持透明背景。
            mTrackResultBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
            //mTrackResultCanvas：绑定到 Bitmap 的画布，所有绘图操作直接影响 Bitmap。
            mTrackResultCanvas = new Canvas(mTrackResultBitmap);

            // 用于画线
            // mTrackResultPaint：用于绘制检测框的画笔（蓝色、4像素宽、圆角线条
            mTrackResultPaint = new Paint();
            mTrackResultPaint.setColor(0xff06ebff);
            mTrackResultPaint.setStrokeJoin(Paint.Join.ROUND);
            mTrackResultPaint.setStrokeCap(Paint.Cap.ROUND);
            mTrackResultPaint.setStrokeWidth(4);
            mTrackResultPaint.setStyle(Paint.Style.STROKE);
            mTrackResultPaint.setTextAlign(Paint.Align.LEFT);
            mTrackResultPaint.setTextSize(sp2px(10));
            mTrackResultPaint.setTypeface(Typeface.SANS_SERIF);
            mTrackResultPaint.setFakeBoldText(false);

            // 用于文字
            // mTrackResultTextPaint：用于绘制文本的画笔（蓝色、12sp 字体）。
            mTrackResultTextPaint = new Paint();
            mTrackResultTextPaint.setColor(0xff06ebff);
            mTrackResultTextPaint.setStrokeWidth(2);
            mTrackResultTextPaint.setTextAlign(Paint.Align.LEFT);
            mTrackResultTextPaint.setTextSize(sp2px(12));
            mTrackResultTextPaint.setTypeface(Typeface.SANS_SERIF);
            mTrackResultTextPaint.setFakeBoldText(false);

            //PorterDuffXfermode：通过混合模式 (CLEAR 和 SRC) 控制画布的清空和覆盖。
            mPorterDuffXfermodeClear = new PorterDuffXfermode(PorterDuff.Mode.CLEAR);
            mPorterDuffXfermodeSRC = new PorterDuffXfermode(PorterDuff.Mode.SRC);
        }

        // 2. 清空画布，在绘制新帧前，使用 CLEAR 模式清空画布，确保旧数据不会残留。
        mTrackResultPaint.setXfermode(mPorterDuffXfermodeClear);
        mTrackResultCanvas.drawPaint(mTrackResultPaint);
        mTrackResultPaint.setXfermode(mPorterDuffXfermodeSRC);

        //3. 绘制检测结果，detect result，从 mInferenceResult 获取算法推理结果 (Recognition 对象列表)。
        ArrayList<InferenceResult.Recognition> recognitions = inferenceWrapper.getInferenceResult().getResult(inferenceWrapper);
        for (int i=0; i<recognitions.size(); ++i) {
            // 坐标归一化转换
            InferenceResult.Recognition rego = recognitions.get(i);
            RectF detection = rego.getLocation();

            //坐标转换：假设 Recognition.getLocation() 返回的是归一化坐标（0~1），需要乘以 width/height 转换为实际像素坐标。
            detection.left *= width;
            detection.right *= width;
            detection.top *= height;
            detection.bottom *= height;

            // 绘制检测框和文本
            mTrackResultCanvas.drawRect(detection, mTrackResultPaint);
            mTrackResultCanvas.drawText(rego.getTrackId() + " - " + inferenceWrapper.getInferenceResult().mPostProcess.getLabelTitle(rego.getId()),
                    detection.left+5, detection.bottom-5, mTrackResultTextPaint);
        }

        //4. 显示结果
        mTrackResultView.setScaleType(ImageView.ScaleType.FIT_XY);//缩放模式：FIT_XY 表示拉伸图像以填满控件，可能造成变形（需确认是否与预览尺寸匹配）。
        mTrackResultView.setImageBitmap(mTrackResultBitmap);//将绘制好的 Bitmap 设置到 ImageView 控件 (mTrackResultView) 中显示。
    }
    private String getPlatform()//取平台版本
    {
        String platform = null;
        try {
            Class<?> classType = Class.forName("android.os.SystemProperties");
            Method getMethod = classType.getDeclaredMethod("get", new Class<?>[]{String.class});
            platform = (String) getMethod.invoke(classType, new Object[]{"ro.board.platform"});
        } catch (Exception e) {
            e.printStackTrace();
        }
        return platform;
    }
}
