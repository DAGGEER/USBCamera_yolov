/*
 *  UVCCamera
 *  library and sample to access to UVC web camera on non-rooted Android device
 *
 * Copyright (c) 2014-2017 saki t_saki@serenegiant.com
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *   You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *   Unless required by applicable law or agreed to in writing, software
 *   distributed under the License is distributed on an "AS IS" BASIS,
 *   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *   See the License for the specific language governing permissions and
 *   limitations under the License.
 *
 *  All files in the folder are under this Apache License, Version 2.0.
 *  Files in the libjpeg-turbo, libusb, libuvc, rapidjson folder
 *  may have a different license, see the respective files.
 */

package com.agenew.usbcamera;

import android.app.AlertDialog;
import android.content.DialogInterface;
import android.content.pm.ActivityInfo;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.hardware.usb.UsbDevice;
import android.os.Bundle;
import android.util.Log;
import android.view.Surface;
import android.view.View;
import android.view.View.OnClickListener;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import com.agenew.common.BaseActivity;
import com.agenew.libfacedetection.ActionClassifier;
import com.agenew.libfacedetection.FaceDetectionWrapper;
import com.agenew.libfacedetection.PoseEstimationWrapper;
import com.agenew.libyolov5.InferenceResult;
import com.agenew.libyolov5.yolo.InferenceWrapper;
import com.agenew.usb.CameraDialog;
import com.agenew.usb.IButtonCallback;
import com.agenew.usb.IFrameCallback;
import com.agenew.usb.IStatusCallback;
import com.agenew.usb.USBMonitor;
import com.agenew.usb.USBMonitor.OnDeviceConnectListener;
import com.agenew.usb.USBMonitor.UsbControlBlock;
import com.agenew.usb.UVCCamera;
import com.agenew.widget.SimpleUVCCameraTextureView;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public final class MainActivity extends BaseActivity implements CameraDialog.CameraDialogParent {

    private static final String TAG = "MainActivity";
    private static final long FPS_SAMPLE_WINDOW_MS = 1000L;
    private static final int REQUEST_PREVIEW_FPS = 60;

    // Detection mode enum
    public enum DetectionMode {
        YOLOV5,
        FACE,
        POSE
    }

    private DetectionMode mDetectionMode = DetectionMode.YOLOV5;

    private final Object mSync = new Object();
    private final Object mInferenceFrameLock = new Object();
    private final AtomicBoolean mInferenceRunning = new AtomicBoolean(false);
    private final ExecutorService mInferenceExecutor = Executors.newSingleThreadExecutor();

    private USBMonitor mUSBMonitor;
    private UVCCamera mUVCCamera;
    private SimpleUVCCameraTextureView mUVCCameraView;
    private ImageButton mCameraButton;
    private ImageButton mModeButton;
    private Surface mPreviewSurface;
    private ImageView mOverlayView;
    private TextView mCameraFpsText;
    private TextView mInferFpsText;
    private TextView mActionText;
    private TextView mUsbStatusText;

    private InferenceWrapper inferenceWrapper;
    private FaceDetectionWrapper faceWrapper;
    private PoseEstimationWrapper poseWrapper;
    private ActionClassifier actionClassifier;
    private final String mModelName = "yolov5s_int8_mtk";

    private byte[] mLatestFrameBytes;
    private byte[] mWorkingFrameBytes;
    private int mLatestFrameLength;
    private boolean mHasPendingFrame;

    private long mCameraFrameCount;
    private long mCameraWindowStartMs;
    private float mCameraFps;

    private long mInferFrameCount;
    private long mInferWindowStartMs;
    private float mInferFps;

    private Bitmap mOverlayBitmap;
    private Canvas mOverlayCanvas;
    private Paint mBoxPaint;
    private Paint mTextPaint;

    private Toast mToast;

    @Override
    protected void onCreate(final Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setRequestedOrientation(ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE);
        setContentView(R.layout.activity_main);

        mCameraButton = (ImageButton) findViewById(R.id.camera_button);
        mCameraButton.setOnClickListener(mOnClickListener);
        mModeButton = (ImageButton) findViewById(R.id.detection_mode_button);
        mModeButton.setOnClickListener(mOnClickListener);
        mOverlayView = (ImageView) findViewById(R.id.overlay_image_view);
        mCameraFpsText = (TextView) findViewById(R.id.camera_fps_text);
        mInferFpsText = (TextView) findViewById(R.id.infer_fps_text);
        mActionText = (TextView) findViewById(R.id.action_text);
        mUsbStatusText = (TextView) findViewById(R.id.usb_status);

        mUVCCameraView = (SimpleUVCCameraTextureView) findViewById(R.id.UVCCameraTextureView1);
        mUVCCameraView.setAspectRatio(UVCCamera.DEFAULT_PREVIEW_WIDTH / (float) UVCCamera.DEFAULT_PREVIEW_HEIGHT);

        mBoxPaint = new Paint();
        mBoxPaint.setColor(Color.RED);
        mBoxPaint.setStrokeJoin(Paint.Join.ROUND);
        mBoxPaint.setStrokeCap(Paint.Cap.ROUND);
        mBoxPaint.setStrokeWidth(4f);
        mBoxPaint.setStyle(Paint.Style.STROKE);
        mBoxPaint.setAntiAlias(true);

        mTextPaint = new Paint();
        mTextPaint.setColor(Color.YELLOW);
        mTextPaint.setStyle(Paint.Style.FILL);
        mTextPaint.setTextSize(36f);
        mTextPaint.setAntiAlias(true);

        mUSBMonitor = new USBMonitor(this, mOnDeviceConnectListener);

        try {
            inferenceWrapper = new InferenceWrapper(mModelName, this);
        } catch (Exception e) {
            throw new RuntimeException(e);
        }

        updateFpsViews();
        updateUsbStatus(getString(R.string.usb_status_waiting));
    }

    @Override
    protected void onStart() {
        super.onStart();
        mUSBMonitor.register();
        synchronized (mSync) {
            if (mUVCCamera != null) {
                mUVCCamera.startPreview();
            }
        }
    }

    @Override
    protected void onStop() {
        synchronized (mSync) {
            if (mUVCCamera != null) {
                mUVCCamera.stopPreview();
            }
            if (mUSBMonitor != null) {
                mUSBMonitor.unregister();
            }
        }
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        synchronized (mSync) {
            releaseCamera();
            if (mToast != null) {
                mToast.cancel();
                mToast = null;
            }
            if (mUSBMonitor != null) {
                mUSBMonitor.destroy();
                mUSBMonitor = null;
            }
        }
        mInferenceExecutor.shutdownNow();
        mUVCCameraView = null;
        mCameraButton = null;
        mOverlayView = null;
        super.onDestroy();
    }

    private final OnClickListener mOnClickListener = new OnClickListener() {
        @Override
        public void onClick(final View view) {
            int id = view.getId();
            if (id == R.id.camera_button) {
                synchronized (mSync) {
                    if (mUVCCamera == null) {
                        CameraDialog.showDialog(MainActivity.this);
                    } else {
                        releaseCamera();
                        updateUsbStatus(getString(R.string.usb_status_waiting));
                        resetFps();
                    }
                }
            } else if (id == R.id.detection_mode_button) {
                switchDetectionMode();
            }
        }
    };

    private final OnDeviceConnectListener mOnDeviceConnectListener = new OnDeviceConnectListener() {
        @Override
        public void onAttach(final UsbDevice device) {
            updateUsbStatus("USB attached");
            Toast.makeText(MainActivity.this, "USB_DEVICE_ATTACHED", Toast.LENGTH_SHORT).show();
        }

        @Override
        public void onConnect(final UsbDevice device, final UsbControlBlock ctrlBlock, final boolean createNew) {
            releaseCamera();
            resetFps();
            updateUsbStatus("USB connected");
            queueEvent(new Runnable() {
                @Override
                public void run() {
                    final UVCCamera camera = new UVCCamera();
                    camera.open(ctrlBlock);
                    camera.setStatusCallback(new IStatusCallback() {
                        @Override
                        public void onStatus(final int statusClass, final int event, final int selector,
                                             final int statusAttribute, final ByteBuffer data) {
                            runOnUiThread(new Runnable() {
                                @Override
                                public void run() {
                                    final Toast toast = Toast.makeText(MainActivity.this,
                                            "onStatus(statusClass=" + statusClass
                                                    + "; event=" + event
                                                    + "; selector=" + selector
                                                    + "; statusAttribute=" + statusAttribute
                                                    + "; data=...)",
                                            Toast.LENGTH_SHORT);
                                    synchronized (mSync) {
                                        if (mToast != null) {
                                            mToast.cancel();
                                        }
                                        toast.show();
                                        mToast = toast;
                                    }
                                }
                            });
                        }
                    });
                    camera.setButtonCallback(new IButtonCallback() {
                        @Override
                        public void onButton(final int button, final int state) {
                            runOnUiThread(new Runnable() {
                                @Override
                                public void run() {
                                    final Toast toast = Toast.makeText(MainActivity.this,
                                            "onButton(button=" + button + "; state=" + state + ")",
                                            Toast.LENGTH_SHORT);
                                    synchronized (mSync) {
                                        if (mToast != null) {
                                            mToast.cancel();
                                        }
                                        mToast = toast;
                                        toast.show();
                                    }
                                }
                            });
                        }
                    });
                    if (mPreviewSurface != null) {
                        mPreviewSurface.release();
                        mPreviewSurface = null;
                    }
                    try {
                        camera.setPreviewSize(UVCCamera.DEFAULT_PREVIEW_WIDTH,
                                UVCCamera.DEFAULT_PREVIEW_HEIGHT,
                                REQUEST_PREVIEW_FPS,
                                REQUEST_PREVIEW_FPS,
                                UVCCamera.FRAME_FORMAT_MJPEG,
                                UVCCamera.DEFAULT_BANDWIDTH);
                    } catch (final IllegalArgumentException e) {
                        try {
                            camera.setPreviewSize(UVCCamera.DEFAULT_PREVIEW_WIDTH,
                                    UVCCamera.DEFAULT_PREVIEW_HEIGHT,
                                    UVCCamera.DEFAULT_PREVIEW_MAX_FPS,
                                    UVCCamera.DEFAULT_PREVIEW_MAX_FPS,
                                    UVCCamera.FRAME_FORMAT_MJPEG,
                                    UVCCamera.DEFAULT_BANDWIDTH);
                        } catch (final IllegalArgumentException e1) {
                            try {
                                camera.setPreviewSize(UVCCamera.DEFAULT_PREVIEW_WIDTH,
                                        UVCCamera.DEFAULT_PREVIEW_HEIGHT,
                                        UVCCamera.DEFAULT_PREVIEW_MODE);
                            } catch (final IllegalArgumentException e2) {
                                camera.destroy();
                                updateUsbStatus("USB open failed");
                                return;
                            }
                        }
                    }

                    final SurfaceTexture st = mUVCCameraView.getSurfaceTexture();
                    if (st != null) {
                        mPreviewSurface = new Surface(st);
                        camera.setPreviewDisplay(mPreviewSurface);
                        camera.setFrameCallback(mIFrameCallback, UVCCamera.PIXEL_FORMAT_YUV420SP);
                        camera.startPreview();
                    }
                    synchronized (mSync) {
                        mUVCCamera = camera;
                    }
                }
            }, 0);
        }

        @Override
        public void onDisconnect(final UsbDevice device, final UsbControlBlock ctrlBlock) {
            releaseCamera();
            updateUsbStatus(getString(R.string.usb_status_waiting));
            resetFps();
        }

        @Override
        public void onDettach(final UsbDevice device) {
            updateUsbStatus(getString(R.string.usb_status_waiting));
            Toast.makeText(MainActivity.this, "USB_DEVICE_DETACHED", Toast.LENGTH_SHORT).show();
        }

        @Override
        public void onCancel(final UsbDevice device) {
            updateUsbStatus("USB permission canceled");
        }
    };

    private synchronized void releaseCamera() {
        synchronized (mSync) {
            if (mUVCCamera != null) {
                try {
                    mUVCCamera.setStatusCallback(null);
                    mUVCCamera.setButtonCallback(null);
                    mUVCCamera.setFrameCallback(null, 0);
                    mUVCCamera.close();
                    mUVCCamera.destroy();
                } catch (final Exception e) {
                    Log.w(TAG, "releaseCamera ignored", e);
                }
                mUVCCamera = null;
            }
            if (mPreviewSurface != null) {
                mPreviewSurface.release();
                mPreviewSurface = null;
            }
        }
        synchronized (mInferenceFrameLock) {
            mHasPendingFrame = false;
            mLatestFrameLength = 0;
        }
        mInferenceRunning.set(false);
    }

    @Override
    public USBMonitor getUSBMonitor() {
        return mUSBMonitor;
    }

    @Override
    public void onDialogResult(boolean canceled) {
        if (canceled) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    updateUsbStatus("USB dialog canceled");
                }
            }, 0);
        }
    }

    private final IFrameCallback mIFrameCallback = new IFrameCallback() {
        @Override
        public void onFrame(final ByteBuffer frame) {
            final int length = frame.remaining();
            synchronized (mInferenceFrameLock) {
                if (mLatestFrameBytes == null || mLatestFrameBytes.length != length) {
                    mLatestFrameBytes = new byte[length];
                }
                frame.get(mLatestFrameBytes, 0, length);
                mLatestFrameLength = length;
                mHasPendingFrame = true;
            }
            frame.rewind();
            frame.clear();

            recordCameraFrame();

            if (mInferenceRunning.compareAndSet(false, true)) {
                mInferenceExecutor.execute(mInferenceTask);
            }
        }
    };

    private final Runnable mInferenceTask = new Runnable() {
        @Override
        public void run() {
            try {
                while (true) {
                    final byte[] input;
                    synchronized (mInferenceFrameLock) {
                        if (!mHasPendingFrame || mLatestFrameLength <= 0) {
                            mInferenceRunning.set(false);
                            if (mHasPendingFrame && mInferenceRunning.compareAndSet(false, true)) {
                                continue;
                            }
                            return;
                        }
                        if (mWorkingFrameBytes == null || mWorkingFrameBytes.length != mLatestFrameLength) {
                            mWorkingFrameBytes = new byte[mLatestFrameLength];
                        }
                        System.arraycopy(mLatestFrameBytes, 0, mWorkingFrameBytes, 0, mLatestFrameLength);
                        mHasPendingFrame = false;
                        input = mWorkingFrameBytes;
                    }

                    if (mDetectionMode == DetectionMode.YOLOV5) {
                        ArrayList<InferenceResult.Recognition> recognitions =
                                inferenceWrapper.runModel(input, inferenceWrapper);
                        recordInferFrame();
                        draw(recognitions);
                    } else if (mDetectionMode == DetectionMode.FACE && faceWrapper != null) {
                        ArrayList<FaceDetectionWrapper.Recognition> recognitions =
                                faceWrapper.runModel(input, UVCCamera.DEFAULT_PREVIEW_WIDTH, UVCCamera.DEFAULT_PREVIEW_HEIGHT);
                        recordInferFrame();
                        drawFaceResults(recognitions);
                    } else if (mDetectionMode == DetectionMode.POSE && poseWrapper != null) {
                        ArrayList<PoseEstimationWrapper.PoseResult> poses =
                                poseWrapper.runModel(input, UVCCamera.DEFAULT_PREVIEW_WIDTH, UVCCamera.DEFAULT_PREVIEW_HEIGHT);
                        recordInferFrame();
                        String action = "--";
                        if (actionClassifier != null && !poses.isEmpty()) {
                            action = actionClassifier.classify(poses.get(0));
                            if ("unknown".equals(action)) {
                                action = "--";
                            }
                        }
                        final String displayAction = action;
                        final boolean hasAction = !"unknown".equals(action) && !"--".equals(action);
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                if (mActionText != null) {
                                    mActionText.setText(hasAction ? "POSE " + displayAction : "POSE --");
                                }
                            }
                        });
                        drawPoseResults(poses);
                    }
                }
            } catch (Exception e) {
                Log.e(TAG, "Inference task failed", e);
                mInferenceRunning.set(false);
            }
        }
    };

    private void draw(final ArrayList<InferenceResult.Recognition> recognitions) {
        if (mOverlayView == null || mUVCCameraView == null) {
            return;
        }

        final int overlayWidth = mOverlayView.getWidth();
        final int overlayHeight = mOverlayView.getHeight();
        final int previewViewWidth = mUVCCameraView.getWidth();
        final int previewViewHeight = mUVCCameraView.getHeight();

        if (overlayWidth <= 0 || overlayHeight <= 0
                || previewViewWidth <= 0 || previewViewHeight <= 0) {
            return;
        }

        final int previewWidth = UVCCamera.DEFAULT_PREVIEW_WIDTH;
        final int previewHeight = UVCCamera.DEFAULT_PREVIEW_HEIGHT;

        if (mOverlayBitmap == null
                || mOverlayBitmap.getWidth() != overlayWidth
                || mOverlayBitmap.getHeight() != overlayHeight) {
            mOverlayBitmap = Bitmap.createBitmap(overlayWidth, overlayHeight, Bitmap.Config.ARGB_8888);
            mOverlayCanvas = new Canvas(mOverlayBitmap);
        }

        final float scaleX = (float) previewViewWidth / previewWidth;
        final float scaleY = (float) previewViewHeight / previewHeight;
        final float offsetX = mUVCCameraView.getX();
        final float offsetY = mUVCCameraView.getY();

        mOverlayBitmap.eraseColor(Color.TRANSPARENT);

        if (recognitions != null) {
            for (InferenceResult.Recognition recognition : recognitions) {
                RectF location = recognition.getLocation();
                RectF scaledLocation = new RectF(
                        offsetX + location.left * scaleX,
                        offsetY + location.top * scaleY,
                        offsetX + location.right * scaleX,
                        offsetY + location.bottom * scaleY
                );

                mOverlayCanvas.drawRect(scaledLocation, mBoxPaint);
                mOverlayCanvas.drawText(
                        recognition.getLabel() + ": "
                                + String.format(Locale.US, "%.2f", recognition.getConfidence()),
                        scaledLocation.left,
                        Math.max(offsetY + 36f, scaledLocation.top - 10f),
                        mTextPaint
                );
            }
        }

        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                if (mOverlayView != null) {
                    mOverlayView.setImageBitmap(mOverlayBitmap);
                }
            }
        });
    }

    private void switchDetectionMode() {
        String[] modes = {"YOLOv5 物体检测", "人脸检测", "姿态识别"};
        String currentMode = "";
        if (mDetectionMode == DetectionMode.YOLOV5) {
            currentMode = modes[0];
        } else if (mDetectionMode == DetectionMode.FACE) {
            currentMode = modes[1];
        } else {
            currentMode = modes[2];
        }

        AlertDialog.Builder builder = new AlertDialog.Builder(this);
        builder.setTitle("选择检测模式");
        builder.setSingleChoiceItems(modes, mDetectionMode.ordinal(), new DialogInterface.OnClickListener() {
            @Override
            public void onClick(DialogInterface dialog, int which) {
                DetectionMode newMode = DetectionMode.values()[which];
                if (newMode == mDetectionMode) {
                    dialog.dismiss();
                    return;
                }
                dialog.dismiss();
                setDetectionMode(newMode);
            }
        });
        builder.setNegativeButton("取消", null);
        builder.show();
    }

    private void setDetectionMode(DetectionMode newMode) {
        if (newMode == DetectionMode.FACE && faceWrapper == null) {
            try {
                faceWrapper = new FaceDetectionWrapper("detect_face.tflite", this);
            } catch (Exception e) {
                Log.e(TAG, "Failed to init face detection", e);
                Toast.makeText(this, "人脸检测初始化失败", Toast.LENGTH_SHORT).show();
                return;
            }
        } else if (newMode == DetectionMode.POSE && poseWrapper == null) {
            try {
                poseWrapper = new PoseEstimationWrapper("posenet_model.tflite", this);
                actionClassifier = new ActionClassifier();
            } catch (Exception e) {
                Log.e(TAG, "Failed to init pose estimation", e);
                Toast.makeText(this, "姿态识别初始化失败", Toast.LENGTH_SHORT).show();
                return;
            }
        }
        mDetectionMode = newMode;
        if (mActionText != null) {
            mActionText.setVisibility(newMode == DetectionMode.POSE ? View.VISIBLE : View.GONE);
            mActionText.setText("POSE --");
        }
        String modeName = "";
        switch (newMode) {
            case YOLOV5:
                modeName = "YOLOv5 物体检测";
                break;
            case FACE:
                modeName = "人脸检测";
                break;
            case POSE:
                modeName = "姿态识别";
                break;
        }
        Toast.makeText(this, "已切换至: " + modeName, Toast.LENGTH_SHORT).show();
    }

    private void drawFaceResults(ArrayList<FaceDetectionWrapper.Recognition> recognitions) {
        if (mOverlayView == null || mUVCCameraView == null) {
            return;
        }

        final int overlayWidth = mOverlayView.getWidth();
        final int overlayHeight = mOverlayView.getHeight();
        final int previewViewWidth = mUVCCameraView.getWidth();
        final int previewViewHeight = mUVCCameraView.getHeight();

        if (overlayWidth <= 0 || overlayHeight <= 0
                || previewViewWidth <= 0 || previewViewHeight <= 0) {
            return;
        }

        final int previewWidth = UVCCamera.DEFAULT_PREVIEW_WIDTH;
        final int previewHeight = UVCCamera.DEFAULT_PREVIEW_HEIGHT;

        if (mOverlayBitmap == null
                || mOverlayBitmap.getWidth() != overlayWidth
                || mOverlayBitmap.getHeight() != overlayHeight) {
            mOverlayBitmap = Bitmap.createBitmap(overlayWidth, overlayHeight, Bitmap.Config.ARGB_8888);
            mOverlayCanvas = new Canvas(mOverlayBitmap);
        }

        final float scaleX = (float) previewViewWidth / previewWidth;
        final float scaleY = (float) previewViewHeight / previewHeight;
        final float offsetX = mUVCCameraView.getX();
        final float offsetY = mUVCCameraView.getY();

        mOverlayBitmap.eraseColor(Color.TRANSPARENT);

        if (recognitions != null) {
            for (FaceDetectionWrapper.Recognition recognition : recognitions) {
                RectF location = recognition.getLocation();
                RectF scaledLocation = new RectF(
                        offsetX + location.left * scaleX,
                        offsetY + location.top * scaleY,
                        offsetX + location.right * scaleX,
                        offsetY + location.bottom * scaleY
                );

                mOverlayCanvas.drawRect(scaledLocation, mBoxPaint);
                mOverlayCanvas.drawText(
                        "face: " + String.format(Locale.US, "%.2f", recognition.getConfidence()),
                        scaledLocation.left,
                        Math.max(offsetY + 36f, scaledLocation.top - 10f),
                        mTextPaint
                );
            }
        }

        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                if (mOverlayView != null) {
                    mOverlayView.setImageBitmap(mOverlayBitmap);
                }
            }
        });
    }

    private void drawPoseResults(ArrayList<PoseEstimationWrapper.PoseResult> poses) {
        if (mOverlayView == null || mUVCCameraView == null) {
            return;
        }

        final int overlayWidth = mOverlayView.getWidth();
        final int overlayHeight = mOverlayView.getHeight();
        final int previewViewWidth = mUVCCameraView.getWidth();
        final int previewViewHeight = mUVCCameraView.getHeight();

        if (overlayWidth <= 0 || overlayHeight <= 0
                || previewViewWidth <= 0 || previewViewHeight <= 0) {
            return;
        }

        final int previewWidth = UVCCamera.DEFAULT_PREVIEW_WIDTH;
        final int previewHeight = UVCCamera.DEFAULT_PREVIEW_HEIGHT;

        if (mOverlayBitmap == null
                || mOverlayBitmap.getWidth() != overlayWidth
                || mOverlayBitmap.getHeight() != overlayHeight) {
            mOverlayBitmap = Bitmap.createBitmap(overlayWidth, overlayHeight, Bitmap.Config.ARGB_8888);
            mOverlayCanvas = new Canvas(mOverlayBitmap);
        }

        final float scaleX = (float) previewViewWidth / previewWidth;
        final float scaleY = (float) previewViewHeight / previewHeight;
        final float offsetX = mUVCCameraView.getX();
        final float offsetY = mUVCCameraView.getY();

        mOverlayBitmap.eraseColor(Color.TRANSPARENT);

        if (poses != null) {
            for (PoseEstimationWrapper.PoseResult pose : poses) {
                PoseEstimationWrapper.Keypoint[] keypoints = pose.getKeypoints();

                // Draw skeleton connections
                mBoxPaint.setColor(Color.GREEN);
                mBoxPaint.setStrokeWidth(3f);
                for (int[] connection : PoseEstimationWrapper.SKELETON_CONNECTIONS) {
                    PoseEstimationWrapper.Keypoint kp1 = keypoints[connection[0]];
                    PoseEstimationWrapper.Keypoint kp2 = keypoints[connection[1]];
                    if (kp1.getConfidence() > 0 && kp2.getConfidence() > 0) {
                        mOverlayCanvas.drawLine(
                                offsetX + kp1.getX() * scaleX,
                                offsetY + kp1.getY() * scaleY,
                                offsetX + kp2.getX() * scaleX,
                                offsetY + kp2.getY() * scaleY,
                                mBoxPaint
                        );
                    }
                }

                // Draw keypoints
                mBoxPaint.setColor(Color.YELLOW);
                mBoxPaint.setStrokeWidth(4f);
                mBoxPaint.setStyle(Paint.Style.STROKE);
                for (PoseEstimationWrapper.Keypoint kp : keypoints) {
                    if (kp.getConfidence() > 0) {
                        float cx = offsetX + kp.getX() * scaleX;
                        float cy = offsetY + kp.getY() * scaleY;
                        mOverlayCanvas.drawCircle(cx, cy, 6f, mBoxPaint);
                    }
                }
            }
        }

        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                if (mOverlayView != null) {
                    mOverlayView.setImageBitmap(mOverlayBitmap);
                }
            }
        });
    }

    private void recordCameraFrame() {
        final long now = System.currentTimeMillis();
        if (mCameraWindowStartMs == 0L) {
            mCameraWindowStartMs = now;
        }

        mCameraFrameCount++;
        final long elapsed = now - mCameraWindowStartMs;
        if (elapsed >= FPS_SAMPLE_WINDOW_MS) {
            mCameraFps = mCameraFrameCount * 1000f / elapsed;
            mCameraFrameCount = 0L;
            mCameraWindowStartMs = now;
            updateFpsViews();
        }
    }

    private void recordInferFrame() {
        final long now = System.currentTimeMillis();
        if (mInferWindowStartMs == 0L) {
            mInferWindowStartMs = now;
        }

        mInferFrameCount++;
        final long elapsed = now - mInferWindowStartMs;
        if (elapsed >= FPS_SAMPLE_WINDOW_MS) {
            mInferFps = mInferFrameCount * 1000f / elapsed;
            mInferFrameCount = 0L;
            mInferWindowStartMs = now;
            updateFpsViews();
        }
    }

    private void resetFps() {
        mCameraFps = 0f;
        mInferFps = 0f;
        mCameraFrameCount = 0L;
        mInferFrameCount = 0L;
        mCameraWindowStartMs = 0L;
        mInferWindowStartMs = 0L;
        updateFpsViews();
    }

    private void updateFpsViews() {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                if (mCameraFpsText != null) {
                    mCameraFpsText.setText(String.format(Locale.US, "CAM %05.2f FPS", mCameraFps));
                }
                if (mInferFpsText != null) {
                    mInferFpsText.setText(String.format(Locale.US, "INF %05.2f FPS", mInferFps));
                }
            }
        });
    }

    private void updateUsbStatus(final String status) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                if (mUsbStatusText != null) {
                    mUsbStatusText.setText(status);
                }
            }
        });
    }
}
