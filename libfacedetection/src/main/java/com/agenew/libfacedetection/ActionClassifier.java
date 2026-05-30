package com.agenew.libfacedetection;

import android.util.Log;

import java.util.ArrayList;
import java.util.List;

/**
 * Action classification based on pose keypoints.
 * Ported from Linux nnstreamer-demo/pose.py
 */
public class ActionClassifier {
    private static final String TAG = "ActionClassifier";
    private static final float CONF_TH = 0.35f;

    // Action types
    public static final String ACTION_FALL = "fall";
    public static final String ACTION_RAISE_HAND = "raise_hand";
    public static final String ACTION_SQUAT = "squat";
    public static final String ACTION_BEND = "bend";
    public static final String ACTION_STAND = "stand";
    public static final String ACTION_UNKNOWN = "unknown";

    // Keypoint indices (COCO format)
    private static final int NOSE = 0;
    private static final int LEFT_EYE = 1;
    private static final int RIGHT_EYE = 2;
    private static final int LEFT_EAR = 3;
    private static final int RIGHT_EAR = 4;
    private static final int LEFT_SHOULDER = 5;
    private static final int RIGHT_SHOULDER = 6;
    private static final int LEFT_ELBOW = 7;
    private static final int RIGHT_ELBOW = 8;
    private static final int LEFT_WRIST = 9;
    private static final int RIGHT_WRIST = 10;
    private static final int LEFT_HIP = 11;
    private static final int RIGHT_HIP = 12;
    private static final int LEFT_KNEE = 13;
    private static final int RIGHT_KNEE = 14;
    private static final int LEFT_ANKLE = 15;
    private static final int RIGHT_ANKLE = 16;

    private static final int MIN_FRAMES_FOR_FALL = 10;
    private static final int FALL_FRAMES_WINDOW = 45;

    private final ArrayList<PoseResultFrame> frames;
    private String lastAction = ACTION_UNKNOWN;

    public ActionClassifier() {
        frames = new ArrayList<>();
    }

    private static class PoseResultFrame {
        final PoseEstimationWrapper.Keypoint[] keypoints;

        PoseResultFrame(PoseEstimationWrapper.Keypoint[] kps) {
            this.keypoints = kps;
        }
    }

    /**
     * Update with new pose result and get action classification.
     */
    public String classify(PoseEstimationWrapper.PoseResult pose) {
        frames.add(new PoseResultFrame(pose.getKeypoints()));
        if (frames.size() > FALL_FRAMES_WINDOW) {
            frames.remove(0);
        }

        PoseEstimationWrapper.Keypoint[] kps = pose.getKeypoints();

        // Classify action
        String action = classifyAction(kps);
        lastAction = action;
        return action;
    }

    private String classifyAction(PoseEstimationWrapper.Keypoint[] kps) {
        // Fall must be checked first as it's a sequence action
        if (isFallSequence()) {
            return ACTION_FALL;
        }

        if (isRaiseHand(kps)) {
            return ACTION_RAISE_HAND;
        }

        if (isSquat(kps)) {
            return ACTION_SQUAT;
        }

        if (isBend(kps)) {
            return ACTION_BEND;
        }

        if (isStand(kps)) {
            return ACTION_STAND;
        }

        return ACTION_UNKNOWN;
    }

    private boolean valid(PoseEstimationWrapper.Keypoint p) {
        return p != null && p.getConfidence() >= CONF_TH;
    }

    private float keypointDist(PoseEstimationWrapper.Keypoint a, PoseEstimationWrapper.Keypoint b) {
        float dx = a.getX() - b.getX();
        float dy = a.getY() - b.getY();
        return (float) Math.sqrt(dx * dx + dy * dy);
    }

    private Float calcAngle(PoseEstimationWrapper.Keypoint a, PoseEstimationWrapper.Keypoint b,
                            PoseEstimationWrapper.Keypoint c) {
        float bax = a.getX() - b.getX();
        float bay = a.getY() - b.getY();
        float bcx = c.getX() - b.getX();
        float bcy = c.getY() - b.getY();

        float dot = bax * bcx + bay * bcy;
        float norm1 = (float) Math.sqrt(bax * bax + bay * bay);
        float norm2 = (float) Math.sqrt(bcx * bcx + bcy * bcy);

        if (norm1 == 0 || norm2 == 0) {
            return null;
        }

        float cosV = dot / (norm1 * norm2);
        cosV = Math.max(-1, Math.min(1, cosV));
        return (float) Math.toDegrees(Math.acos(cosV));
    }

    private PoseEstimationWrapper.Keypoint midpointKp(PoseEstimationWrapper.Keypoint a, PoseEstimationWrapper.Keypoint b) {
        return new PoseEstimationWrapper.Keypoint(
                "", // name not used
                (a.getX() + b.getX()) / 2,
                (a.getY() + b.getY()) / 2,
                Math.min(a.getConfidence(), b.getConfidence())
        );
    }

    private float[] midpointFloat(PoseEstimationWrapper.Keypoint a, PoseEstimationWrapper.Keypoint b) {
        return new float[]{
                (a.getX() + b.getX()) / 2,
                (a.getY() + b.getY()) / 2
        };
    }

    private PoseEstimationWrapper.Keypoint[] getBodyPoints(PoseEstimationWrapper.Keypoint[] kps) {
        PoseEstimationWrapper.Keypoint ls = kps[LEFT_SHOULDER];
        PoseEstimationWrapper.Keypoint rs = kps[RIGHT_SHOULDER];
        PoseEstimationWrapper.Keypoint lh = kps[LEFT_HIP];
        PoseEstimationWrapper.Keypoint rh = kps[RIGHT_HIP];
        PoseEstimationWrapper.Keypoint lk = kps[LEFT_KNEE];
        PoseEstimationWrapper.Keypoint rk = kps[RIGHT_KNEE];
        PoseEstimationWrapper.Keypoint la = kps[LEFT_ANKLE];
        PoseEstimationWrapper.Keypoint ra = kps[RIGHT_ANKLE];

        PoseEstimationWrapper.Keypoint shoulder = midpointKp(ls, rs);
        PoseEstimationWrapper.Keypoint hip = midpointKp(lh, rh);
        PoseEstimationWrapper.Keypoint knee = midpointKp(lk, rk);
        PoseEstimationWrapper.Keypoint ankle = midpointKp(la, ra);

        return new PoseEstimationWrapper.Keypoint[]{shoulder, hip, knee, ankle};
    }

    private float torsoAngleToVertical(PoseEstimationWrapper.Keypoint[] kps) {
        PoseEstimationWrapper.Keypoint[] bodyPoints = getBodyPoints(kps);
        PoseEstimationWrapper.Keypoint shoulder = bodyPoints[0];
        PoseEstimationWrapper.Keypoint hip = bodyPoints[1];

        float dx = shoulder.getX() - hip.getX();
        float dy = shoulder.getY() - hip.getY();

        return (float) Math.toDegrees(Math.atan2(Math.abs(dx), Math.abs(dy)));
    }

    private Float avgKneeAngle(PoseEstimationWrapper.Keypoint[] kps) {
        Float left = calcAngle(kps[LEFT_HIP], kps[LEFT_KNEE], kps[LEFT_ANKLE]);
        Float right = calcAngle(kps[RIGHT_HIP], kps[RIGHT_KNEE], kps[RIGHT_ANKLE]);

        List<Float> vals = new ArrayList<>();
        if (left != null) vals.add(left);
        if (right != null) vals.add(right);

        if (vals.isEmpty()) {
            return null;
        }

        float sum = 0;
        for (Float v : vals) {
            sum += v;
        }
        return sum / vals.size();
    }

    private float[] bboxFromKeypoints(PoseEstimationWrapper.Keypoint[] kps) {
        float minX = Float.MAX_VALUE;
        float minY = Float.MAX_VALUE;
        float maxX = Float.MIN_VALUE;
        float maxY = Float.MIN_VALUE;
        boolean hasValid = false;

        for (PoseEstimationWrapper.Keypoint p : kps) {
            if (valid(p)) {
                minX = Math.min(minX, p.getX());
                minY = Math.min(minY, p.getY());
                maxX = Math.max(maxX, p.getX());
                maxY = Math.max(maxY, p.getY());
                hasValid = true;
            }
        }

        if (!hasValid) {
            return null;
        }

        float width = maxX - minX;
        float height = maxY - minY;
        return new float[]{minX, minY, maxX, maxY, width, height};
    }

    private boolean isStand(PoseEstimationWrapper.Keypoint[] kps) {
        float[] bbox = bboxFromKeypoints(kps);
        if (bbox == null || bbox[4] <= 0) {
            return false;
        }

        PoseEstimationWrapper.Keypoint[] bodyPoints = getBodyPoints(kps);
        PoseEstimationWrapper.Keypoint shoulder = bodyPoints[0];
        PoseEstimationWrapper.Keypoint hip = bodyPoints[1];
        PoseEstimationWrapper.Keypoint knee = bodyPoints[2];

        Float kneeAngle = avgKneeAngle(kps);
        float torsoAngle = torsoAngleToVertical(kps);

        if (kneeAngle == null) {
            return false;
        }

        float bodyH = bbox[5];

        return torsoAngle < 25
                && kneeAngle > 145
                && shoulder.getY() < hip.getY()
                && hip.getY() < knee.getY() - 0.05f * bodyH
                && bbox[5] / bbox[4] > 1.2f;
    }

    private boolean isSquat(PoseEstimationWrapper.Keypoint[] kps) {
        float[] bbox = bboxFromKeypoints(kps);
        if (bbox == null) {
            return false;
        }

        PoseEstimationWrapper.Keypoint[] bodyPoints = getBodyPoints(kps);
        PoseEstimationWrapper.Keypoint hip = bodyPoints[1];
        PoseEstimationWrapper.Keypoint knee = bodyPoints[2];

        Float kneeAngle = avgKneeAngle(kps);
        float torsoAngle = torsoAngleToVertical(kps);

        if (kneeAngle == null) {
            return false;
        }

        float bodyH = bbox[5];

        return kneeAngle < 120
                && hip.getY() > knee.getY() - 0.15f * bodyH
                && torsoAngle < 55;
    }

    private boolean isBend(PoseEstimationWrapper.Keypoint[] kps) {
        float[] bbox = bboxFromKeypoints(kps);
        if (bbox == null || bbox[5] <= 0) {
            return false;
        }

        Float kneeAngle = avgKneeAngle(kps);
        float torsoAngle = torsoAngleToVertical(kps);

        if (kneeAngle == null) {
            return false;
        }

        float flatRatio = bbox[4] / bbox[5];

        return torsoAngle > 40
                && torsoAngle < 75
                && kneeAngle > 130
                && flatRatio < 1.1f;
    }

    private boolean isRaiseHand(PoseEstimationWrapper.Keypoint[] kps) {
        float[] bbox = bboxFromKeypoints(kps);
        if (bbox == null) {
            return false;
        }

        float bodyH = bbox[5];

        boolean left = valid(kps[LEFT_WRIST])
                && valid(kps[LEFT_ELBOW])
                && valid(kps[LEFT_SHOULDER])
                && kps[LEFT_WRIST].getY() < kps[LEFT_SHOULDER].getY() - 0.05f * bodyH
                && kps[LEFT_ELBOW].getY() < kps[LEFT_SHOULDER].getY() + 0.10f * bodyH;

        boolean right = valid(kps[RIGHT_WRIST])
                && valid(kps[RIGHT_ELBOW])
                && valid(kps[RIGHT_SHOULDER])
                && kps[RIGHT_WRIST].getY() < kps[RIGHT_SHOULDER].getY() - 0.05f * bodyH
                && kps[RIGHT_ELBOW].getY() < kps[RIGHT_SHOULDER].getY() + 0.10f * bodyH;

        return left || right;
    }

    private PoseEstimationWrapper.Keypoint[] hipCenterKp(PoseEstimationWrapper.Keypoint[] kps) {
        PoseEstimationWrapper.Keypoint result = midpointKp(kps[LEFT_HIP], kps[RIGHT_HIP]);
        return new PoseEstimationWrapper.Keypoint[]{result};
    }

    private float[] hipCenterFloat(PoseEstimationWrapper.Keypoint[] kps) {
        return midpointFloat(kps[LEFT_HIP], kps[RIGHT_HIP]);
    }

    private float averageMotion(int startIdx, int count) {
        if (startIdx >= frames.size() || startIdx + count > frames.size()) {
            return 0;
        }

        float total = 0;
        int cnt = 0;

        int[] nameIndices = {NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP,
                LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE};

        for (int i = startIdx; i < startIdx + count - 1; i++) {
            PoseEstimationWrapper.Keypoint[] prev = frames.get(i).keypoints;
            PoseEstimationWrapper.Keypoint[] curr = frames.get(i + 1).keypoints;

            for (int idx : nameIndices) {
                PoseEstimationWrapper.Keypoint prevKp = prev[idx];
                PoseEstimationWrapper.Keypoint currKp = curr[idx];

                if (valid(prevKp) && valid(currKp)) {
                    total += keypointDist(prevKp, currKp);
                    cnt++;
                }
            }
        }

        return cnt > 0 ? total / cnt : 0;
    }

    private boolean isFallSequence() {
        if (frames.size() < MIN_FRAMES_FOR_FALL) {
            return false;
        }

        PoseEstimationWrapper.Keypoint[] firstKps = frames.get(0).keypoints;
        PoseEstimationWrapper.Keypoint[] lastKps = frames.get(frames.size() - 1).keypoints;

        float[] bboxLast = bboxFromKeypoints(lastKps);
        if (bboxLast == null || bboxLast[5] <= 0) {
            return false;
        }

        float bodyH = bboxLast[5];

        // Hip and head drop
        float[] firstHip = hipCenterFloat(firstKps);
        float[] lastHip = hipCenterFloat(lastKps);
        float firstNoseY = firstKps[NOSE].getY();
        float lastNoseY = lastKps[NOSE].getY();

        float hipDrop = lastHip[1] - firstHip[1];
        float headDrop = lastNoseY - firstNoseY;

        boolean fastDrop = hipDrop > 0.20f * bodyH || headDrop > 0.20f * bodyH;

        float torsoAngle = torsoAngleToVertical(lastKps);
        boolean torsoHorizontal = torsoAngle > 60;

        boolean boxFlat = bboxLast[4] / bboxLast[5] > 1.2f;

        int lastFramesCount = Math.min(10, frames.size());
        float avgMotion = averageMotion(frames.size() - lastFramesCount, lastFramesCount);
        boolean stillAfter = avgMotion < 0.03f * bodyH;

        return fastDrop && torsoHorizontal && boxFlat && stillAfter;
    }

    public String getLastAction() {
        return lastAction;
    }

    public void reset() {
        frames.clear();
        lastAction = ACTION_UNKNOWN;
    }
}