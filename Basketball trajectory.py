"""
Real-Time Basketball Trajectory Prediction System
Fully fixed for Python 3.11 + NumPy 2.x + protobuf conflicts.

Usage:  python basketball_trajectory.py --input video.mp4
"""



# ══════════════════════════════════════════════════════════════════
import os
#  PHASE 1 — REAL IMPORTS  (only reached after clean restart)
# ══════════════════════════════════════════════════════════════════
import cv2
import numpy as np
import argparse, math, warnings
from collections import deque

warnings.filterwarnings("ignore")

# --- MediaPipe (graceful fallback) ---
MEDIAPIPE_OK = False
try:
    import mediapipe as mp
    _test = mp.solutions.pose.Pose  # smoke-test
    mp_pose    = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    MEDIAPIPE_OK = True
    print("[INFO] MediaPipe: OK")
except Exception as e:
    print(f"[INFO] MediaPipe unavailable ({type(e).__name__}) — pose skeleton skipped")

# --- YOLOv8 ---
from ultralytics import YOLO

# ══════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════
TRAIL_LEN   = 22
PRED_FRAMES = 45
PROC_W      = 960
MIN_CONF    = 0.25
SPORTS_BALL = 32      # COCO class id

# BGR colour palette
C_CYAN   = (255, 230,  20)
C_GREEN  = ( 57, 255,  14)
C_ORANGE = (  0, 160, 255)
C_SKEL   = ( 80, 200, 255)
C_PRED   = (  0, 255, 160)
C_DIM    = (100, 100, 100)

MP_JOINTS = {
    "L_SHOULDER": 11, "R_SHOULDER": 12,
    "L_ELBOW":    13, "R_ELBOW":    14,
    "L_WRIST":    15, "R_WRIST":    16,
}

# ══════════════════════════════════════════════════════════════════
#  POSE MODEL  (lazy init)
# ══════════════════════════════════════════════════════════════════
_pose_inst = None

def _get_pose():
    global _pose_inst, MEDIAPIPE_OK
    if not MEDIAPIPE_OK:
        return None
    if _pose_inst is None:
        try:
            _pose_inst = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception as e:
            print(f"[WARN] Pose init failed: {e}")
            MEDIAPIPE_OK = False
    return _pose_inst

# ══════════════════════════════════════════════════════════════════
#  MODULE 1 — POSE DETECTION
# ══════════════════════════════════════════════════════════════════
def detect_pose(frame):
    pose = _get_pose()
    if pose is None:
        return {}, None
    try:
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        joints  = {}
        if results.pose_landmarks:
            h, w = frame.shape[:2]
            lm   = results.pose_landmarks.landmark
            for name, idx in MP_JOINTS.items():
                pt = lm[idx]
                if pt.visibility > 0.4:
                    joints[name] = (int(pt.x * w), int(pt.y * h))
        return joints, results
    except Exception:
        return {}, None

# ══════════════════════════════════════════════════════════════════
#  MODULE 2 — BALL DETECTION  (YOLOv8)
# ══════════════════════════════════════════════════════════════════
print("[INFO] Loading YOLOv8n...")
_yolo = YOLO("yolov8n.pt")

def detect_ball(frame):
    try:
        results   = _yolo(frame, verbose=False, conf=MIN_CONF, classes=[SPORTS_BALL])
        best_conf = -1
        best_pt   = None
        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == SPORTS_BALL:
                    c = float(box.conf[0])
                    if c > best_conf:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        best_pt   = ((x1+x2)//2, (y1+y2)//2)
                        best_conf = c
        return best_pt
    except Exception as e:
        print(f"[WARN] Ball detect error: {e}")
        return None

# ══════════════════════════════════════════════════════════════════
#  MODULE 3 — TRAJECTORY PREDICTION
# ══════════════════════════════════════════════════════════════════
def predict_trajectory(trail, n_future=PRED_FRAMES):
    if len(trail) < 5:
        return []
    pts = list(trail)
    ts  = np.arange(len(pts), dtype=np.float64)
    xs  = np.array([p[0] for p in pts], dtype=np.float64)
    ys  = np.array([p[1] for p in pts], dtype=np.float64)
    try:
        px = np.polyfit(ts, xs, 2)
        py = np.polyfit(ts, ys, 2)
    except Exception:
        return []
    fut    = np.arange(len(pts), len(pts) + n_future, dtype=np.float64)
    pred_x = np.polyval(px, fut).astype(int)
    pred_y = np.polyval(py, fut).astype(int)
    return list(zip(pred_x, pred_y))

# ══════════════════════════════════════════════════════════════════
#  MODULE 4 — GLOW DRAWING HELPERS
# ══════════════════════════════════════════════════════════════════
def glow_circle(img, center, r, color, thick=2, layers=3):
    for i in range(layers, 0, -1):
        ov = img.copy()
        cv2.circle(ov, center, r + (layers-i+1)*2, color, thick + (layers-i+1)*2)
        cv2.addWeighted(ov, 0.12*i, img, 1-0.12*i, 0, img)
    cv2.circle(img, center, r, color, thick)

def glow_poly(img, pts, color, thick=2, layers=3):
    if len(pts) < 2:
        return
    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    for i in range(layers, 0, -1):
        ov = img.copy()
        cv2.polylines(ov, [arr], False, color, thick + (layers-i+1)*2)
        cv2.addWeighted(ov, 0.12*i, img, 1-0.12*i, 0, img)
    cv2.polylines(img, [arr], False, color, thick)

# ══════════════════════════════════════════════════════════════════
#  MODULE 5 — DRAW OVERLAY
# ══════════════════════════════════════════════════════════════════
def draw_overlay(frame, joints, pose_res, trail, predicted, fps, fidx):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # ── Skeleton ──────────────────────────────────────────────────
    if MEDIAPIPE_OK and pose_res and getattr(pose_res, 'pose_landmarks', None):
        try:
            mp_drawing.draw_landmarks(
                frame, pose_res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=C_SKEL, thickness=2, circle_radius=3),
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(100, 180, 220), thickness=2))
        except Exception:
            pass
        for name in MP_JOINTS:
            if name in joints:
                glow_circle(frame, joints[name], 6, C_CYAN, thick=-1, layers=2)

    # ── Ball trail ────────────────────────────────────────────────
    tlist = list(trail)
    n     = max(len(tlist), 1)
    for i, pt in enumerate(tlist):
        t   = (i + 1) / n
        rad = max(3, int(9 * t))
        col = (0, int(130 * t), int(255 * t))
        cv2.circle(frame, pt, rad, col, -1)

    # ── Predicted arc ─────────────────────────────────────────────
    if len(predicted) >= 2:
        glow_poly(frame, predicted, C_PRED, thick=2, layers=3)
        # dashed dots along arc
        for i in range(0, len(predicted), 6):
            cv2.circle(frame, predicted[i], 3, C_GREEN, -1)
        glow_circle(frame, predicted[-1], 10, C_GREEN, thick=2, layers=2)

    # ── Current ball ──────────────────────────────────────────────
    if trail:
        glow_circle(frame, trail[-1], 12, C_ORANGE, thick=2, layers=3)

    # ── Metrics ───────────────────────────────────────────────────
    speed_txt = "SPEED : --"
    angle_txt = "ANGLE : --"
    if len(tlist) >= 2:
        p1, p2 = tlist[-2], tlist[-1]
        d      = math.hypot(p2[0]-p1[0], p2[1]-p1[1])
        speed_txt = f"SPEED : {d * fps:.0f} px/s"
    if len(tlist) >= 3:
        p1, p2 = tlist[-3], tlist[-1]
        dx, dy = p2[0]-p1[0], p1[1]-p2[1]
        if dx != 0 or dy != 0:
            angle_txt = f"ANGLE : {math.degrees(math.atan2(dy, dx)):.1f}\u00b0"

    # ── HUD panel ─────────────────────────────────────────────────
    pw2, ph2 = 275, 108
    ov = frame.copy()
    cv2.rectangle(ov, (8, 8), (8+pw2, 8+ph2), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.50, frame, 0.50, 0, frame)
    cv2.rectangle(frame, (8, 8), (8+pw2, 8+ph2), C_CYAN, 1)

    # corner brackets
    b = 14
    for (x, y), (sx, sy) in [
        ((8,8),(1,1)), ((8+pw2,8),(-1,1)),
        ((8,8+ph2),(1,-1)), ((8+pw2,8+ph2),(-1,-1))
    ]:
        cv2.line(frame, (x,y), (x+sx*b, y), C_CYAN, 2)
        cv2.line(frame, (x,y), (x, y+sy*b), C_CYAN, 2)

    cv2.putText(frame, "\u25cf TRAJECTORY PREDICT", (16, 30),  font, 0.42, C_CYAN,   1, cv2.LINE_AA)
    cv2.putText(frame, speed_txt,                   (16, 54),  font, 0.40, C_GREEN,  1, cv2.LINE_AA)
    cv2.putText(frame, angle_txt,                   (16, 76),  font, 0.40, C_ORANGE, 1, cv2.LINE_AA)
    plabel = "POSE  : ACTIVE" if MEDIAPIPE_OK else "POSE  : BALL-ONLY MODE"
    pcol   = C_GREEN if MEDIAPIPE_OK else C_DIM
    cv2.putText(frame, plabel,                      (16, 98),  font, 0.36, pcol,     1, cv2.LINE_AA)

    # frame counter
    cv2.putText(frame, f"FRAME {fidx:05d}",
                (w - 155, h - 12), font, 0.36, C_DIM, 1, cv2.LINE_AA)
    return frame

# ══════════════════════════════════════════════════════════════════
#  MODULE 6 — RELEASE DETECTION  (bonus)
# ══════════════════════════════════════════════════════════════════
class ReleaseDetector:
    def __init__(self, window=8):
        self.hist     = deque(maxlen=window)
        self.released = False

    def update(self, joints, fidx):
        wrist = joints.get("R_WRIST") or joints.get("L_WRIST")
        if wrist:
            self.hist.append(wrist)
        if self.released or len(self.hist) < 4:
            return self.released
        wl   = list(self.hist)
        vels = [math.hypot(wl[i][0]-wl[i-1][0], wl[i][1]-wl[i-1][1])
                for i in range(1, len(wl))]
        peak = max(vels)
        if peak > 8 and vels[-1] < peak * 0.55:
            self.released = True
            print(f"\n[INFO] Release detected at frame {fidx}")
        return self.released

# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Basketball Trajectory Prediction")
    ap.add_argument("--input",  default="video.mp4")
    ap.add_argument("--output", default="output.mp4")
    ap.add_argument("--width",  type=int, default=PROC_W)
    args = ap.parse_args()

    if not os.path.exists(args.input):
        print(f"\n[ERROR] File not found: '{args.input}'")
        print("  → Place your basketball video in the same folder and name it video.mp4")
        print("  → Or run:  python basketball_trajectory.py --input path/to/myvideo.mp4\n")
        sys.exit(1)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {args.input}")
        sys.exit(1)

    ow    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    oh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scale = args.width / ow
    pw, ph = args.width, int(oh * scale)

    print(f"\n{'='*60}")
    print(f" Input  : {args.input}  ({ow}x{oh} @ {fps:.1f}fps,  {total} frames)")
    print(f" Output : {args.output}  ({pw}x{ph})")
    print(f" Pose   : {'ACTIVE' if MEDIAPIPE_OK else 'SKIPPED (ball-only mode)'}")
    print(f"{'='*60}\n")

    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (pw, ph)
    )

    trail    = deque(maxlen=TRAIL_LEN)
    detector = ReleaseDetector()
    pred     = []

    for fidx in range(total if total > 0 else 999_999):
        ret, frame = cap.read()
        if not ret:
            break

        frame            = cv2.resize(frame, (pw, ph))
        joints, pose_res = detect_pose(frame)
        ball             = detect_ball(frame)

        if ball:
            trail.append(ball)

        # predict always (if no pose, release is never detected so we always predict)
        released = detector.update(joints, fidx)
        if released or not MEDIAPIPE_OK:
            pred = predict_trajectory(trail)

        frame = draw_overlay(frame, joints, pose_res, trail, pred, fps, fidx)
        writer.write(frame)

        if fidx % 10 == 0:
            pct = (fidx + 1) / max(total, 1) * 100
            bar = "\u2588" * int(pct / 5) + "\u2591" * (20 - int(pct / 5))
            print(f"\r  [{bar}] {pct:5.1f}%   frame {fidx+1:>5}/{total}", end="", flush=True)

    cap.release()
    writer.release()
    out_abs = os.path.abspath(args.output)
    print(f"\n\n{'='*60}")
    print(f" DONE!  Output saved to:")
    print(f" {out_abs}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()