"""04 | YOLOE 2-pass object segmentation + multi-view voting (Windows / CPU or CUDA)

설치 (Python 3.10~3.12 권장):
    python -m pip install -U "ultralytics>=8.4.0" open3d numpy scipy opencv-python
실행:
    python 04_object_detection.py
    python 04_object_detection.py --dataset "D:\\scan\\room" --no-show
    python 04_object_detection.py --dataset "D:\\scan\\room" --device 0

입력: rgb.mp4, depth/*.png, odometry.csv, reconstruction/03_cleanup.ply
      confidence/*.png (있으면 사용), camera_matrix.csv (odometry에 K가 없을 때)
1차: 전체 RGB에서 가구 탐지. 2차: 소지품 전체 탐지 + 가구 ROI 확대 + 격자 확대.
각 단계 모두 instance mask -> 깊이 -> 원본 3D 좌표 -> 객체 연결/프레임 투표.
가구와 소지품 track은 별개로 유지. 동일 프레임 중복 검출은 한 표로 집계.
최종 3D 점은 03_cleanup.ply에서만 가져온다. 메쉬 생성/점 이동은 하지 않는다.

출력 (dataset/): 04_objects/*.ply, 04_objects_original_color.ply,
04_objects_class_color.ply, 04_object_labels.npz, 04_object_report.csv,
04_detection_debug/ (2D 확인 영상, 후보 통계, 실행 설정).
기존 05_vizualize.py / 06_merge.py 출력 형식과 호환한다.
IND_pipeline.py는 04 코드를 내부에 포함하므로 이 파일을 별도로 실행해야 한다.
master_view_with_mesh.py는 별도 원본 뷰이며 이 코드의 탐지 결과를 자동 로드하지 않는다.

조절 시작점: FRAME_STRIDE, PASS2_IMGSZ, GRID_EVERY, SMALL_CLASSES.
2차 클래스가 개인 소유 여부를 판별하지는 않는다. 제거 대상 선택은 후속 단계.
03에서 이미 제거된 물건의 점은 이 코드로 복원할 수 없다.
처음 실행 시 모델/텍스트 인코더 다운로드가 필요하다.
문서: https://docs.ultralytics.com/models/yoloe/
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

# ======================== 사용자 설정 ========================
DATASET_DIR = r""
MODEL_NAME = "yoloe-26s-seg.pt"
DEVICE = "auto"                  # auto / cpu / 0 (CUDA GPU)
FRAME_STRIDE = 15                 # 작은 물건 관측 부족 시 5~10
START_FRAME = 0
END_FRAME = None
SHOW_RESULT = True
POINT_SIZE = 3.0

LARGE_CLASSES = [
    "desk", "table", "chair", "sofa", "bed", "cabinet", "shelf",
    "wardrobe", "refrigerator", "washing machine", "television", "printer",
]
SMALL_CLASSES = [
    "monitor", "laptop", "keyboard", "computer mouse", "tablet", "cell phone",
    "headphones", "remote control", "backpack", "handbag", "suitcase", "box",
    "book", "notebook", "document", "wallet", "eyeglasses", "bottle", "cup",
    "bowl", "plate", "shoe", "slipper", "hat", "jacket", "towel", "pillow",
    "stuffed toy", "desk lamp", "fan", "trash can", "potted plant",
]
# 의미가 같은 표현만 통합. table/desk는 형태가 다를 수 있어 투표 결과를 유지.
LABEL_ALIASES = {"computer mouse": "mouse", "cell phone": "phone", "desk lamp": "lamp"}
CONFIDENCE_LARGE = 0.25
CONFIDENCE_SMALL = 0.20
PASS1_IMGSZ = 768
PASS2_IMGSZ = 1024
MAX_DETECTIONS_PER_CALL = 100
ROI_PADDING = 0.12
MAX_FURNITURE_ROIS = 2
GRID_EVERY = 3                    # 2차 샘플 3회마다 전체를 겹치는 2x2 영역으로 탐색
GRID_OVERLAP = 0.20
MIN_CROP_SIDE_PX = 128
MASK_DUPLICATE_IOM = 0.80

DEPTH_SCALE = 1000.0
MIN_DEPTH_M = 0.20
MAX_DEPTH_M = 4.00                # 기존 01 reconstruction과 맞춤
CONFIDENCE_MIN = 1
INTRINSIC_REFERENCE_MODE = "auto" # 기존 01과 동일. video / swapped / auto
RGB_ROTATE_CLOCKWISE = True      # 탐지용만 회전. mask는 원래 RGB 좌표로 돌려놓음
MIN_DEPTH_PIXELS = {"large": 30, "small": 8}
DEPTH_CLUSTER_GAP_M = 0.06
MIN_DEPTH_COMPONENT_RATIO = 0.35
DEPTH_TOLERANCE_M = 0.025
DEPTH_TOLERANCE_PER_M = 0.010

TRACK_VOXEL_M = {"large": 0.025, "small": 0.010}
TRACK_DISTANCE_M = {"large": 0.045, "small": 0.018}
MIN_TRACK_OVERLAP = {"large": 0.25, "small": 0.35}
MIN_SUPPORT_FRAMES = {"large": 3, "small": 2}
MIN_LABEL_AGREEMENT = 0.50
MIN_VISIBLE_SUPPORT_RATIO = 0.20
VIEW_POSITION_BIN_M = 0.10
VIEW_ANGLE_BIN_DEG = 15.0
MIN_VIEW_BINS = 1                # 2로 올리면 다른 시점에서도 확인된 객체만 남김
MAX_GUIDE_POINTS = 12000
MAX_VISIBILITY_POINTS = 180
VISIBILITY_MIN_POINTS = 6
VISIBILITY_MIN_FRACTION = 0.15

# 작은 물건은 가까운 guide + 여러 mask의 지지가 있는 점만 배정한다.
ASSIGN_RADIUS_M = {"large": 0.065, "small": 0.025}
MIN_POINT_SUPPORT = {"large": 2, "small": 2}
MIN_POINT_MASK_RATIO = {"large": 0.45, "small": 0.55}
MIN_FINAL_POINTS = {"large": 80, "small": 15}
SAVE_DEBUG_EVERY = 10
RANDOM_SEED = 42
# ============================================================


def log(message):
    print(message, flush=True)


def label_name(value):
    value = str(value).strip().lower()
    return LABEL_ALIASES.get(value, value)


def cloud(points, colors=None):
    result = o3d.geometry.PointCloud()
    result.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if colors is not None:
        result.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    return result


def downsample(points, voxel, limit=MAX_GUIDE_POINTS):
    points = np.asarray(cloud(points).voxel_down_sample(voxel).points)
    if len(points) > limit:
        points = points[np.linspace(0, len(points) - 1, limit, dtype=int)]
    return points.copy()


def read_image(path):
    # Windows 한글 경로 지원
    result = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if result is None:
        raise RuntimeError(f"이미지 읽기 실패: {path}")
    return result[..., 0] if result.ndim == 3 else result


def png_map(folder):
    result = {}
    for path in sorted(folder.glob("*.png")):
        try:
            index = int(path.stem)
        except ValueError:
            continue
        if index in result:
            raise ValueError(f"중복 frame PNG: {path}")
        result[index] = path
    return result


def load_odometry(path):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        def col(*names, required=True):
            for name in names:
                if name in fields:
                    return fields[name]
            if required:
                raise ValueError(f"odometry column 없음: {names}")
            return None
        xyz = [col(a, "t" + a, "position." + a, "position_" + a, "pos_" + a) for a in "xyz"]
        qs = [col("q" + a, "orientation." + a, "orientation_" + a, "rot_" + a) for a in "xyzw"]
        framecol = col("frame", "frame_id", "frameid", "index", required=False)
        ks = [col(a, required=False) for a in ("fx", "fy", "cx", "cy")]
        for row_id, row in enumerate(reader):
            frame_id = int(float(row[framecol])) if framecol else row_id
            if frame_id in records:
                raise ValueError(f"중복 odometry frame_id={frame_id}")
            translation = np.array([float(row[k]) for k in xyz])
            q = np.array([float(row[k]) for k in qs])
            if not np.isfinite(np.r_[translation, q]).all() or np.linalg.norm(q) < 1e-9:
                raise ValueError(f"유효하지 않은 pose: frame={frame_id}")
            x, y, z, w = q / np.linalg.norm(q)
            rotation = np.array([
                [1-2*y*y-2*z*z, 2*x*y-2*z*w, 2*x*z+2*y*w],
                [2*x*y+2*z*w, 1-2*x*x-2*z*z, 2*y*z-2*x*w],
                [2*x*z-2*y*w, 2*y*z+2*x*w, 1-2*x*x-2*y*y],
            ])
            intrinsic = None
            if all(ks):
                try:
                    values = np.array([float(row[k]) for k in ks])
                    if np.isfinite(values).all() and np.all(values[:2] > 0):
                        intrinsic = values
                except ValueError:
                    pass
            records[frame_id] = dict(R=rotation, t=translation, K_raw=intrinsic)
    if not records:
        raise ValueError("odometry가 비어 있습니다.")
    return records


def scale_intrinsic(raw, ref_width, ref_height, depth_width, depth_height):
    return raw * np.array([depth_width/ref_width, depth_height/ref_height,
                          depth_width/ref_width, depth_height/ref_height])


def intrinsic_score(params, width, height):
    fx, fy, cx, cy = params
    if fx <= 0 or fy <= 0 or not (0 < cx < width and 0 < cy < height):
        return np.inf
    return (abs(cx/width-0.5) + abs(cy/height-0.5)
            + 10*(not 0.2 <= fx/width <= 4) + 10*(not 0.2 <= fy/height <= 4))


@dataclass
class Frame:
    index: int
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray
    depth_path: Path
    confidence_path: Path | None
    shape: tuple[int, int]
    view_bin: tuple


def camera_bin(rotation, translation):
    # 거의 동일한 위치/방향의 연속 프레임들이 class vote를 독점하지 않도록 묶는다.
    direction = rotation[:, 2]
    yaw = np.arctan2(direction[0], direction[2])
    pitch = np.arcsin(np.clip(direction[1], -1, 1))
    return tuple(np.floor(translation/VIEW_POSITION_BIN_M).astype(int)) + tuple(
        np.floor(np.degrees([yaw, pitch])/VIEW_ANGLE_BIN_DEG).astype(int))


def prepare_frames(dataset):
    if FRAME_STRIDE < 1:
        raise ValueError("FRAME_STRIDE는 1 이상이어야 합니다.")
    for required in (dataset/"rgb.mp4", dataset/"depth", dataset/"odometry.csv",
                     dataset/"reconstruction"/"03_cleanup.ply"):
        if not required.exists():
            raise FileNotFoundError(required)
    cap = cv2.VideoCapture(str(dataset/"rgb.mp4"))
    try:
        if not cap.isOpened():
            raise RuntimeError("rgb.mp4 열기 실패")
        width, height = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    depths = png_map(dataset/"depth")
    confidences = png_map(dataset/"confidence")
    poses = load_odometry(dataset/"odometry.csv")
    fallback = None
    if (dataset/"camera_matrix.csv").exists():
        matrix = np.loadtxt(dataset/"camera_matrix.csv", delimiter=",").reshape(3, 3)
        fallback = matrix[[0, 1, 0, 1], [0, 1, 2, 2]]
    eligible = [i for i in sorted(poses) if i in depths and 0 <= i < count
                and i >= START_FRAME and (END_FRAME is None or i <= END_FRAME)
                and i % FRAME_STRIDE == 0]
    if confidences and CONFIDENCE_MIN > 0:
        eligible = [i for i in eligible if i in confidences]
    elif CONFIDENCE_MIN > 0:
        log("[WARN] confidence PNG 없음: 유효 깊이만 사용합니다.")
    if not eligible:
        raise RuntimeError("RGB/pose/depth가 대응되는 선택 프레임이 없습니다.")
    first = eligible[0]
    dh, dw = read_image(depths[first]).shape
    # 01과 동일하게 첫 유효 intrinsic으로 reference orientation을 결정한다.
    raw = next((p['K_raw'] for p in poses.values() if p['K_raw'] is not None), fallback)
    if raw is None:
        raise RuntimeError("odometry 또는 camera_matrix.csv에 카메라 intrinsic이 필요합니다.")
    mode = INTRINSIC_REFERENCE_MODE
    if mode == "auto":
        a = intrinsic_score(scale_intrinsic(raw, width, height, dw, dh), dw, dh)
        b = intrinsic_score(scale_intrinsic(raw, height, width, dw, dh), dw, dh)
        mode = "swapped" if b + 1e-9 < a else "video"
    if mode not in ("video", "swapped"):
        raise ValueError("INTRINSIC_REFERENCE_MODE: auto / video / swapped")
    rw, rh = (width, height) if mode == "video" else (height, width)
    frames = {}
    for i in eligible:
        p = poses[i]
        raw = p['K_raw'] if p['K_raw'] is not None else fallback
        if raw is None:
            raise RuntimeError(f"frame {i}: intrinsic 없음")
        k = scale_intrinsic(raw, rw, rh, dw, dh)
        if not np.isfinite(intrinsic_score(k, dw, dh)):
            raise ValueError(f"frame {i}: intrinsic orientation 확인 필요: {k}")
        frames[i] = Frame(i, p['R'], p['t'], k, depths[i], confidences.get(i),
                          (dh, dw), camera_bin(p['R'], p['t']))
    log(f"[INPUT] frames={len(frames)} | K reference={mode} | depth={dw}x{dh}")
    return frames


def load_depth(frame):
    raw = read_image(frame.depth_path)
    if raw.shape != frame.shape:
        raise ValueError(f"depth shape 변화: frame {frame.index}")
    result = raw.astype(np.float32)/DEPTH_SCALE
    valid = np.isfinite(result) & (result >= MIN_DEPTH_M) & (result <= MAX_DEPTH_M)
    if frame.confidence_path is not None and CONFIDENCE_MIN > 0:
        confidence = read_image(frame.confidence_path)
        if confidence.shape != result.shape:
            raise ValueError(f"depth/confidence shape 불일치: frame {frame.index}")
        valid &= confidence >= CONFIDENCE_MIN
    result[~valid] = 0
    return result


def selected_rgb(dataset, frames):
    cap = cv2.VideoCapture(str(dataset/"rgb.mp4"))
    seen = set()
    try:
        if not cap.isOpened():
            raise RuntimeError("rgb.mp4 열기 실패")
        for i in range(max(frames)+1):
            if not cap.grab():
                break
            if i in frames:
                ok, image = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"RGB 디코딩 실패: frame {i}")
                seen.add(i)
                yield frames[i], image
    finally:
        cap.release()
    if seen != set(frames):
        raise RuntimeError("RGB 영상이 예상 프레임 전에 끝났습니다.")


def backproject(mask, depth, frame):
    ys, xs = np.nonzero(mask & (depth > 0))
    z = depth[ys, xs]
    fx, fy, cx, cy = frame.K
    camera = np.column_stack(((xs-cx)*z/fx, (ys-cy)*z/fy, z))
    return camera @ frame.R.T + frame.t


def project_visible(points, frame, depth):
    camera = (points-frame.t) @ frame.R
    z = camera[:, 2]
    fx, fy, cx, cy = frame.K
    safe_z = np.maximum(z, 1e-9)
    # clip before conversion so out-of-range projections cannot overflow int32.
    xs = np.rint(np.clip(camera[:, 0]*fx/safe_z+cx, -1e7, 1e7)).astype(np.int32)
    ys = np.rint(np.clip(camera[:, 1]*fy/safe_z+cy, -1e7, 1e7)).astype(np.int32)
    h, w = depth.shape
    inside = (z >= MIN_DEPTH_M) & (z <= MAX_DEPTH_M) & (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    ids = np.flatnonzero(inside)
    measured = depth[ys[ids], xs[ids]]
    good = (measured > 0) & (np.abs(measured-z[ids]) <= DEPTH_TOLERANCE_M+DEPTH_TOLERANCE_PER_M*z[ids])
    ids = ids[good]
    return ids, ys[ids], xs[ids]


def corrected_rgb(image):
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE) if RGB_ROTATE_CLOCKWISE else image


def mask_to_depth(mask, frame, original_shape):
    if RGB_ROTATE_CLOCKWISE:
        mask = cv2.rotate(mask.astype(np.uint8), cv2.ROTATE_90_COUNTERCLOCKWISE)
    # 모든 crop mask는 predict에서 전체 화면 좌표로 복원된 상태다.
    # 메모리 절약을 위해 depth 해상도의 전체 화면 mask를 받을 수도 있다.
    dh, dw = frame.shape
    return cv2.resize(mask.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0


def depth_component(mask, depth, stage):
    valid = mask & (depth > 0)
    if valid.sum() < MIN_DEPTH_PIXELS[stage]:
        return None
    # 마스크가 배경 벽을 포함한 경우 깊이 간격으로 분리. 가장 큰 층만 지지점으로 사용.
    values = np.sort(depth[valid])
    split = np.r_[0, np.flatnonzero(np.diff(values) > DEPTH_CLUSTER_GAP_M)+1, len(values)]
    a = int(np.argmax(np.diff(split)))
    lo, hi = split[a], split[a+1]
    if (hi-lo)/len(values) < MIN_DEPTH_COMPONENT_RATIO:
        return None
    valid &= (depth >= values[lo]-1e-5) & (depth <= values[hi-1]+1e-5)
    if valid.sum() < MIN_DEPTH_PIXELS[stage]:
        return None
    return valid


def clipped_roi(box, width, height, padding=ROI_PADDING):
    x1, y1, x2, y2 = map(float, box)
    dx, dy = (x2-x1)*padding, (y2-y1)*padding
    return (max(0, int(x1-dx)), max(0, int(y1-dy)),
            min(width, int(np.ceil(x2+dx))), min(height, int(np.ceil(y2+dy))))


def crop_windows(width, height, furniture_boxes, grid):
    windows = []
    boxes = sorted(furniture_boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
    for box in boxes[:MAX_FURNITURE_ROIS]:
        windows.append(clipped_roi(box, width, height))
    if grid:
        tw, th = int(np.ceil(width/(2-GRID_OVERLAP))), int(np.ceil(height/(2-GRID_OVERLAP)))
        for y in (0, height-th):
            for x in (0, width-tw):
                windows.append((x, y, x+tw, y+th))
    result = []
    for box in windows:
        x1, y1, x2, y2 = box
        if min(x2-x1, y2-y1) < MIN_CROP_SIDE_PX:
            continue
        if (x2-x1)*(y2-y1) > 0.92*width*height or box in result:
            continue
        result.append(box)
    return result


class Detector:
    def __init__(self, device):
        from ultralytics import YOLOE
        import torch
        self.model = YOLOE(MODEL_NAME)
        self.device = ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        log(f"[MODEL] {MODEL_NAME} | device={self.device}")

    def set_stage(self, stage):
        self.stage = stage
        self.model.set_classes(LARGE_CLASSES if stage == "large" else SMALL_CLASSES)

    def predict(self, image, window=None):
        h, w = image.shape[:2]
        x1, y1, x2, y2 = window or (0, 0, w, h)
        crop = image[y1:y2, x1:x2]
        result = self.model.predict(
            source=crop, imgsz=PASS1_IMGSZ if self.stage == "large" else PASS2_IMGSZ,
            conf=CONFIDENCE_LARGE if self.stage == "large" else CONFIDENCE_SMALL,
            max_det=MAX_DETECTIONS_PER_CALL, device=self.device, retina_masks=True,
            verbose=False, save=False,
        )[0]
        if result.masks is None or result.boxes is None:
            return []
        masks = result.masks.data.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        observations = []
        for mask, box, cls, conf in zip(masks, boxes, classes, confs):
            local = cv2.resize(mask, (x2-x1, y2-y1), interpolation=cv2.INTER_NEAREST) > 0.5
            # crop 경계에서 잘린 객체는 전체 물건의 label vote보다 낮은 가중치.
            cut = bool((x1 > 0 and local[:, :2].any()) or (x2 < w and local[:, -2:].any())
                       or (y1 > 0 and local[:2].any()) or (y2 < h and local[-2:].any()))
            full = np.zeros((h, w), dtype=bool)
            full[y1:y2, x1:x2] = local
            mh, mw = getattr(self, "mask_shape", (h, w))
            full = cv2.resize(full.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST) > 0
            observations.append(dict(label=label_name(result.names[int(cls)]), confidence=float(conf),
                                     mask=full, box=box+np.array([x1, y1, x1, y1]),
                                     quality=0.65 if cut else 1.0))
        return observations


@dataclass
class Observation:
    frame_id: int
    label: str
    confidence: float
    weight: float
    points: np.ndarray
    packed_mask: np.ndarray


@dataclass
class Track:
    id: int
    stage: str
    points: np.ndarray
    views: dict[int, Observation] = field(default_factory=dict)
    cooccurs: set[int] = field(default_factory=set)
    votes: dict[str, float] = field(default_factory=dict)
    label: str = "unknown"
    visible_frames: int = 0
    support_ratio: float = 0.0
    agreement: float = 0.0
    view_bins: int = 0
    rejection: str = ""


def unpack(observation, shape):
    return np.unpackbits(observation.packed_mask, count=shape[0]*shape[1]).reshape(shape).astype(bool)


def deduplicate_frame(detections):
    # Crop와 전체 이미지의 중복은 한 객체 관측으로 합친다. 합친 뒤 한 표.
    kept = []
    for detection in sorted(detections, key=lambda d: d['confidence']*d['quality'], reverse=True):
        mask = detection['mask']
        if not mask.any():
            continue
        duplicate = None
        for previous in kept:
            other = previous['mask']
            intersection = np.count_nonzero(mask & other)
            overlap = intersection/max(1, min(mask.sum(), other.sum()))
            iou = intersection/max(1, np.count_nonzero(mask | other))
            same_label = detection['label'] == previous['label']
            if (same_label and overlap >= MASK_DUPLICATE_IOM) or (not same_label and iou >= 0.80):
                duplicate = previous
                break
        if duplicate is None:
            kept.append(detection.copy())
        else:
            duplicate['mask'] = duplicate['mask'] | mask
    return kept


def track_score(points_a, points_b, stage, same_label=True):
    if len(points_a) == 0 or len(points_b) == 0:
        return -1.0
    min_a, max_a = points_a.min(0), points_a.max(0)
    min_b, max_b = points_b.min(0), points_b.max(0)
    radius = TRACK_DISTANCE_M[stage]
    if np.linalg.norm(np.maximum(np.maximum(min_a-max_b, min_b-max_a), 0)) > radius:
        return -1.0
    distance_a = cKDTree(points_b).query(points_a, workers=1)[0]
    distance_b = cKDTree(points_a).query(points_b, workers=1)[0]
    ab, ba = np.mean(distance_a <= radius), np.mean(distance_b <= radius)
    overlap = float(min(ab, ba))
    required = MIN_TRACK_OVERLAP[stage] + (0 if same_label else 0.15)
    if overlap < required:
        return -1.0
    return overlap + 0.03*same_label


def associate_frame(observations, tracks, stage, next_id):
    # 프레임 안에서 1:1 대응. 옆에 놓인 같은 종류 두 물건이 한 track에 들어가지 않음.
    active = [t for t in tracks if t.stage == stage]
    scores = np.full((len(observations), len(active)), -1.0)
    for i, obs in enumerate(observations):
        for j, tr in enumerate(active):
            scores[i, j] = track_score(obs.points, tr.points, stage, obs.label == tr.label)
    assignments = {}
    if scores.size:
        rows, cols = linear_sum_assignment(-scores)
        assignments = {int(i): active[j] for i, j in zip(rows, cols) if scores[i, j] >= 0}
    used = []
    for i, obs in enumerate(observations):
        tr = assignments.get(i)
        if tr is None:
            tr = Track(next_id, stage, obs.points.copy(), label=obs.label)
            tracks.append(tr)
            next_id += 1
        else:
            tr.points = downsample(np.vstack([tr.points, obs.points]), TRACK_VOXEL_M[stage])
        tr.views[obs.frame_id] = obs
        used.append(tr)
    for tr in used:
        tr.cooccurs.update(other.id for other in used if other.id != tr.id)
    return next_id


def update_votes(track, frames):
    bins = defaultdict(dict)
    for frame_id, obs in track.views.items():
        group = bins[frames[frame_id].view_bin]
        group[obs.label] = max(group.get(obs.label, 0.0), obs.weight)
    votes = defaultdict(float)
    for group in bins.values():
        # 한 시점 bin의 총 기여를 최대 한 표 크기로 정규화.
        scale = max(group.values())/max(sum(group.values()), 1e-9)
        for label, score in group.items():
            votes[label] += score*scale
    track.votes = dict(votes)
    track.label = max(votes, key=votes.get) if votes else "unknown"
    track.agreement = votes.get(track.label, 0)/max(sum(votes.values()), 1e-9)
    track.view_bins = len(bins)


def merge_tracks(tracks, frames):
    # 동시에 서로 다른 물건으로 관측된 track 쌍은 사후 병합하지 않는다.
    changed = True
    while changed:
        changed = False
        for a in tracks:
            update_votes(a, frames)
        for i, a in enumerate(tracks):
            for j in range(i+1, len(tracks)):
                b = tracks[j]
                if a.stage != b.stage or b.id in a.cooccurs or a.id in b.cooccurs:
                    continue
                if set(a.views) & set(b.views):
                    continue
                if track_score(a.points, b.points, a.stage, a.label == b.label) < 0.65:
                    continue
                a.views.update(b.views)
                a.points = downsample(np.vstack([a.points, b.points]), TRACK_VOXEL_M[a.stage])
                a.cooccurs |= b.cooccurs
                for t in tracks:
                    if b.id in t.cooccurs:
                        t.cooccurs.discard(b.id)
                        t.cooccurs.add(a.id)
                del tracks[j]
                changed = True
                break
            if changed:
                break
    for tr in tracks:
        update_votes(tr, frames)
    return tracks


def debug_image(image, detections, windows, path):
    output = image.copy()
    for box in windows:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(output, (x1, y1), (x2, y2), (200, 100, 20), 1)
    for item in detections:
        display_mask = cv2.resize(item['mask'].astype(np.uint8), (image.shape[1], image.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(display_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, (50, 220, 50), 2)
        x, y = map(int, item['box'][:2])
        cv2.putText(output, f"{item['label']} {item['confidence']:.2f}", (x, max(15, y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 230), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", output)
    if not ok:
        raise RuntimeError("debug 이미지 인코딩 실패")
    encoded.tofile(path)


def detect_two_pass(dataset, frames, detector, debug_dir):
    tracks, rois = [], {}
    next_id = 0
    for stage in ("large", "small"):
        detector.set_stage(stage)
        log(f"[PASS {'1' if stage == 'large' else '2'}] {stage}")
        for n, (frame, original) in enumerate(selected_rgb(dataset, frames)):
            depth = load_depth(frame)
            image = corrected_rgb(original)
            h, w = image.shape[:2]
            detector.mask_shape = (frame.shape[1], frame.shape[0]) if RGB_ROTATE_CLOCKWISE else frame.shape
            detections = detector.predict(image)
            windows = []
            if stage == "small":
                windows = crop_windows(w, h, rois.get(frame.index, []),
                                       GRID_EVERY > 0 and n % GRID_EVERY == 0)
                for window in windows:
                    detections.extend(detector.predict(image, window))
            detections = deduplicate_frame(detections)
            if stage == "large":
                rois[frame.index] = [d['box'] for d in detections]
            observations = []
            for d in detections:
                mask = mask_to_depth(d['mask'], frame, original.shape[:2])
                valid = depth_component(mask, depth, stage)
                if valid is None:
                    continue
                quality = np.sqrt(np.count_nonzero(valid)/max(1, np.count_nonzero(mask)))
                points = downsample(backproject(valid, depth, frame), TRACK_VOXEL_M[stage])
                observations.append(Observation(frame.index, d['label'], d['confidence'],
                    d['confidence']*d['quality']*quality, points, np.packbits(valid)))
            next_id = associate_frame(observations, tracks, stage, next_id)
            if SAVE_DEBUG_EVERY > 0 and n % SAVE_DEBUG_EVERY == 0:
                debug_image(image, detections, windows, debug_dir/f"{stage}_{frame.index:06d}.jpg")
            log(f"  frame={frame.index:06d} ({n+1}/{len(frames)}) | observations={len(observations)} | tracks={len(tracks)}")
    return merge_tracks(tracks, frames)


def verify_tracks(tracks, frames):
    probes = [t.points[np.linspace(0, len(t.points)-1, min(MAX_VISIBILITY_POINTS, len(t.points)), dtype=int)]
              for t in tracks]
    visible = [set() for _ in tracks]
    for frame in frames.values():
        depth = load_depth(frame)
        for i, points in enumerate(probes):
            ids, _, _ = project_visible(points, frame, depth)
            if len(ids) >= VISIBILITY_MIN_POINTS and len(ids)/len(points) >= VISIBILITY_MIN_FRACTION:
                visible[i].add(frame.index)
    retained = []
    for t, visibility in zip(tracks, visible):
        # 검출된 프레임은 관측 가능 분모에 반드시 포함한다.
        visibility.update(t.views)
        t.visible_frames = len(visibility)
        t.support_ratio = len(t.views)/max(1, t.visible_frames)
        if len(t.views) < MIN_SUPPORT_FRAMES[t.stage]:
            t.rejection = "insufficient_frames"
        elif t.view_bins < MIN_VIEW_BINS:
            t.rejection = "insufficient_view_bins"
        elif t.agreement < MIN_LABEL_AGREEMENT:
            t.rejection = "ambiguous_label"
        elif t.support_ratio < MIN_VISIBLE_SUPPORT_RATIO:
            t.rejection = "low_visible_support_ratio"
        else:
            retained.append(t)
        log(f"[VOTE] {t.id} {t.label} | frames={len(t.views)}/{t.visible_frames} | label={t.agreement:.2f} | {t.rejection or 'keep'}")
    return retained


def load_source(dataset):
    path = dataset/"reconstruction"/"03_cleanup.ply"
    source = o3d.io.read_point_cloud(str(path))
    points = np.asarray(source.points)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("03_cleanup.ply가 비었거나 유효하지 않은 좌표를 포함합니다.")
    colors = np.asarray(source.colors) if source.has_colors() else np.full_like(points, 0.65)
    return source, points, colors


def assign_source(points, tracks, frames):
    owners = np.full(len(points), -1, dtype=np.int32)
    distances = np.full(len(points), np.inf, dtype=np.float32)
    best_scores = np.full(len(points), -1, dtype=np.float32)
    best_priority = np.full(len(points), -1, dtype=np.int8)
    for ti, tr in enumerate(tracks):
        radius = ASSIGN_RADIUS_M[tr.stage]
        lower, upper = tr.points.min(0)-radius, tr.points.max(0)+radius
        ids = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
        tree = cKDTree(tr.points)
        dist = tree.query(points[ids], workers=1)[0]
        keep = dist <= radius
        ids, dist = ids[keep], dist[keep]
        hits = np.zeros(len(ids), dtype=np.int32)
        observed = np.zeros(len(ids), dtype=np.int32)
        weights = np.zeros(len(ids), dtype=np.float32)
        for fid, obs in tr.views.items():
            frame = frames[fid]
            depth = load_depth(frame)
            # 큰 장면도 한 번에 투영할 임시 메모리를 제한.
            mask = unpack(obs, frame.shape)
            for start in range(0, len(ids), 100000):
                valid, ys, xs = project_visible(points[ids[start:start+100000]], frame, depth)
                valid = valid+start
                observed[valid] += 1
                selected = valid[mask[ys, xs]]
                hits[selected] += 1
                weights[selected] += obs.weight
        ratio = hits/np.maximum(observed, 1)
        keep = (hits >= MIN_POINT_SUPPORT[tr.stage]) & (ratio >= MIN_POINT_MASK_RATIO[tr.stage])
        if np.count_nonzero(keep) < MIN_FINAL_POINTS[tr.stage]:
            tr.rejection = "insufficient_03_points"
            continue
        ids, dist = ids[keep], dist[keep]
        score = weights[keep]/np.maximum(observed[keep], 1) + 0.1*(1-dist/max(radius, 1e-9))
        priority = 1 if tr.stage == "small" else 0
        improve = (priority > best_priority[ids]) | ((priority == best_priority[ids]) & (score > best_scores[ids]))
        chosen = ids[improve]
        owners[chosen], distances[chosen] = ti, dist[improve]
        best_scores[chosen], best_priority[chosen] = score[improve], priority
        log(f"[ASSIGN] {tr.label} | multi-frame supported points={len(ids):,}")
    # 충돌 처리 후 너무 작은 조각만 남은 track은 저장 대상에서 제외한다.
    for ti, tr in enumerate(tracks):
        count = np.count_nonzero(owners == ti)
        if count < MIN_FINAL_POINTS[tr.stage]:
            tr.rejection = "insufficient_03_points_after_competition"
            bad = owners == ti
            owners[bad], distances[bad] = -1, np.inf
    return owners, distances


REPORT_FIELDS = ["label", "instance_id", "track_id", "support_frames", "mean_confidence",
                 "class_votes", "fused_point_count", "point_count", "mean_snap_distance_m",
                 "p95_snap_distance_m", "center_x", "center_y", "center_z", "extent_x",
                 "extent_y", "extent_z", "first_frame", "last_frame", "file_path",
                 "stage", "visible_frames", "support_ratio", "label_agreement", "view_bins"]


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_ply(path, points, colors):
    if not o3d.io.write_point_cloud(str(path), cloud(points, colors), write_ascii=False):
        raise IOError(f"PLY 저장 실패: {path}")


def save_results(dataset, staging, source_points, source_colors, tracks, owners, distances):
    objdir = staging/"04_objects"
    objdir.mkdir()
    counts = defaultdict(int)
    rng = np.random.default_rng(RANDOM_SEED)
    palette = {name: rng.uniform(0.15, 0.95, 3) for name in sorted({t.label for t in tracks})}
    rows, source_ids, object_ids, names, class_colors = [], [], [], [], []
    for ti, tr in enumerate(tracks):
        ids = np.flatnonzero(owners == ti)
        if len(ids) < MIN_FINAL_POINTS[tr.stage]:
            continue
        instance = counts[tr.label]
        counts[tr.label] += 1
        safe = "_".join(tr.label.replace("/", " ").replace("\\", " ").split())
        name = f"{safe}_{instance:02d}"
        pts = source_points[ids]
        write_ply(objdir/f"{name}.ply", pts, source_colors[ids])
        center = (pts.min(0)+pts.max(0))/2
        extent = np.ptp(pts, axis=0)
        votes = ";".join(f"{k}:{v:.3f}" for k, v in sorted(tr.votes.items(), key=lambda x: -x[1]))
        row = dict(label=tr.label, instance_id=instance, track_id=tr.id,
                   support_frames=len(tr.views), mean_confidence=float(np.mean([v.confidence for v in tr.views.values()])),
                   class_votes=votes, fused_point_count=len(tr.points), point_count=len(ids),
                   mean_snap_distance_m=float(distances[ids].mean()),
                   p95_snap_distance_m=float(np.percentile(distances[ids], 95)),
                   first_frame=min(tr.views), last_frame=max(tr.views),
                   file_path=str(dataset/"04_objects"/f"{name}.ply"), stage=tr.stage,
                   visible_frames=tr.visible_frames, support_ratio=tr.support_ratio,
                   label_agreement=tr.agreement, view_bins=tr.view_bins)
        row.update({f"center_{a}": float(center[i]) for i, a in enumerate("xyz")})
        row.update({f"extent_{a}": float(extent[i]) for i, a in enumerate("xyz")})
        object_ids.append(np.full(len(ids), len(rows), dtype=np.int32))
        rows.append(row)
        source_ids.append(ids)
        names.extend([name]*len(ids))
        class_colors.append(np.tile(palette[tr.label], (len(ids), 1)))
    if not rows:
        raise RuntimeError("최종 객체가 0개입니다. 04_detection_debug의 mask/후보 통계를 확인하세요. 기존 결과는 유지합니다.")
    source_ids = np.concatenate(source_ids)
    colored = np.vstack(class_colors)
    write_ply(staging/"04_objects_original_color.ply", source_points[source_ids], source_colors[source_ids])
    write_ply(staging/"04_objects_class_color.ply", source_points[source_ids], colored)
    np.savez_compressed(staging/"04_object_labels.npz", source_point_indices=source_ids,
                        object_indices=np.concatenate(object_ids), instance_labels=np.asarray(names),
                        snap_distances_m=distances[source_ids], source_point_count=len(source_points),
                        source_path=str(dataset/"reconstruction"/"03_cleanup.ply"))
    write_csv(staging/"04_object_report.csv", rows, REPORT_FIELDS)
    return rows, source_ids, colored


def publish_results(dataset, staging):
    # 실행 성공 후에만 이전 결과를 교체. 중간 실패 시 기존 04 결과 유지.
    output_names = ["04_objects", "04_objects_original_color.ply", "04_objects_class_color.ply",
                    "04_object_labels.npz", "04_object_report.csv", "04_detection_debug"]
    backup = staging/"previous"
    backup.mkdir()
    moved_old, moved_new = [], []
    try:
        for name in output_names:
            dest = dataset/name
            if dest.exists():
                dest.rename(backup/name)
                moved_old.append(name)
            (staging/name).rename(dest)
            moved_new.append(name)
    except Exception:
        for name in reversed(moved_new):
            (dataset/name).rename(staging/name)
        for name in reversed(moved_old):
            (backup/name).rename(dataset/name)
        raise
    shutil.rmtree(staging)


def visualize(points, colors, source_ids, source_colors):
    background = cloud(points, np.full_like(points, 0.82))
    if len(points) > 500000:
        # 표시 배경만 축소. 객체와 저장 결과의 원본 점들은 그대로.
        keep = np.ones(len(points), dtype=bool)
        keep[source_ids] = False
        background = cloud(points[keep]).voxel_down_sample(0.02)
        background.paint_uniform_color([0.82, 0.82, 0.82])
    else:
        keep = np.ones(len(points), dtype=bool)
        keep[source_ids] = False
        background = background.select_by_index(np.flatnonzero(keep))
    vis = o3d.visualization.Visualizer()
    if not vis.create_window(window_name="04 | 03 cleanup + two-pass objects (light off)", width=1400, height=900):
        log("[WARN] 시각화 창을 만들지 못했습니다. 저장은 완료되었습니다.")
        return
    try:
        vis.add_geometry(background)
        vis.add_geometry(cloud(points[source_ids], source_colors))
        option = vis.get_render_option()
        option.point_size = POINT_SIZE
        option.background_color = np.array([1., 1., 1.])
        option.light_on = False
        vis.run()
    finally:
        vis.destroy_window()


def choose_dataset():
    if DATASET_DIR.strip():
        return Path(DATASET_DIR).expanduser().resolve()
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    try:
        value = filedialog.askdirectory(title="rgb.mp4와 reconstruction 폴더가 있는 dataset 선택")
    finally:
        root.destroy()
    if not value:
        raise RuntimeError("폴더 선택이 취소되었습니다.")
    return Path(value).resolve()


def run(dataset, device=DEVICE, show=SHOW_RESULT, detector=None):
    dataset = Path(dataset).expanduser().resolve()
    started = time.perf_counter()
    frames = prepare_frames(dataset)
    _, points, colors = load_source(dataset)
    staging = Path(tempfile.mkdtemp(prefix=".04_pending_", dir=dataset))
    debug_dir = staging/"04_detection_debug"
    debug_dir.mkdir()
    log(f"[SOURCE] {dataset/'reconstruction'/'03_cleanup.ply'} | {len(points):,} points")
    try:
        detector = detector if detector is not None else Detector(device)
        tracks = detect_two_pass(dataset, frames, detector, debug_dir)
        retained = verify_tracks(tracks, frames)
        owners, distances = assign_source(points, retained, frames)
        candidate_rows = [dict(track_id=t.id, stage=t.stage, label=t.label, support_frames=len(t.views),
                              visible_frames=t.visible_frames, support_ratio=t.support_ratio,
                              label_agreement=t.agreement, view_bins=t.view_bins,
                              status=t.rejection or "kept") for t in tracks]
        write_csv(debug_dir/"candidates.csv", candidate_rows,
                  ["track_id", "stage", "label", "support_frames", "visible_frames", "support_ratio",
                   "label_agreement", "view_bins", "status"])
        rows, ids, rendered_colors = save_results(dataset, staging, points, colors, retained, owners, distances)
        summary = dict(input=str(dataset/"reconstruction"/"03_cleanup.ply"), source_points=len(points),
                       object_count=len(rows), assigned_points=len(ids), frame_count=len(frames),
                       model=MODEL_NAME, device=getattr(detector, "device", "injected-test-detector"),
                       elapsed_seconds=time.perf_counter()-started,
                       settings={k:v for k,v in globals().items() if k.isupper() and isinstance(v, (str, int, float, bool, list, dict, type(None)))})
        (debug_dir/"run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        publish_results(dataset, staging)
    except Exception:
        log(f"[DIAGNOSTIC] 중간 결과: {staging}")
        raise
    log(f"[DONE] objects={len(rows)} | points={len(ids):,} | {dataset/'04_object_report.csv'}")
    if show:
        visualize(points, colors, ids, rendered_colors)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    run(args.dataset if args.dataset else choose_dataset(), args.device, SHOW_RESULT and not args.no_show)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("[STOP] 사용자가 중단했습니다.")
        sys.exit(130)
    except Exception as exc:
        log(f"[FATAL] {type(exc).__name__}: {exc}")
        sys.exit(1)
