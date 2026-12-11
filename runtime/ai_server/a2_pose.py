"""A2 포즈 모델 (RTMPose-m drawing15, ONNX) — analyzer.estimate_pose 와 같은 입출력.

MMPose 1.x 추론(inference_topdown, 잘라 낸 그림 전체를 사람 영역으로)을 numpy로 그대로 재현한다.
  사람 영역 = 그림 전체 × 1.25 → 가로세로 비율 192:256 맞춤 → 아핀 변환 → RGB 정규화
  → 원본 + 좌우 뒤집은 입력을 함께 추론, 뒤집은 쪽은 좌우 관절을 바꿔 평균 (flip test)
  → SimCC 최댓값 위치 / 2 → 원래 좌표로 되돌림
반환 관절 이름·규칙은 Meta 경로(estimate_pose)와 같다: neck = 코, torso = 양 어깨 가운데, hip = 양 엉덩이 가운데.
"""
import os

import cv2
import numpy as np

ONNX_PATH = os.getenv("A2_ONNX", "/content/models/rtmpose-m_drawing15_pre.onnx")
IN_W, IN_H, SPLIT, PADDING = 192, 256, 2.0, 1.25
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
# 우리 15관절 순서: 0 nose 1 neck 2 r_sho 3 r_elb 4 r_wri 5 l_sho 6 l_elb 7 l_wri 8 pelvis 9 r_hip 10 r_knee 11 r_ank 12 l_hip 13 l_knee 14 l_ank
FLIP = [0, 1, 5, 6, 7, 2, 3, 4, 8, 12, 13, 14, 9, 10, 11]
# 런타임 관절 이름 ← 우리 관절 번호 (estimate_pose 의 순서 그대로)
RUNTIME = [("hip", 8), ("torso", 1), ("neck", 0),
           ("right_shoulder", 2), ("right_elbow", 3), ("right_hand", 4),
           ("left_shoulder", 5), ("left_elbow", 6), ("left_hand", 7),
           ("right_hip", 9), ("right_knee", 10), ("right_foot", 11),
           ("left_hip", 12), ("left_knee", 13), ("left_foot", 14)]
_SESSION = None


def _session():
    global _SESSION
    if _SESSION is None:
        import onnxruntime as ort
        _SESSION = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    return _SESSION


def _third(a, b):
    d = a - b
    return b + np.r_[-d[1], d[0]]


def _warp_matrix(center, scale):
    """mmpose get_warp_matrix (회전 0, shift 0, 비율 고정)"""
    src = np.zeros((3, 2), np.float32); dst = np.zeros((3, 2), np.float32)
    src[0] = center; src[1] = center + np.array([scale[0] * -0.5, 0.])
    dst[0] = [IN_W * 0.5, IN_H * 0.5]; dst[1] = dst[0] + np.array([IN_W * -0.5, 0.])
    src[2] = _third(src[0], src[1]); dst[2] = _third(dst[0], dst[1])
    return cv2.getAffineTransform(np.float32(src), np.float32(dst))


def _simcc_max(sx, sy):
    """mmpose get_simcc_maximum: 위치 = 최댓값 칸, 점수 = x·y 최댓값 중 작은 쪽"""
    locs = np.stack([sx.argmax(1), sy.argmax(1)], -1).astype(np.float32)
    vals = np.minimum(sx.max(1), sy.max(1))
    locs[vals <= 0.] = -1
    return locs, vals


def infer(img_bgr):
    """잘라 낸 그림(BGR) 전체를 사람 영역으로 → (15, 2) 좌표(그림 기준), (15,) 점수"""
    h, w = img_bgr.shape[:2]
    center = np.array([w * 0.5, h * 0.5], np.float32)
    sw, sh = w * PADDING, h * PADDING
    aspect = IN_W / IN_H
    scale = np.array([sw, sw / aspect] if sw > sh * aspect else [sh * aspect, sh], np.float32)
    x = cv2.warpAffine(img_bgr, _warp_matrix(center, scale), (IN_W, IN_H), flags=cv2.INTER_LINEAR)
    x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) - MEAN) / STD
    x = x.transpose(2, 0, 1)
    batch = np.stack([x, x[:, :, ::-1]]).astype(np.float32)            # 원본 + 좌우 뒤집기 (inputs.flip(-1)과 같음)
    sx, sy = _session().run(None, {"input": batch})
    px = (sx[0] + sx[1][FLIP][:, ::-1]) * 0.5                          # flip_vectors: 좌우 관절 바꾸고 x축 뒤집기
    py = (sy[0] + sy[1][FLIP]) * 0.5
    locs, vals = _simcc_max(px, py)
    kp = locs / SPLIT / np.array([IN_W, IN_H], np.float32) * scale + center - 0.5 * scale
    return kp, vals


def estimate_pose_a2(cropped, bbox):
    """analyzer.estimate_pose 와 같은 형식: [{name, x, y, score}] × 15 (좌표는 분석 이미지 기준)"""
    kp, vals = infer(cropped)
    return [{"name": name,
             "x": round(float(kp[i, 0]) + bbox["left"]),
             "y": round(float(kp[i, 1]) + bbox["top"]),
             "score": round(min(1.0, max(0.0, float(vals[i]))), 3)}
            for name, i in RUNTIME]