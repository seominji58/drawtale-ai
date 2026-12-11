"""형태 관절 모델 실행부와 형태별 스위치 (2026-11-27).

사람이 아닌 형태(날개형 · 지느러미형 …)의 관절은 지금 그림 모양에서 규칙으로 찾는다(winged.py · chain.py …).
형태마다 학습한 관절 모델을 ONNX 로 받아 이 실행부 하나에서 돌리고, 스위치를 켠 형태만 모델을 쓴다.
모델이 없거나 · 오류가 나거나 · 점수가 낮으면 그 그림만 지금 규칙으로 되돌아간다(서비스는 끊기지 않는다).

  스위치     환경 변수 FORM_MODEL_<형태> (예: FORM_MODEL_WINGED=winged_v1). 비우면 규칙. 기본은 모두 비움
  모델 파일   FORM_MODEL_DIR(기본 runtime/models) 아래 <이름>.onnx 와 <이름>.joints.json
              joints.json = {"joints": [모델이 내는 관절 이름, 순서대로], "input": 256, "pad": 1.25}
  입력       몸 마스크 한 장 float32 [1, 1, H, W] (0 또는 1). 마스크를 감싼 정사각형(긴 변 × pad)을 input 크기로
  출력       joints float32 [1, K, 2] (입력 칸 기준 0 ~ 1), scores float32 [1, K]. 히트맵을 좌표로 바꾸는 일과
              좌우 뒤집기 평균은 ONNX 안에서 한다(서버는 좌표만 받는다)
  이름 맞춤   모델 관절이 서비스 관절과 다른 형태는 ADAPT 에서 되돌린다. 날개형은 모델 5개(날개 하나) → 서비스 8개
  기준 점수   FORM_MODEL_MIN_SCORE (기본 0.3). 관절 점수의 평균이 이보다 낮으면 규칙으로
  세우기     환경 변수 FORM_UPRIGHT_<형태> (예: FORM_UPRIGHT_QUADRUPED=quadruped_upright_v1). 비우면 세우지 않는다 (2026-11-30)
              관절 모델은 세운 그림으로 배워, 누운 그림(종이를 돌려 찍은 사진)에서 크게 틀린다. 방향 모델 <이름>.onnx 가
              같은 입력에서 probs float32 [1, 4] (세운 것에서 반시계로 90도 × k 돌아가 있을 확률)를 낸다.
              가장 높은 확률이 FORM_UPRIGHT_MIN(기본 0.9) 이상이고 k 가 0 이 아닐 때만 입력을 세워 관절 모델에 넣고 좌표를 되돌린다

쓰는 곳: winged.analyze · chain.analyze 가 몸 마스크를 만든 뒤 find(form, mask) 를 먼저 부른다. None 이면 규칙.
분석 응답의 pose_source 는 "model:<이름>" 또는 "rule", model_version 은 모델을 썼을 때 그 이름.
"""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ai_server import forms

log = logging.getLogger("ai_server.form_model")

MODEL_DIR = Path(os.environ.get("FORM_MODEL_DIR") or Path(__file__).resolve().parent.parent / "models")
RULE = "rule"


def switch(form: str) -> str | None:
    """이 형태에 켜 둔 모델 이름. 꺼 두었으면 None"""
    return (os.environ.get(f"FORM_MODEL_{form.upper()}") or "").strip() or None


def min_score() -> float:
    return float(os.environ.get("FORM_MODEL_MIN_SCORE") or 0.3)


def upright_switch(form: str) -> str | None:
    """이 형태에 켜 둔 방향 모델 이름. 꺼 두었으면 None"""
    return (os.environ.get(f"FORM_UPRIGHT_{form.upper()}") or "").strip() or None


def upright_min() -> float:
    return float(os.environ.get("FORM_UPRIGHT_MIN") or 0.9)


def source(name: str | None) -> str:
    return f"model:{name}" if name else RULE


def confidence(box_score: float, found: bool, scores: dict, name: str | None) -> float:
    """분석 응답의 confidence. 규칙으로 찾았을 때는 전과 같다: 그림 상자 점수, 관절을 못 찾았으면 0.2 까지.
    관절 모델이 답했을 때는 상자 점수와 모델 점수 평균 가운데 큰 쪽 (2026-12-11).
    상자는 사람 그림 탐지기가 찾는데, 뱀처럼 사람과 다르게 생긴 그림은 상자를 못 찾아 0.0 이 된다(사슬형 34장 가운데 19장).
    그러면 모델이 관절을 잘 찾았어도 화면이 「어른에게 도움 받기」를 권한다. 다른 형태의 값은 낮아지지 않는다"""
    if name and scores:
        vals = [float(s) for s in scores.values() if s is not None]
        if vals:
            return round(max(float(box_score), sum(vals) / len(vals)), 3)
    return round(box_score if found else min(box_score, 0.2), 3)


# ── 모델 관절 → 서비스 관절 ─────────────────────────────────────────────

def _winged(j: dict) -> dict:
    """날개 하나(5개)를 서비스의 날개 둘(8개)로. 날개 2 는 날개 1 에 겹친다(안내가 「날개는 하나만, 등 위로 크게」)"""
    return {"body": j["body"], "head": j["head"],
            **{f"wing{k}_{part}": j[f"wing_{part}"] for k in (1, 2) for part in ("root", "mid", "tip")}}


ADAPT = {"winged": _winged}


# ── 실행부 ──────────────────────────────────────────────────────────────

class Runner:
    """ONNX 파일 하나. 처음 쓸 때 한 번 읽어 두고 다시 쓴다"""

    def __init__(self, name: str) -> None:
        import onnxruntime as ort          # 스위치를 켠 서버에만 필요하다. 꺼 둔 서버는 깔지 않아도 된다

        spec = json.loads((MODEL_DIR / f"{name}.joints.json").read_text(encoding="utf-8"))
        self.name, self.joints = name, list(spec["joints"])
        self.size, self.pad = int(spec.get("input", 256)), float(spec.get("pad", 1.25))
        self.session = ort.InferenceSession(str(MODEL_DIR / f"{name}.onnx"), providers=["CPUExecutionProvider"])

    def run(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        joints, scores = self.session.run(["joints", "scores"], {"input": x})
        return joints[0], scores[0]


@lru_cache(maxsize=8)
def runner(name: str) -> Runner:
    return Runner(name)


@lru_cache(maxsize=8)
def upright_session(name: str):  # noqa: ANN201
    import onnxruntime as ort

    return ort.InferenceSession(str(MODEL_DIR / f"{name}.onnx"), providers=["CPUExecutionProvider"])


def turned(form: str, x: np.ndarray) -> int:
    """입력이 세운 것에서 반시계로 90도 × k 돌아가 있다고 방향 모델이 확신하면 k, 아니면 0 (꺼 두었거나 오류여도 0)"""
    name = upright_switch(form)
    if name is None:
        return 0
    try:
        probs = upright_session(name).run(["probs"], {"input": x})[0][0]
    except Exception as e:  # noqa: BLE001  방향 모델 문제로 분석이 멈추면 안 된다
        log.warning("upright model %s failed, not turning: %s", name, e)
        return 0
    k = int(np.argmax(probs))
    if k and float(probs[k]) >= upright_min():
        log.info("upright model %s: turned %d deg (p=%.2f)", name, k * 90, float(probs[k]))
        return k
    return 0


def unturn(pts: np.ndarray, k: int, size: int) -> np.ndarray:
    """np.rot90(입력, -k) 로 세운 칸에서 나온 좌표(0 ~ 1, 칸 번호 / size) → 세우기 전 칸의 좌표.
    반시계 90도 한 번에 칸 (x, y) 가 (y, size - 1 - x) 로 간다"""
    out = np.asarray(pts, float)
    for _ in range(k % 4):
        out = np.c_[out[:, 1], (size - 1) / size - out[:, 0]]
    return out


def to_input(mask: np.ndarray, size: int, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """마스크(원래 크기, bool) → (모델 입력 [1, 1, size, size], 입력 칸 좌표를 그림 좌표로 되돌리는 2x3 행렬).
    학습 때와 같은 식: 마스크를 감싼 정사각형(긴 변 × pad)을 size x size 로"""
    ys, xs = np.nonzero(mask)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    s = size / (max(xs.max() - xs.min(), ys.max() - ys.min(), 8) * pad)
    M = np.array([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]], float)
    x = cv2.warpAffine(mask.astype(np.uint8) * 255, M, (size, size), flags=cv2.INTER_LINEAR) > 127
    return x[None, None].astype(np.float32), cv2.invertAffineTransform(M)


def find(form: str, mask: np.ndarray) -> tuple[dict[str, tuple[float, float]], dict[str, float], str] | None:
    """켜 둔 모델로 관절을 찾는다 → (관절 이름 → 그림 좌표, 관절 이름 → 점수, 모델 이름).
    꺼 두었거나 · 모델이 없거나 · 오류거나 · 점수가 낮으면 None (부르는 쪽이 규칙으로 간다)"""
    name = switch(form)
    if name is None or not mask.any():
        return None
    try:
        r = runner(name)
        x, back = to_input(mask, r.size, r.pad)
        k = turned(form, x)
        pts, scores = r.run(np.ascontiguousarray(np.rot90(x, -k, axes=(2, 3))) if k else x)
        pts = unturn(pts, k, r.size)
    except Exception as e:  # noqa: BLE001  모델 쪽 문제로 분석이 멈추면 안 된다
        log.warning("form model %s failed, falling back to rule: %s", name, e)
        return None
    mean = float(np.mean(scores))
    if mean < min_score():
        log.info("form model %s low score %.2f < %.2f, falling back to rule", name, mean, min_score())
        return None
    xy = (np.c_[pts * r.size, np.ones(len(pts))] @ back.T).astype(float)        # 입력 칸(0 ~ 1) → 그림 좌표
    joints = {n: (float(p[0]), float(p[1])) for n, p in zip(r.joints, xy)}
    score = {n: float(s) for n, s in zip(r.joints, scores)}
    try:
        if form in ADAPT:
            joints, score = ADAPT[form](joints), ADAPT[form](score)
    except KeyError:
        joints = {}
    want = [j["name"] for j in forms.get(form)["joints"]]
    if set(joints) != set(want):                                               # 모델 파일이 이 형태 것이 아니다
        log.warning("form model %s joints %s do not match form %s", name, sorted(joints), form)
        return None
    return joints, score, name
