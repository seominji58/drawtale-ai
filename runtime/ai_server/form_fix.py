"""형태 관절 모델의 답을 규칙으로 다듬기 (2026-12-11).

관절 모델(form_model.py)은 몸 마스크만 보고 답한다. 규칙만 아는 것(원본 그림의 눈, 어른이 정해 준 머리 쪽)을 모델의 답 위에 얹는다.
모델이 답한 그림에만 쓰고, 규칙으로 돌아간 그림은 건드리지 않는다.

  스위치   환경 변수 FORM_FIX. 비우면 아무것도 하지 않는다. "all" 또는 쉼표로 이름을 나열
    eyes       사슬형 · 지느러미형: 눈을 찾았는데 눈이 꼬리 끝 쪽에 있으면 머리와 꼬리를 바꾼다
    facing     어른이 머리 쪽을 정해 준 요청(「얼굴이 반대쪽이에요」)을 따른다. 전에는 모델이 답하면 무시됐다
               (사슬형 · 지느러미형은 순서를 뒤집고, 날개형은 4족처럼 규칙으로 보낸다)
    bodymodel  여러 다리형 merge 방식에서 몸통을 모델 자리로 (radial.py 에서 읽는다)

해 보고 넣지 않은 것 (시험 세트 · 안 보는 세트 PCK@0.2 로 견줌, 기록은 creature-pose README 2026-12-11):
  꼬인 선을 규칙의 가운데 선으로 바꾸기 · 가까운 점 순서로 다시 잇기(사슬형 80.5 → 73.5 · 70.2% 로 떨어짐),
  같은 간격으로 다시 놓기 · 몸 끝까지 밀기(차이 없음), 날개형 눈으로 머리 보정 · 뿌리 당기기 · 몸 안 날개 접기 · 거울 날개(차이 없음),
  네 발 꼬리를 규칙에서 보충(모델이 꼬리 없음이라 한 12장 가운데 규칙이 꼬리를 찾은 그림 0장) · 발끝 밀기(차이 없음)
"""

import math
import os

import numpy as np

from ai_server import eyes as E


def on(name: str) -> bool:
    v = (os.environ.get("FORM_FIX") or "").strip()
    return v == "all" or name in [x.strip() for x in v.split(",") if x.strip()]


def line(joints: dict, scores: dict, mask: np.ndarray, original: np.ndarray, names: list[str], facing: str | None) -> tuple[dict, dict, list[str]]:
    """사슬형 · 지느러미형: 머리 쪽 바로잡기. (관절, 점수, 한 일 이름들). 뒤집으면 점수도 같이 뒤집는다"""
    P = [tuple(joints[n]) for n in names]
    flip = ""
    if facing in ("left", "right"):
        if on("facing") and (P[0][0] <= P[-1][0]) != (facing == "left"):
            flip = "facing"
    elif on("eyes"):
        try:
            eye = E.eye_centre(E.find_eyes(original, mask), 0.15 * max(mask.shape))
        except Exception:  # noqa: BLE001  눈 찾기가 실패해도 관절은 그대로 낸다
            eye = None
        if eye is not None and math.hypot(eye[0] - P[-1][0], eye[1] - P[-1][1]) < 0.6 * math.hypot(eye[0] - P[0][0], eye[1] - P[0][1]):
            flip = "eyes"
    if not flip:
        return joints, scores, []
    back = names[::-1]
    return ({n: (float(joints[b][0]), float(joints[b][1])) for n, b in zip(names, back)},
            {n: scores.get(b) for n, b in zip(names, back)}, [flip])
