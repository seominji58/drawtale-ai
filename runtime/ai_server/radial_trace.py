"""여러 다리형: 다리 끝은 관절 모델, 다리 안 마디는 뼈대 따라가기 (2026-12-01). radial.analyze 가 FORM_MODEL_RADIAL_TRACE 를 켰을 때 쓴다.

관절 모델(FORM_MODEL_RADIAL)은 낙서에서 다리 끝은 잘 찾지만 뿌리 · 가운데가 엉킨다. 끝만 모델에서 받고 나머지는 규칙과 같은 기준으로 놓는다.
  몸통      가장 두꺼운 곳(거리 변환 최댓값). 규칙과 같다
  다리      모델이 찾은 끝에서 가까운 뼈대 끝점 → 몸통까지 뼈대 선을 따라간다
            뿌리 = 끝에서 따라가다 굵기가 다리 굵기의 두 배를 넘는 곳, 가운데 = 그 길의 한가운데 (radial.find_joints 와 같은 기준)
            뼈대 선에 그 다리의 가지가 없으면 몸통 가장자리에서 끝까지 곧은 선
  번호      몸통 둘레 각도 순서 (규칙의 정렬 키)
"""

from collections import deque

import cv2
import numpy as np

LEGS = 8


def _paths_from(skel: np.ndarray, start: tuple[int, int]) -> dict:
    prev = {start: None}
    q = deque([start])
    H, W = skel.shape
    while q:
        p = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                n = (p[0] + dy, p[1] + dx)
                if n not in prev and 0 <= n[0] < H and 0 <= n[1] < W and skel[n]:
                    prev[n] = p
                    q.append(n)
    return prev


def merge_tips(model_tips: list, rule_tips: list, tol: float) -> list:
    """다리 끝 정리 (2026-12-11): 모델이 한 다리에 두 번 답한 것을 하나로 합치고, 모델이 놓친 다리는 규칙이 찾은 끝으로 채운다.
    모델은 다리 번호가 다리 수에 따라 달라져 이웃 번호가 같은 자리를 짚는 일이 있다(다리 넷 그림에서 두 다리에 둘씩).
    tol 안에 있는 끝은 같은 다리로 본다. 모델 끝이 먼저, 규칙 끝은 가까운 모델 끝이 없을 때만 더한다"""
    out: list = []
    for x, y in list(model_tips) + list(rule_tips):
        if all(np.hypot(x - a, y - b) > tol for a, b in out):
            out.append((float(x), float(y)))
    return out


def trace(mask: np.ndarray, tips: list, once: bool = False) -> np.ndarray:
    """마스크(bool) + 모델의 다리 끝 [(x, y), …] → 관절 25x2 (몸통 + 다리 8 x 뿌리 · 가운데 · 끝, 없는 다리는 몸통에 겹침).
    once: 같은 뼈대 끝점으로 간 끝은 한 다리로만 센다(곧은 선 다리를 따로 만들지 않는다, merge 방식에서 켠다)"""
    from skimage.morphology import skeletonize

    m = mask.astype(np.uint8)
    h, w = m.shape
    flood = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    m = m | (1 - flood[1:-1, 1:-1])
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(int(np.argmax(dt)), dt.shape)
    R = float(dt[cy, cx])
    body = (float(cx), float(cy))
    skel = skeletonize(m > 0)
    pts = np.argwhere(skel)
    legs = []
    if len(pts):
        start = tuple(int(v) for v in pts[int(np.argmin(np.hypot(pts[:, 0] - cy, pts[:, 1] - cx)))])
        prev = _paths_from(skel, start)
        reach = np.array(list(prev))
        nb = cv2.filter2D(skel.astype(np.uint8), -1, np.ones((3, 3), np.float32)) - skel.astype(np.uint8)
        ends = np.array([p for p in np.argwhere(skel & (nb == 1)) if tuple(int(v) for v in p) in prev] or [start])
        used = set()
        for tx, ty in tips:
            d = np.hypot(ends[:, 0] - ty, ends[:, 1] - tx)
            if d.min() < 0.12 * max(h, w):
                e = tuple(int(v) for v in ends[int(np.argmin(d))])
            else:
                e = tuple(int(v) for v in reach[int(np.argmin(np.hypot(reach[:, 0] - ty, reach[:, 1] - tx)))])
            if once and e in used:
                continue
            if e in used or np.hypot(e[0] - cy, e[1] - cx) < 1.3 * R:          # 뼈대 선에 이 다리의 가지가 없다
                far = float(np.hypot(tx - cx, ty - cy))
                if far > 1.6 * R:
                    k = R / far
                    rt = (cx + (tx - cx) * k, cy + (ty - cy) * k)
                    legs.append((rt, ((rt[0] + tx) / 2, (rt[1] + ty) / 2), (tx, ty)))
                continue
            used.add(e)
            path = [e]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            th = np.array([dt[p] for p in path])
            leg_w = float(np.median(th[:max(3, len(th) // 3)]))
            root_i = next((i for i, t in enumerate(th) if t > 2.0 * max(leg_w, 1.5)), len(path) - 1)
            tip, rt, mid = path[0], path[root_i], path[root_i // 2]
            legs.append(((rt[1], rt[0]), (mid[1], mid[0]), (tip[1], tip[0])))
    legs.sort(key=lambda L: np.arctan2(L[2][1] - cy, cx - L[2][0]))
    legs = legs[:LEGS]
    out = [body]
    for i in range(LEGS):
        out += list(legs[i]) if i < len(legs) else [body, body, body]
    return np.array(out, float)
