"""형태 모델 스위치 검사 (2026-11-27): ai_server/form_model.py 가 경우마다 맞는 쪽(모델 · 규칙)으로 가는지.

모델 파일 · onnxruntime 없이 돈다. 실행부 자리에 정해진 좌표를 내는 가짜를 끼워, 스위치 · 되돌리기 · 이름 맞춤 · 좌표 되돌리기만 본다.
(진짜 모델로 같은 좌표가 나오는지는 모델을 넘겨받을 때 확인용 3장으로 따로 맞춘다)

    cd runtime && python tools/check_form_model.py
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ai_server import form_model as FM  # noqa: E402

WING5 = ["body", "head", "wing_root", "wing_mid", "wing_tip"]
FIN5 = ["head", "b1", "b2", "b3", "tail"]


class Fake:
    """정해진 좌표(입력 칸 0 ~ 1)와 점수를 내는 실행부"""

    def __init__(self, name: str, joints: list[str], score: float = 0.9) -> None:
        self.name, self.joints, self.size, self.pad, self.score = name, joints, 256, 1.25, score

    def run(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert x.shape == (1, 1, 256, 256) and x.dtype == np.float32, x.shape
        k = len(self.joints)
        return np.c_[np.linspace(0.2, 0.8, k), np.full(k, 0.5)].astype(np.float32), np.full(k, self.score, np.float32)


def body() -> np.ndarray:
    """가로 400 x 세로 200 덩어리가 (300 ~ 700, 500 ~ 700) 에 있는 1000 x 1200 그림"""
    m = np.zeros((1200, 1000), bool)
    m[500:700, 300:700] = True
    return m


def use(fakes: dict) -> None:
    FM.runner.cache_clear()
    FM.runner = lambda name: fakes[name] if name in fakes else FM.Runner(name)      # 없는 이름은 진짜 실행부(파일 없음 → 오류 → 규칙)


def env(**kw: str) -> None:
    for k in [k for k in os.environ if k.startswith("FORM_MODEL_")]:
        del os.environ[k]
    os.environ.update(kw)


def main() -> None:
    rows = []

    def case(title: str, got, want: str) -> None:  # noqa: ANN001
        src = FM.source(got[2]) if got else FM.RULE
        rows.append((title, src, want, src == want))

    mask = body()
    use({"winged_v1": Fake("winged_v1", WING5), "finned_v1": Fake("finned_v1", FIN5), "winged_low": Fake("winged_low", WING5, 0.1)})

    env()
    case("스위치를 꺼 둠 (기본)", FM.find("winged", mask), "rule")
    env(FORM_MODEL_WINGED="winged_v9")
    case("켰지만 모델 파일이 없음", FM.find("winged", mask), "rule")
    env(FORM_MODEL_WINGED="winged_v1")
    w = FM.find("winged", mask)
    case("날개형 모델 켬", w, "model:winged_v1")
    case("날개형만 켬: 지느러미형은 그대로", FM.find("finned", mask), "rule")
    env(FORM_MODEL_FINNED="finned_v1")
    f = FM.find("finned", mask)
    case("지느러미형 모델 켬", f, "model:finned_v1")
    env(FORM_MODEL_WINGED="winged_low")
    case("점수가 기준(0.3)보다 낮음", FM.find("winged", mask), "rule")
    env(FORM_MODEL_WINGED="finned_v1")
    case("다른 형태의 모델 파일을 넣음", FM.find("winged", mask), "rule")
    env(FORM_MODEL_WINGED="winged_v1")
    case("몸 마스크가 비어 있음", FM.find("winged", np.zeros((50, 50), bool)), "rule")

    print("형태 모델 스위치 검사")
    for title, src, want, ok in rows:
        print(f"  {'통과' if ok else '실패'}  {title:<28}  →  {src}")

    # 이름 맞춤과 좌표: 입력 칸의 가운데 줄(y = 0.5)은 덩어리의 가운데 높이 600, x 0.2 ~ 0.8 은 덩어리를 감싼 칸(한 변 500) 안
    checks = [
        ("날개형: 모델 5개 → 서비스 8개", sorted(w[0]) == sorted(["body", "head"] + [f"wing{k}_{p}" for k in (1, 2) for p in ("root", "mid", "tip")])),
        ("날개형: 날개 2 는 날개 1 에 겹침", all(w[0][f"wing1_{p}"] == w[0][f"wing2_{p}"] for p in ("root", "mid", "tip"))),
        ("지느러미형: 관절 이름 그대로 5개", list(f[0]) == FIN5),
        ("좌표를 그림 크기로 되돌림", abs(f[0]["head"][1] - 599.5) < 1.5 and abs(f[0]["head"][0] - (499.5 - 250 + 0.2 * 500)) < 2 and abs(f[0]["tail"][0] - (499.5 - 250 + 0.8 * 500)) < 2),
        ("관절마다 점수가 붙음", set(w[1]) == set(w[0]) and abs(w[1]["wing2_tip"] - 0.9) < 1e-6),
        # confidence (2026-12-11): 모델이 답하면 상자 점수와 모델 점수 평균 가운데 큰 쪽, 규칙이면 전과 같다
        ("confidence: 상자를 못 찾아도(0.0) 모델이 답하면 모델 점수", FM.confidence(0.0, True, {"a": 0.8, "b": 0.6}, "chain_v1") == 0.7),
        ("confidence: 상자 점수가 더 높으면 그대로", FM.confidence(0.95, True, {"a": 0.5}, "winged_v1") == 0.95),
        ("confidence: 규칙으로 찾으면 상자 점수", FM.confidence(0.9, True, {}, None) == 0.9),
        ("confidence: 규칙이 못 찾으면 0.2 까지", FM.confidence(0.9, False, {}, None) == 0.2 and FM.confidence(0.0, True, {}, None) == 0.0),
    ]
    for title, ok in checks:
        print(f"  {'통과' if ok else '실패'}  {title}")
    bad = [r for r in rows if not r[3]] + [c for c in checks if not c[1]]
    print(f"{len(rows) + len(checks) - len(bad)} / {len(rows) + len(checks)} 통과")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
