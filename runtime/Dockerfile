FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANIMATED_DRAWINGS_DIR=/opt/AnimatedDrawings

# libosmesa6: headless OpenGL rendering (no display on the target VM)
# ffmpeg: OpenCV has no H.264 encoder, so GIF output is converted to MP4
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    libosmesa6 libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY runtime/requirements.txt .
RUN pip install -r requirements.txt

# Meta rendering code, imported by ai_server/renderer.py
COPY third_party/AnimatedDrawings /opt/AnimatedDrawings
ENV PYTHONPATH=/opt/AnimatedDrawings

COPY runtime/ai_server ./ai_server

# 손그림 포즈 모델 (rtmpose-m_drawing15_pre, ONNX). POSE_PROVIDER=a2 일 때만 읽는다 (ai_server/a2_pose.py)
# 가중치는 저장소에 두지 않고 릴리스에서 받는다 (torchserve 의 Meta 모델과 같은 방식). 파일이 바뀌면 sha256 도 같이 바꾼다
ENV A2_ONNX=/app/models/rtmpose-m_drawing15_pre.onnx
RUN python -c "import hashlib, os, urllib.request as u; p = os.environ['A2_ONNX']; os.makedirs(os.path.dirname(p), exist_ok=True); u.urlretrieve('https://github.com/seominji58/drawtale-ai/releases/download/a2-pose-v1/rtmpose-m_drawing15_pre.onnx', p); h = hashlib.sha256(open(p, 'rb').read()).hexdigest(); assert h == '2265231cff4f3ea353c3484f593a9b79877d4efc511a50668cdce2ddcfeec545', h"

RUN useradd --create-home appuser && mkdir -p /tmp/drawtale && chown appuser /tmp/drawtale
USER appuser

EXPOSE 8001
CMD ["uvicorn", "ai_server.main:app", "--host", "0.0.0.0", "--port", "8001"]
