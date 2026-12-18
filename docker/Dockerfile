FROM python:3.11-slim-bookworm

# 下载加速：默认走腾讯云镜像站（公网任意位置都可访问）。
# 想换回官方源：docker compose build --build-arg APT_MIRROR=deb.debian.org \
#   --build-arg PIP_INDEX_URL=https://pypi.org/simple geetestmys
ARG APT_MIRROR=mirrors.tencent.com
ARG PIP_INDEX_URL=https://mirrors.tencent.com/pypi/simple/

# nodejs: PyExecJS 执行 main.js 生成极验 w 参数
# libgomp1: onnxruntime 的 OpenMP 运行库
RUN set -eux; \
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources; do \
      if [ -f "$f" ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" "$f"; \
      fi; \
    done; \
    apt-get update; \
    apt-get install -y --no-install-recommends nodejs libgomp1; \
    rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GEETEST_HOST=0.0.0.0 \
    GEETEST_PORT=8001 \
    GEETEST_MAX_ATTEMPTS=2

WORKDIR /app

# 依赖单独一层，改 server.py 不会重装 Python 包
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url "${PIP_INDEX_URL}" -r requirements.txt

COPY server.py main.js ./
COPY model/ ./model/

RUN groupadd --system geetest \
    && useradd --system --gid geetest --home-dir /app --shell /usr/sbin/nologin geetest \
    && chown -R geetest:geetest /app

EXPOSE 8001

USER geetest

# start_period 给足：加载 44MB onnx 模型 + Flask 启动
HEALTHCHECK --interval=60s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/healthz', timeout=3).read()"

CMD ["python", "server.py"]
