# Container image of one Fault Handling Agent service node.
#
# Build:  docker build -t fault-handling-agent:1.0.0 .
# Run:    docker run --rm -p 8000:8000 -e SYSTEM_ID=BTS_EthPort_0 -e ROLE=RESOURCE \
#             -e REDIS_URL=redis://<redis-host>:6379 fault-handling-agent:1.0.0
#
# The node is configured with environment variables; see
# src/fault_handling_agent/service_node.py for the full list.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# PyTorch from the CPU-only index: the node needs no GPU and the image stays much smaller
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"

# Install the package with the dependencies of the web service
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[service]"

# Run as an unprivileged user
RUN useradd --create-home --shell /usr/sbin/nologin fha
USER fha

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/status', timeout=2)"

CMD ["uvicorn", "fault_handling_agent.service_node:app", "--host", "0.0.0.0", "--port", "8000"]
