# Sandbox for the SUBMISSION process only (numpy + scipy). The simulator runs in the trusted grader,
# so Exudyn is not needed here. Build:  docker build -t exuctrl-sandbox docker/
FROM python:3.12-slim
RUN pip install --no-cache-dir "numpy>=1.26" "scipy>=1.11" \
 && useradd --uid 65534 --no-create-home --shell /usr/sbin/nologin sandbox 2>/dev/null || true
