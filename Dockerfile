FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Run as an unprivileged, fixed UID; bind-mounted data directories must be
# writable by this UID (see README).
RUN groupadd --gid 10001 sterlet \
 && useradd --uid 10001 --gid sterlet --create-home --shell /bin/bash sterlet

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/data /app/knowledgebases /app/db_server/data /app/temp \
 && chown -R sterlet:sterlet /app/data /app/knowledgebases /app/db_server/data /app/temp

USER sterlet

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "app_server:app", "--host", "0.0.0.0", "--port", "8000"]
