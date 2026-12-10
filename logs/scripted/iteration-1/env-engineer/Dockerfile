FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libstdc++6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY requirements.txt /work/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

ENV TRITON_INTERPRET=1 \
    PYTHONDONTWRITEBYTECODE=1
