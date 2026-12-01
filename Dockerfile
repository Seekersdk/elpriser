FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home ems \
    && install -d -o ems -g ems /models
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY alembic.ini ./
COPY alembic ./alembic
COPY ems ./ems
COPY scripts/compare_weather_curve.py ./scripts/
USER ems
EXPOSE 8000
CMD ["uvicorn", "ems.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
