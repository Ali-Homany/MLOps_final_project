FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements-website.txt .
RUN pip install --no-cache-dir -r requirements-website.txt

COPY website.py .
COPY static ./static

EXPOSE 8000
CMD ["sh", "-c", "uvicorn website:app --host 0.0.0.0 --port ${PORT:-8000}"]