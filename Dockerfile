# Use an official lightweight Python image
FROM python:3.12-slim

# Set work directory
WORKDIR /workspace

# Install system dependencies needed for building packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy backend files
COPY app /workspace/app

# Expose API port
EXPOSE 8000

# Set environment variable defaults
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

# Command to run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
