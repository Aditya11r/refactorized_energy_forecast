# ─────────────────────────────────────────────
#  Stage 1: base image
# ─────────────────────────────────────────────
FROM python:3.10-slim

# System deps
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Create required dirs
RUN mkdir -p logs artifacts data

# ─────────────────────────────────────────────
#  Default command: run the full ML pipeline
#  Override with "streamlit run src/app.py"
#  for the dashboard.
# ─────────────────────────────────────────────
CMD ["python", "main.py"]