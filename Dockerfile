# Dockerfile for Streamlit app
FROM python:3.11-slim

WORKDIR /app

# System deps for some python packages (optional; add if you need build tools)
RUN apt-get update && apt-get install -y build-essential git && rm -rf /var/lib/apt/lists/*

# Copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files
COPY . .

# Expose the default Streamlit port
EXPOSE 8501

# Run Streamlit, allow cloud platforms to override PORT via env var
CMD ["bash", "-c", "streamlit run app.py --server.port ${PORT:-8501} --server.address 0.0.0.0"]
