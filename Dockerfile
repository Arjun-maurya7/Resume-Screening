FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Hugging Face Spaces uses port 7860 by default
EXPOSE 7860

ENV STREAMLIT_SERVER_HEADLESS=true

CMD ["streamlit", "run", "demo/interface.py", "--server.port=7860", "--server.address=0.0.0.0"]
