# 1. Use a lightweight Python image
FROM python:3.11-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Install system dependencies (optional but recommended for network tools)
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# 4. Copy only the requirements first (optimizes Docker layers)
COPY app/requirements.txt .

# 5. Install Python libraries
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copy the rest of your application code
COPY app/ .

# 7. Tell Docker which port Streamlit runs on
EXPOSE 8501

# 8. Set healthcheck to make sure the container is actually running
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# 9. The command to start the app
ENTRYPOINT ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]