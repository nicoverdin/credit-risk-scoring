# Use an official lightweight Python image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies (sometimes required by Scikit-Learn or Pandas)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only the necessary directories for production
# We do NOT copy data/ or notebooks/ to keep the image lightweight
COPY src/ ./src/
COPY models/ ./models/
COPY requirements.txt .

# Install Python dependencies 
RUN pip install -r requirements.txt

# Expose the port Uvicorn will listen on
EXPOSE 8000

# Command to run the API when the container starts
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]