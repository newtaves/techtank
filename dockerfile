# Use Python 3.13 slim for a smaller, faster image
FROM python:3.13-slim

# Set environment variables to prevent Python from writing .pyc and to buffer logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory
WORKDIR /app

# Install dependencies
# We copy this first to leverage Docker's cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application code
COPY . .

# Run the web service using Gunicorn
# Using --timeout 0 to allow Cloud Run to manage timeouts
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 0 main:app