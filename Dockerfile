FROM python:3.10-slim
WORKDIR /app

# copy reqs first for cache
COPY requirements.txt /app/
RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# now copy the rest of your project
COPY . /app

# streamlit must bind to all interfaces in a container
ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ENABLECORS=false \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app/main.py"]
