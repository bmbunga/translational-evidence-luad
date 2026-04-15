FROM python:3.10.13-slim

WORKDIR /app

COPY environment/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["bash"]