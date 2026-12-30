# Dockerfile v1: the clinic voice agent (phone_bot.py + MCP hub + 3 servers) in one container.
# Build:  docker build -t clinic-agent .
# Run:    docker run -p 7860:7860 --env-file .env clinic-agent            (phone, Twilio)
#         docker run -p 7860:7860 --env-file .env clinic-agent -t webrtc   (browser)
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements-phone.txt .
RUN pip install -r requirements-phone.txt

# only what the agent needs at runtime (no data/, no training scripts, no .env)
COPY agent.py hub.py phone_bot.py ./
COPY servers/*.py servers/

EXPOSE 7860
# phone: add -x <public domain Twilio reaches>, e.g.  ... clinic-agent -t twilio -x clinic-agent.fly.dev
ENTRYPOINT ["python", "phone_bot.py", "--host", "0.0.0.0"]
CMD ["-t", "twilio"]
