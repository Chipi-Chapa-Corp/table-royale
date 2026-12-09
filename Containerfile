FROM docker.io/library/caddy:2-alpine

RUN apk add --no-cache python3 ca-certificates

WORKDIR /app
COPY server/api.py /app/api.py
COPY server/arena_runner /app/arena_runner
RUN chmod +x /app/arena_runner
COPY server/assets /app/assets
COPY Caddyfile /etc/caddy/Caddyfile
COPY dist /srv

ENV DB_PATH=/data/table_royale.db
ENV API_PORT=8081
ENV RUNNER_BIN=/app/arena_runner
ENV ASSETS_DIR=/app/assets
ENV BET_COUNTDOWN_SECS=300

EXPOSE 8080

CMD ["sh", "-c", "python3 /app/api.py & exec caddy run --config /etc/caddy/Caddyfile --adapter caddyfile"]
