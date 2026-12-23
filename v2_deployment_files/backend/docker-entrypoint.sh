#!/bin/sh
set -e

# Create or update the database tables. Safe to run on every start.
echo "Applying database migrations..."
alembic upgrade head

# --proxy-headers makes the visitor's real IP (set by nginx) the one used by the rate limiters.
# "*" is safe here only because this container is never published to the outside: only nginx can reach it.
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 \
    --proxy-headers --forwarded-allow-ips "*"
