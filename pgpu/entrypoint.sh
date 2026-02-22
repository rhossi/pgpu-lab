#!/usr/bin/env bash
set -euo pipefail

PGDATA="${PGDATA:-/var/lib/postgresql/data}"
PG_MAJOR="${PG_MAJOR:-17}"
PG_BIN="/usr/lib/postgresql/${PG_MAJOR}/bin"
POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-benchmark}"

export PATH="${PG_BIN}:${PATH}"
export LD_LIBRARY_PATH="/opt/conda/lib:${LD_LIBRARY_PATH:-}"

if [ ! -s "$PGDATA/PG_VERSION" ]; then
    echo "==> Initialising PGPU database cluster (PG ${PG_MAJOR}) …"
    mkdir -p "$PGDATA"
    chown -R postgres:postgres "$PGDATA"
    sudo -u postgres "${PG_BIN}/initdb" -D "$PGDATA"

    {
        echo "shared_preload_libraries = 'vector,vchord'"
        echo "listen_addresses = '*'"
        echo "shared_buffers = 4GB"
        echo "work_mem = 1GB"
        echo "max_worker_processes = 32"
        echo "maintenance_work_mem = 2GB"
    } >> "$PGDATA/postgresql.conf"

    echo "host all all 0.0.0.0/0 md5" >> "$PGDATA/pg_hba.conf"

    sudo -u postgres "${PG_BIN}/pg_ctl" -D "$PGDATA" -o "-c listen_addresses=''" -w start
    sudo -u postgres "${PG_BIN}/psql" -c "ALTER USER postgres PASSWORD '${POSTGRES_PASSWORD}';"
    sudo -u postgres "${PG_BIN}/psql" -c "CREATE EXTENSION IF NOT EXISTS vector;"
    sudo -u postgres "${PG_BIN}/psql" -c "CREATE EXTENSION IF NOT EXISTS vchord CASCADE;"
    sudo -u postgres "${PG_BIN}/psql" -c "CREATE EXTENSION IF NOT EXISTS pgpu CASCADE;"
    sudo -u postgres "${PG_BIN}/pg_ctl" -D "$PGDATA" -m fast -w stop
fi

echo "==> Starting PostgreSQL with PGPU …"
exec sudo -u postgres "${PG_BIN}/postgres" -D "$PGDATA"
