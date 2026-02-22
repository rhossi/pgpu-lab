FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ARG PG_MAJOR=17
ARG DEBIAN_FRONTEND=noninteractive

# ── System build tools ─────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git ca-certificates curl gnupg lsb-release \
        pkg-config libssl-dev libreadline-dev zlib1g-dev libicu-dev \
        bison flex libclang-dev sudo locales \
        python3 python3-pip python3-venv software-properties-common \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

# GCC 14 for VectorChord's aarch64 fp16 SIMD (installed but NOT default;
# nvcc only supports GCC <= 13, so the system default stays at GCC 13)
RUN apt-get update \
    && apt-get install -y gcc-14 g++-14 \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8

# ── PostgreSQL 17 from PGDG ───────────────────────────────────────
RUN curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
        | gpg --dearmor -o /usr/share/keyrings/pgdg.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/pgdg.gpg] \
        http://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        postgresql-${PG_MAJOR} \
        postgresql-server-dev-${PG_MAJOR} \
        postgresql-contrib-${PG_MAJOR} \
        postgresql-${PG_MAJOR}-pgvector \
    && rm -rf /var/lib/apt/lists/*

# ── Miniforge (conda) for cuVS ────────────────────────────────────
RUN curl -fsSL "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh" \
        -o /tmp/miniforge.sh \
    && bash /tmp/miniforge.sh -b -p /opt/conda \
    && rm /tmp/miniforge.sh

ENV PATH="/opt/conda/bin:${PATH}"

# cuVS C library v25.12 (PGPU links against this via its Rust FFI crate)
RUN conda install -y -c rapidsai -c conda-forge -c nvidia \
        libcuvs=25.12 cuda-version=12.6 \
    && conda clean -afy

ENV LIBRARY_PATH="/opt/conda/lib:${LIBRARY_PATH}"
ENV LD_LIBRARY_PATH="/opt/conda/lib:${LD_LIBRARY_PATH}"
ENV CPATH="/opt/conda/include:${CPATH}"
ENV CMAKE_PREFIX_PATH="/opt/conda:${CMAKE_PREFIX_PATH}"

# Make conda libs (libcuvs_c.so etc.) visible system-wide so PostgreSQL
# can load pgpu.so even when running as the postgres user via sudo
RUN echo "/opt/conda/lib" > /etc/ld.so.conf.d/conda.conf && ldconfig

# ── Rust toolchain ─────────────────────────────────────────────────
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain stable

ENV PATH="/root/.cargo/bin:${PATH}"

# ── cargo-pgrx from git tag v0.16.1 (must match PGPU's Cargo.toml) ─
RUN cargo install --git https://github.com/pgcentralfoundation/pgrx \
        --tag v0.16.1 cargo-pgrx --locked --force \
    && cargo pgrx init --pg${PG_MAJOR}=/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config

# ── VectorChord via PGXN (as recommended by PGPU README) ──────────
# Use GCC 14 only here — VectorChord's SIMD needs it on aarch64
RUN pip install --break-system-packages pgxnclient \
    && CC=gcc-14 CXX=g++-14 pgxn install vchord

# ── CMake >= 3.30.4 (required by cuvs-sys) ─────────────────────────
# Ubuntu 24.04 ships 3.28.3 which is too old; pip provides 3.31+
RUN pip install --break-system-packages cmake

# ── PGPU extension ─────────────────────────────────────────────────
RUN git clone --depth 1 https://github.com/EnterpriseDB/pgpu.git /tmp/pgpu \
    && cd /tmp/pgpu \
    && BINDGEN_EXTRA_CLANG_ARGS="-I/usr/local/cuda/include -I/opt/conda/include" \
       CUDA_HOME=/usr/local/cuda \
       cargo pgrx install \
        --pg-config=/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config \
        --release \
    && rm -rf /tmp/pgpu

# ── Runtime ────────────────────────────────────────────────────────
ENV PATH="/usr/lib/postgresql/${PG_MAJOR}/bin:${PATH}"
ENV CUDA_HOME=/usr/local/cuda
ENV PG_MAJOR=${PG_MAJOR}

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

EXPOSE 5432
VOLUME /var/lib/postgresql/data

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
