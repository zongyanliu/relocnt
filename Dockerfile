FROM python:3.12-slim
ARG WITH_ESM=0
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
WORKDIR /opt/relocnt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
COPY pyproject.toml README.md LICENSE ./
COPY relocnt ./relocnt
COPY release ./release
COPY example ./example
RUN if [ "$WITH_ESM" = 1 ]; then python -m pip install --no-cache-dir '.[embed]'; \
    else python -m pip install --no-cache-dir .; fi
WORKDIR /work
RUN relocnt-selfcheck
ENTRYPOINT ["relocnt"]
CMD ["--help"]
