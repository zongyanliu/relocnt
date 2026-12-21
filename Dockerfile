# CPU image. The head is small and the thresholds are frozen, so scoring needs no GPU.
# A GPU only helps when embedding many sequences with the language model; for that, start
# from a CUDA base and install the embed extra.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ntermset
COPY pyproject.toml README.md LICENSE ./
COPY ntermset ./ntermset
COPY release ./release
COPY example ./example

# torch comes from the CPU index on its own; combining it with PyPI in one command
# resolves to the CUDA build and adds several gigabytes.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir .

# Confirm at build time that the release reproduces inside the image.
RUN ntermset-selfcheck

WORKDIR /work
ENTRYPOINT ["ntermset"]
