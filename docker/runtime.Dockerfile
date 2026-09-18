# Runtime environment for the challenge. Two stages, because everything the builder
# needs to *compile* wheels is dead weight at run time: build-essential, cmake,
# pkg-config and libeigen3-dev are hundreds of MB that a single-stage build leaves in
# the image forever. The runtime stage keeps only the interpreter and the two shared
# libraries open3d actually links against (libgl1 for the loader, libgomp1 for OpenMP).
#
# The image has no COPY from the build context: the repo and the scenario data arrive
# by bind mount (see run_all.sh). So nothing here needs the repo to build, and pruning
# files from the repo does not change the image -- only these two stages do.
#
# docs/RULES.md pins the contract to this exact path, so the filename is part of the
# interface; keep the two-stage body behind it rather than adding a sibling Dockerfile.

# ------------------------- stage 1: builder -------------------------
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3-pip \
        build-essential \
        cmake \
        pkg-config \
        libeigen3-dev \
        libgl1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# --target installs everything into /opt/py so the runtime stage can copy it as one
# directory rather than replaying pip.
#
# These are PINNED. Unpinned, this resolves whatever is newest at build time, and that is
# not a theoretical concern: open3d 0.20.0 landed after the first cut of this image and its
# non-CUDA payload is 907 MB against 0.19.0's 271 MB, so the same Dockerfile silently
# produced an image ~640 MB larger. The rest of the pipeline is developed and measured
# against these versions (see the repo .venv), so an unpinned build can also swap the ICP
# backend underneath the code without anyone noticing.
#
# `onnxruntime` is deliberately absent: nothing in baselines/, eval/ or tools/ imports it,
# so it was pure payload.
RUN python3.12 -m pip install --no-cache-dir --break-system-packages --target=/opt/py \
        numpy==2.5.3 \
        scipy==1.18.1 \
        open3d==0.19.0 \
        opencv-python-headless==5.0.0.93 \
        pillow==12.3.0 \
        matplotlib==3.11.2

# The Linux open3d wheel is a CUDA build and ships ~800 MB of CUDA runtime under
# open3d/cuda that a CPU-only entrypoint never loads. Dropping it is the single biggest
# size lever here; open3d imports and runs fine without it.
RUN rm -rf /opt/py/open3d/cuda

# ------------------------- stage 2: runtime -------------------------
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/py

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        libgl1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/py /opt/py

WORKDIR /workspace
