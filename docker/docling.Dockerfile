# The [docling] worker image target (T65): optional, and installed by no fleet
# stack. A separate image, because Docling brings torch and two models: see
# "Docling extra" in README.md for its size, memory and thread footprint.
#
#   docker build -f docker/docling.Dockerfile --target worker -t doctools-docling .
#
# Build time is the only time the network is used:
#   * requirements/docling.txt is installed with --require-hashes (CPU torch);
#   * every pinned model file is fetched at its commit and verified by SHA-256
#     (docker/fetch_docling_models.py), then made read-only;
#   * /etc/doctools-m8/build-manifest.json records the base image, the lock's
#     hash, every installed package and every model digest.
# At run time the image is offline: HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE are
# set (DoclingParser refuses to start without them), the models are verified
# again before they load, and CI runs the suite with --network none.
#
# Target `test` adds the test tools and the Docling suite (CI job `docling`).

ARG BASE_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

FROM ${BASE_IMAGE} AS worker
ARG BASE_IMAGE
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DOCLING_SECURITY_REFUSE_UNPINNED_REMOTE_CODE=1 \
    OMP_NUM_THREADS=1 \
    DOCTOOLS_DOCLING_MODELS=/opt/doctools-m8/docling-models

COPY requirements/docling.txt /etc/doctools-m8/docling.txt
RUN pip install --no-cache-dir --require-hashes --no-deps \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /etc/doctools-m8/docling.txt

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY doctools_m8 ./doctools_m8
COPY docker/fetch_docling_models.py ./
RUN pip install --no-cache-dir --no-deps . \
    && pip check \
    && python -I fetch_docling_models.py "$DOCTOOLS_DOCLING_MODELS" \
    && chmod -R a-w "$DOCTOOLS_DOCLING_MODELS" \
    && python -I -m doctools_m8.docling_models manifest \
        --base-image "$BASE_IMAGE" \
        --requirements-lock /etc/doctools-m8/docling.txt \
        --out /etc/doctools-m8/build-manifest.json \
    && chmod a-w /etc/doctools-m8/build-manifest.json \
    && python -I -m doctools_m8.docling_models verify "$DOCTOOLS_DOCLING_MODELS"
WORKDIR /
RUN rm -rf /build

FROM worker AS test
ENV DOCTOOLS_DOCLING_REQUIRED=1
WORKDIR /src
COPY . /src
RUN pip install --no-cache-dir --no-deps -e . \
    && pip install --no-cache-dir "pytest>=8.0" "pytest-cov>=6.0" "coverage>=7.0" \
        "hypothesis>=6.100" "mypy>=1.14.0" \
    && pip check
