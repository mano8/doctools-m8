# The privileged test image plus Debian's ffprobe (T42, media Q9): the "image
# built with the pinned binary". The default images carry no ffprobe; the
# suite pins this binary's SHA-256 when it configures the supervisor.
ARG BASE=doctools-m8-sandbox-test
FROM ${BASE}
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ffprobe -hide_banner -version | head -n 1
