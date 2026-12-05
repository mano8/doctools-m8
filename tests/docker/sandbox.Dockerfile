# Test image for the privileged sandbox suite (T42): the Debian runtime the
# media image builds on, its libseccomp (the suite regenerates the pinned
# seccomp programs with it), and the package with its test extras.
# Run with exactly the D-25 capability set (see .github/workflows/CI.yaml).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /src
COPY requirements/sandbox.txt /tmp/sandbox.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/sandbox.txt
COPY . /src
RUN pip install --no-cache-dir -e ".[pdf,sandbox,test]" \
    && python -c "from tests.seccomp_build import libseccomp_version as v; print(v())"
