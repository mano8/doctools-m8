#!/usr/bin/env bash
# The privileged sandbox suite (T42), run in the test image with exactly the
# D-25 capability set; the pinned ffprobe suite in the same image plus
# Debian's ffprobe; a start-up smoke of the real entry point; then the
# deployment scenarios (tests/docker/scenarios.py, host python3).
#
#   tests/docker/run-privileged.sh    # build, suites, smoke, scenarios
#
# Needs Docker and a Docker data root on ext4 or xfs (the smoke's volume).
set -euo pipefail

cd "$(dirname "$0")/../.."
IMAGE="${DOCTOOLS_SANDBOX_TEST_IMAGE:-doctools-m8-sandbox-test}"
D25=(
  --read-only --network none --ipc none
  --cap-drop ALL
  --cap-add CHOWN --cap-add DAC_READ_SEARCH --cap-add SETUID --cap-add SETGID --cap-add KILL
  --security-opt no-new-privileges
)

docker build -q -f tests/docker/sandbox.Dockerfile -t "$IMAGE" . >/dev/null

work="$(mktemp -d)"
volume="doctools-sandbox-smoke-$$"
gamma="doctools-sandbox-gamma-$$"
container=""
cleanup() {
  [ -n "$container" ] && docker rm -f "$container" >/dev/null 2>&1 || true
  docker volume rm -f "$volume" "$gamma" >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT

echo "== privileged suite"
# Every writable mount is root-owned and not world-writable, as the start-up
# allowlist demands; each /work/<broker> is its own filesystem: alpha too
# small for a ceiling reservation, beta large enough, gamma a named volume on
# the Docker data root (ext4 or xfs: directories take blocks there) and, when
# DOCTOOLS_XFS_VOLUME names a mounted xfs filesystem, delta.
docker volume create "$gamma" >/dev/null
extra=()
if [ -n "${DOCTOOLS_XFS_VOLUME:-}" ]; then
  extra+=(-v "$DOCTOOLS_XFS_VOLUME:/work/delta")
fi
docker run --rm "${D25[@]}" \
  --tmpfs /tmp:rw,exec,mode=755 \
  --tmpfs /dev/mqueue:rw,nosuid,nodev,noexec,mode=755 \
  --tmpfs /work/alpha:rw,nosuid,nodev,noexec,mode=711,size=8m \
  --tmpfs /work/beta:rw,nosuid,nodev,noexec,mode=711,size=64m \
  -v "$gamma:/work/gamma" "${extra[@]}" \
  -e DOCTOOLS_SANDBOX_PRIVILEGED=1 -e DOCTOOLS_REQUIRE_GOLDENS=1 \
  "$IMAGE" \
  python -m pytest -p no:cacheprovider --no-cov -q -rs \
  tests/privileged tests/test_sandbox_seccomp.py 2>&1 | tee "$work/suite.log"
# A child's stdout/stderr go to supervisor pipes and are discarded, never to
# the container log: the flood test's canary must not appear anywhere here.
if grep -q "flood-canary-7d3f" "$work/suite.log"; then
  echo "a child's stream reached the container log" >&2
  exit 1
fi

echo "== pinned ffprobe"
# The default images carry no ffprobe (media Q9); this one adds Debian's, and
# the suite pins its SHA-256 when it configures the supervisor.
docker build -q -f tests/docker/sandbox-ffprobe.Dockerfile \
  --build-arg BASE="$IMAGE" -t "$IMAGE-ffprobe" . >/dev/null
docker run --rm "${D25[@]}" \
  --tmpfs /tmp:rw,exec,mode=755 \
  --tmpfs /dev/mqueue:rw,nosuid,nodev,noexec,mode=755 \
  -e DOCTOOLS_SANDBOX_PRIVILEGED=1 \
  "$IMAGE-ffprobe" \
  python -m pytest -p no:cacheprovider --no-cov -q -rs \
  tests/privileged/test_privileged_ffprobe.py

echo "== start-up smoke"
keys="$work/keys"
mkdir "$keys"

docker run --rm --network none --user "$(id -u):$(id -g)" -v "$keys:/keys" \
  "$IMAGE" python -m doctools_m8.sandbox keygen /keys/seed >/dev/null
chmod 0400 "$keys/seed"  # the deployment form (media D-25); keygen writes 0600
docker volume create "$volume" >/dev/null
brokers='[{"name":"alpha","uid":4242,"gid":4242,"parent_types":["run"],"volume_bytes":1125899906842624,"volume_inodes":1099511627776}]'

# PID 1 is the supervisor; /dev/mqueue is masked; the volume is the only
# writable store; the seed and the build manifest are read-only binds.
container="$(docker run -d "${D25[@]}" \
  --tmpfs /dev/mqueue:rw,nosuid,nodev,noexec,mode=755 \
  -v "$volume:/work/alpha" \
  -v "$keys/seed:/run/secrets/sandbox_attestation_key:ro" \
  -e SANDBOX_BROKERS="$brokers" \
  -e SANDBOX_BUILD_MANIFEST_FILE=/src/pyproject.toml \
  -e SANDBOX_VOLUME_RESERVE_BYTES=0 -e SANDBOX_VOLUME_RESERVE_INODES=0 \
  "$IMAGE" python -m doctools_m8.sandbox)"

for _ in $(seq 60); do
  if docker logs "$container" 2>/dev/null | grep -q '"event": "started"'; then
    break
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$container")" != "true" ]; then
    docker logs "$container"
    echo "the supervisor refused to start" >&2
    exit 1
  fi
  sleep 0.5
done
docker logs "$container" | grep '"event": "started"'
docker stop -t 10 "$container" >/dev/null
code="$(docker inspect -f '{{.State.ExitCode}}' "$container")"
if [ "$code" != "0" ]; then
  docker logs "$container"
  echo "the supervisor exited $code after SIGTERM" >&2
  exit 1
fi
echo "start-up smoke: started, stopped cleanly"

# A zero hard RLIMIT_CORE would leave every child at 0, where a piped
# core_pattern handler on the host still receives its memory: refused.
refused="$(docker run --rm "${D25[@]}" --ulimit core=0:0 \
  --tmpfs /dev/mqueue:rw,nosuid,nodev,noexec,mode=755 \
  -v "$volume:/work/alpha" \
  -v "$keys/seed:/run/secrets/sandbox_attestation_key:ro" \
  -e SANDBOX_BROKERS="$brokers" \
  -e SANDBOX_BUILD_MANIFEST_FILE=/src/pyproject.toml \
  -e SANDBOX_VOLUME_RESERVE_BYTES=0 -e SANDBOX_VOLUME_RESERVE_INODES=0 \
  "$IMAGE" python -m doctools_m8.sandbox 2>&1 || true)"
if ! grep -q "RLIMIT_CORE's hard limit is 0" <<<"$refused"; then
  echo "$refused"
  echo "a zero hard RLIMIT_CORE was not refused" >&2
  exit 1
fi
echo "start-up smoke: a zero hard RLIMIT_CORE refused"

# T42b: the seed is read through ai-sdk-m8's load_seed_file (>= 0.3.2). A
# seed that is group- or other-accessible, or a symbolic link, stops the
# supervisor before it serves, with a refused line naming the rule.
refuse_seed() {  # <description> <expected message> <docker run args...>
  local what="$1" expected="$2"
  shift 2
  local out
  out="$(docker run --rm "${D25[@]}" \
    --tmpfs /dev/mqueue:rw,nosuid,nodev,noexec,mode=755 \
    -v "$volume:/work/alpha" \
    -e SANDBOX_BROKERS="$brokers" \
    -e SANDBOX_BUILD_MANIFEST_FILE=/src/pyproject.toml \
    -e SANDBOX_VOLUME_RESERVE_BYTES=0 -e SANDBOX_VOLUME_RESERVE_INODES=0 \
    "$@" "$IMAGE" python -m doctools_m8.sandbox 2>&1 || true)"
  if ! grep -q '"event": "refused"' <<<"$out" || ! grep -q "$expected" <<<"$out" \
    || grep -q '"event": "started"' <<<"$out"; then
    echo "$out"
    echo "a $what seed was not refused" >&2
    exit 1
  fi
  echo "start-up smoke: a $what seed refused"
}
for mode in 0644 0640; do
  cp "$keys/seed" "$keys/seed-$mode"
  chmod "$mode" "$keys/seed-$mode"
  refuse_seed "$mode" "no group or other permission bit" \
    -v "$keys/seed-$mode:/run/secrets/sandbox_attestation_key:ro"
done
mkdir "$keys/linked"
cp "$keys/seed" "$keys/linked/seed"
ln -s seed "$keys/linked/key"
refuse_seed "symbolic-linked" "must not be a symbolic link" \
  -v "$keys/linked:/keys:ro" \
  -e WORKER_SANDBOX_ATTESTATION_KEY_FILE=/keys/key

echo "== deployment scenarios"
# Several supervisors as PID 1 of their own containers on one volume:
# death mid-job and restart, and replicas racing with one killed.
python3 tests/docker/scenarios.py "$IMAGE"
