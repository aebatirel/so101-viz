#!/usr/bin/env bash
# Run the development container with WSLg GUI passthrough.
#
#   docker/run.sh                 -> interactive shell in /workspace
#   docker/run.sh ros2 launch ... -> run a single command, then exit
#
# GUI notes (WSL2 / WSLg):
#   * Gazebo Classic opens a Qt/OpenGL window on the WSLg X server (DISPLAY=:0).
#   * Software rendering (llvmpipe) is forced to avoid GPU passthrough issues.
#   * QT_X11_NO_MITSHM=1 avoids a common shared-memory crash on WSLg.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-arm4r_gazebo:humble}"

# Best-effort: allow the container's root user to talk to the host X server.
if command -v xhost >/dev/null 2>&1; then
  xhost +local:root >/dev/null 2>&1 || true
fi

# All generated artifacts (plans, URDF, world, CSV, GIFs, figures) go here.
mkdir -p "${REPO_ROOT}/output"

# WSLg X11 socket (created by the WSL2 GUI stack).
X11_MOUNT=()
if [ -d /tmp/.X11-unix ]; then
  X11_MOUNT=(-v /tmp/.X11-unix:/tmp/.X11-unix:rw)
fi

exec docker run --rm -it \
  --net=host \
  --ipc=host \
  --privileged \
  -e DISPLAY="${DISPLAY:-:0}" \
  -e WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}" \
  -e XDG_RUNTIME_DIR=/tmp/runtime-root \
  -e QT_X11_NO_MITSHM=1 \
  -e LIBGL_ALWAYS_SOFTWARE=1 \
  -e MPLBACKEND=Agg \
  -e ARM4R_DATA_DIR=/workspace/output \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" \
  "${X11_MOUNT[@]}" \
  -v "${REPO_ROOT}":/workspace \
  -w /workspace \
  "${IMAGE_TAG}" \
  "${@:-bash}"
