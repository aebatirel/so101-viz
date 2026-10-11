#!/usr/bin/env bash
# Build the ROS 2 Humble + Gazebo Classic development image.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-arm4r_gazebo:humble}"

echo "Building ${IMAGE_TAG} from ${REPO_ROOT}/Dockerfile"
docker build -t "${IMAGE_TAG}" "${REPO_ROOT}"
echo "Done. Run the container with docker/run.sh"
