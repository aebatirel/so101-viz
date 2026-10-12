#!/usr/bin/env bash
# Provision the AWS RoboMaker Small House World (ros1 branch, MIT) into
# output/aws_small_house/{worlds,models,maps} for the `house` benchmark.
#
#   docker/house.sh
#
# Set HOUSE_SRC=/path/to/aws-robomaker-small-house-world to copy a local clone
# instead of downloading. The models are large, so this is done once and kept
# out of git (output/ is gitignored).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${REPO_ROOT}/output/aws_small_house"
SRC="${HOUSE_SRC:-}"
URL="https://github.com/aws-robotics/aws-robomaker-small-house-world"

if [ ! -d "${DEST}/models" ]; then
  if [ -n "${SRC}" ] && [ -d "${SRC}" ]; then
    mkdir -p "${DEST}"
    cp -r "${SRC}/worlds" "${SRC}/models" "${SRC}/maps" "${DEST}/"
  else
    rm -rf "${DEST}"
    git clone --depth 1 --branch ros1 --filter=blob:none --sparse "${URL}" "${DEST}"
    git -C "${DEST}" sparse-checkout set worlds models maps
  fi
fi

cat > "${DEST}/NOTICE.md" <<'EOF'
# AWS RoboMaker Small House World

Source: https://github.com/aws-robotics/aws-robomaker-small-house-world (branch `ros1`)
Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
License: MIT (see the upstream LICENSE).

Used unmodified as the `house` benchmark scene: `worlds/small_house.world`,
`models/` (GAZEBO_MODEL_PATH), and `maps/turtlebot3_waffle_pi/{map.pgm,map.yaml}`
(2-D SLAM occupancy, 0.05 m/px, origin (-12.5, -12.5)).
EOF

echo "Provisioned ${DEST}"
