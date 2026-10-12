# ROS 2 Humble + Gazebo Classic 11, with the Python stack required by the
# offline planner (scikit-fmm) and the computed-torque controller.
#
# Build:  docker/build.sh
# Run:    docker/run.sh
FROM osrf/ros:humble-desktop-full

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble

# --- ROS 2 control + Gazebo Classic bridge + tooling ---
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-ros2-control \
        ros-humble-ros2-controllers \
        ros-humble-gazebo-ros-pkgs \
        ros-humble-gazebo-plugins \
        ros-humble-gazebo-ros2-control \
        ros-humble-controller-manager \
        ros-humble-xacro \
        ros-humble-robot-state-publisher \
        ros-humble-joint-state-publisher \
        ros-humble-tf2-ros \
        ros-humble-tf-transformations \
        python3-colcon-common-extensions \
        python3-pip \
        python3-numpy \
        python3-scipy \
        python3-matplotlib \
        python3-pil \
        mesa-utils \
        libgl1-mesa-dri \
        libglu1-mesa \
        build-essential \
        python3-dev \
        meson \
        ninja-build \
        cargo \
        rustc \
        && rm -rf /var/lib/apt/lists/*

# --- Python build/runtime deps: scikit-fmm (meson-python) + maturin (Rust->py) ---
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
 && python3 -m pip install --no-cache-dir scikit-fmm maturin

# Headless-friendly matplotlib for the offline figures/GIFs.
ENV MPLBACKEND=Agg

# Source the ROS environment for every interactive/exec shell in the container.
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc \
 && echo "[ -f /workspace/ros2_ws/install/setup.bash ] && source /workspace/ros2_ws/install/setup.bash" >> /root/.bashrc

WORKDIR /workspace
CMD ["bash"]
