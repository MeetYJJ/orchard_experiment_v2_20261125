#!/usr/bin/env bash

# Source this file in every terminal used by the orchard-picking experiment.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "请使用: source $(dirname "${BASH_SOURCE[0]}")/setup_env.sh" >&2
  exit 2
fi

ORCHARD_CONDA_SETUP=/home/nvidia/miniconda3/etc/profile.d/conda.sh
ORCHARD_REALSENSE_RELEASE=/home/nvidia/vision/librealsense-2.57.7/build-python38/Release
ORCHARD_PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1
orchard_install_prefix="$ORCHARD_PROJECT_ROOT/install"

for orchard_required_path in \
  "$ORCHARD_CONDA_SETUP" \
  /opt/ros/foxy/setup.bash \
  "$orchard_install_prefix/local_setup.bash" \
  "$ORCHARD_REALSENSE_RELEASE/pyrealsense2.cpython-38-aarch64-linux-gnu.so"; do
  if [[ ! -e "$orchard_required_path" ]]; then
    echo "缺少运行文件: $orchard_required_path" >&2
    return 1
  fi
done

source "$ORCHARD_CONDA_SETUP" || return 1
conda activate visionyolo || return 1
source /opt/ros/foxy/setup.bash || return 1

# Colcon skips entries already in the environment, even if another overlay
# now precedes them. Remove our entries so the local hooks prepend them again.
orchard_remove_local_paths() {
  local variable path IFS=:
  local -a paths remaining
  for variable in AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH PATH; do
    [[ -v $variable ]] || continue
    read -r -a paths <<< "${!variable}:"
    remaining=()
    for path in "${paths[@]}"; do
      case "$path" in
        "$orchard_install_prefix"|"$orchard_install_prefix/"*|"$ORCHARD_PROJECT_ROOT/build/"*) continue ;;
      esac
      remaining+=("$path")
    done
    printf -v "$variable" '%s' "${remaining[*]}"
  done
}
orchard_remove_local_paths
unset -f orchard_remove_local_paths
source "$orchard_install_prefix/local_setup.bash" || return 1

# The pip pyrealsense2 2.55.1 package fails with this machine's D405 cameras.
# Prefer the locally built 2.57.7 binding and its matching shared library.
export PYTHONPATH="$ORCHARD_REALSENSE_RELEASE${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$ORCHARD_REALSENSE_RELEASE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# All ROS 2 nodes in this experiment run on this computer. A caller can set 0
# before sourcing when remote ROS 2 discovery is intentionally required.
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
# Other orchard copies use domain 0 and expose the same ROS service names.
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-25}"
export ORCHARD_PROJECT_ROOT

echo "orchard environment: Python=$(python --version 2>&1), ROS_DISTRO=$ROS_DISTRO, ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
