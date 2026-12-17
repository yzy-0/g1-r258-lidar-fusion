#!/usr/bin/env bash
set -euo pipefail

if [[ -z ${DISPLAY:-} ]]; then
    echo 'DISPLAY is unset; run this inside the NoMachine X11 desktop.' >&2
    exit 2
fi
case ${1:-} in
    live)
        shift
        : "${INUDEV_ROOT:?Set INUDEV_ROOT to the installed SDK directory}"
        : "${R258_VIEWER:?Set R258_VIEWER to the built viewer executable}"
        [[ -x $R258_VIEWER && -r $INUDEV_ROOT/lib/libInuStreams.so ]] || {
            echo 'Viewer or InuStreams library missing.' >&2; exit 2;
        }
        export LD_LIBRARY_PATH="$INUDEV_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        nodes=$(timeout 5s rosnode list) || { echo 'Cannot confirm ROS ownership; source the live ROS workspace first.' >&2; exit 2; }
        if grep -qi inudev <<<"$nodes" || pgrep -af '[i]nudev_ros_nodelet'; then
            echo 'R258 ROS driver detected. Do not run the SDK viewer concurrently.' >&2
            exit 2
        fi
        exec "$R258_VIEWER" "$@"
        ;;
    image)
        shift
        exec rosrun rqt_image_view rqt_image_view "${1:-/perception/debug_image}"
        ;;
    rviz)
        shift
        exec rosrun rviz rviz "$@"
        ;;
    *) echo 'Usage: r258_nomachine.sh live [viewer args] | image [topic] | rviz [args]' >&2; exit 2 ;;
esac
