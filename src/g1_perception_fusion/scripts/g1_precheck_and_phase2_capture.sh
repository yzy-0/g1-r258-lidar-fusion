#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
rgb=${G1_RGB_TOPIC:-/camera/color/image_raw}
det=${G1_DET_TOPIC:-/vision_msgs/vision_msgs/Detections}
depth=${G1_DEPTH_TOPIC:-/camera/aligned_depth_to_color/image_raw}
lidar=${G1_LIDAR_TOPIC:-/livox/lidar}
info=${G1_INFO_TOPIC:-/camera/color/camera_info}
geom=${G1_GEOM_TOPIC:-/sparse_geom/points}
tracks=${G1_TRACKS_TOPIC:-/perception/tracked_objects_3d}

show() {
    printf '\n== %s ==\n' "$*"
    "$@" || printf '[unavailable: exit %s]\n' "$?" >&2
}

case ${1:-} in
    --precheck)
        echo 'Read-only: investigate 2026-12-17 15:23:13 +08:00. Previous boot may not be that boot; check boot IDs.'
        show journalctl --list-boots --no-pager
        show journalctl -b -1 -n 100 --no-pager
        show journalctl -k -b -1 -p warning -n 100 --no-pager
        show journalctl -u inuservice -b -1 -n 60 --no-pager
        show ls -la /sys/fs/pstore /var/lib/systemd/pstore
        for file in /sys/fs/pstore/* /var/lib/systemd/pstore/*; do
            [[ -f $file && -r $file ]] || continue
            show tail -n 60 -- "$file"
        done
        show systemctl --no-pager status inuservice
        show free -h
        show uptime
        show timeout 5s rosnode list
        echo 'Review power, thermal, watchdog, OOM, shutdown and camera ownership evidence before release.'
        ;;
    --capture)
        if [[ $# != 4 || $2 != --safety-cleared || ! $4 =~ ^[1-9][0-9]*$ ]]; then
            echo 'Usage: --capture --safety-cleared NEW.bag DURATION_SECONDS' >&2; exit 2
        fi
        [[ $3 == *.bag && ! -e $3 && ! -e $3.active && -d $(dirname -- "$3") ]] || {
            echo 'Use a new .bag path in an existing output directory.' >&2; exit 2;
        }
        topics=("$rgb" "$det" "$depth" "$lidar" "$info" "$geom" "$tracks")
        published=$(timeout 5s rostopic list)
        for topic in "${topics[@]}"; do
            grep -Fxq -- "$topic" <<<"$published" || { echo "Missing topic: $topic" >&2; exit 1; }
        done
        echo 'Keep G1 stationary. Reserve a separate target pose/recording for independent calibration holdout.'
        exec rosbag record --duration="$4" --buffsize="${G1_BAG_BUFFER_MB:-64}" -O "$3" "${topics[@]}"
        ;;
    --verify)
        if [[ $# != 2 ]]; then echo 'Usage: --verify BAG_OR_SYNC_LOG' >&2; exit 2; fi
        if [[ $2 == *.bag ]]; then
            exec python3 "$here/../tools/phase2_bag_sync.py" "$2" "$rgb" "$det" "$depth"
        fi
        exec python3 "$here/../tools/verify_phase2_phase4_gates.py" sync "$2"
        ;;
    *) echo 'Usage: --precheck | --capture --safety-cleared NEW.bag SECONDS | --verify BAG_OR_SYNC_LOG' >&2; exit 2 ;;
esac
