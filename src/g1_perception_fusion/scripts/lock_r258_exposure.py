#!/usr/bin/env python3
import time
import rospy
import dynamic_reconfigure.client


def main():
    rospy.init_node("r258_lock_rgb_exposure", anonymous=False)
    delay_sec = float(rospy.get_param("~delay_sec", 4.0))
    target_node = str(rospy.get_param("~target_node", "/inudev_ros_nodelet"))
    sensor_id = int(rospy.get_param("~sensor_id", 2))
    exposure_us = float(rospy.get_param("~exposure_us", 6000.0))
    analog_gain = float(rospy.get_param("~analog_gain", 3.0))

    if delay_sec > 0.0:
        time.sleep(delay_sec)
    if rospy.is_shutdown():
        return

    try:
        client = dynamic_reconfigure.client.Client(target_node, timeout=8.0)
        client.update_configuration({
            "Auto_Sensor_Control": False,
            "Sensor_ID": sensor_id,
            "Exposure": exposure_us,
            "Analog_Gain": analog_gain,
        })
        rospy.loginfo(
            "Locked R258 exposure on %s (Sensor_ID=%d, Exposure=%.1fus, Analog_Gain=%.2f)",
            target_node, sensor_id, exposure_us, analog_gain,
        )
    except Exception as exc:
        rospy.logwarn("Failed to lock R258 exposure on %s: %s", target_node, exc)


if __name__ == "__main__":
    main()
