#include "g1_perception_fusion/sparse_geom_supplement.hpp"

#include <ros/ros.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/PointField.h>
#include <std_msgs/String.h>

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace g1_perception_fusion {

class SparseGeomNode {
 public:
  SparseGeomNode()
      : nh_("/g1_r258_fusion_test"), private_nh_("~"),
        config_(loadConfig()), supplement_(config_), last_valid_receipt_(Clock::now()) {
    output_frame_id_ = parameter<std::string>("output_frame_id", "");
    points_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("sparse_geom/points", 1);
    status_pub_ = nh_.advertise<std_msgs::String>("sparse_geom/status", 1);
    camera_info_sub_ = nh_.subscribe(
        parameter<std::string>("camera_info_topic", "/camera/color/camera_info"),
        1, &SparseGeomNode::onCameraInfo, this);
    depth_sub_ = nh_.subscribe(
        parameter<std::string>("depth_topic", "/camera/aligned_depth_to_color/image_raw"),
        1, &SparseGeomNode::onDepth, this);
    // Wall scheduling plus a monotonic receipt clock also detects a paused /clock.
    watchdog_ = nh_.createWallTimer(ros::WallDuration(0.1), &SparseGeomNode::onWatchdog, this);
  }

 private:
  using Clock = std::chrono::steady_clock;

  template <typename T>
  T parameter(const std::string& name, T fallback) const {
    T value;
    if (private_nh_.hasParam(name)) {
      if (!private_nh_.getParam(name, value)) {
        throw std::invalid_argument("Invalid private parameter " + name);
      }
      return value;
    }
    const std::string key = "sparse_geom/" + name;
    if (nh_.hasParam(key)) {
      if (!nh_.getParam(key, value)) {
        throw std::invalid_argument("Invalid namespace parameter " + key);
      }
      return value;
    }
    return fallback;
  }

  std::size_t positiveSize(const std::string& name, std::size_t fallback) const {
    const int value = parameter<int>(name, static_cast<int>(fallback));
    if (value <= 0) throw std::invalid_argument(name + " must be positive");
    return static_cast<std::size_t>(value);
  }

  SparseGeomConfig loadConfig() const {
    SparseGeomConfig c;
    c.min_depth_m = parameter<double>("min_depth_m", c.min_depth_m);
    c.max_depth_m = parameter<double>("max_depth_m", c.max_depth_m);
    c.voxel_size_m = parameter<double>("voxel_size_m", c.voxel_size_m);
    c.stride_px = positiveSize("stride_px", c.stride_px);
    c.min_points_per_voxel = positiveSize("min_points_per_voxel", c.min_points_per_voxel);
    c.ground_y_max_m = parameter<double>("ground_y_max_m", c.ground_y_max_m);
    c.min_output_height_m = parameter<double>("min_output_height_m", c.min_output_height_m);
    c.max_output_points = positiveSize("max_output_points", c.max_output_points);
    c.depth_max_age_ms = parameter<double>("depth_max_age_ms", c.depth_max_age_ms);
    c.confirm_frames = positiveSize("confirm_frames", c.confirm_frames);
    c.adaptive_ground = parameter<bool>("adaptive_ground", c.adaptive_ground);
    c.apply_output_transform = parameter<bool>("apply_output_transform", c.apply_output_transform);
    const auto rotation = parameter<std::vector<double>>("optical_to_output_R", {});
    const auto translation = parameter<std::vector<double>>("optical_to_output_t", {});
    if (!rotation.empty()) {
      if (rotation.size() != c.optical_to_output_R.size()) throw std::invalid_argument("optical_to_output_R must have length 9");
      std::copy(rotation.begin(), rotation.end(), c.optical_to_output_R.begin());
    }
    if (!translation.empty()) {
      if (translation.size() != c.optical_to_output_t.size()) throw std::invalid_argument("optical_to_output_t must have length 3");
      std::copy(translation.begin(), translation.end(), c.optical_to_output_t.begin());
    }
    if (c.apply_output_transform && (rotation.empty() || translation.empty()))
      throw std::invalid_argument("output transform requires optical_to_output_R and optical_to_output_t");
    if (c.max_output_points > std::numeric_limits<std::uint32_t>::max() / 12u) {
      throw std::invalid_argument("max_output_points exceeds PointCloud2 row_step capacity");
    }
    return c;
  }

  static bool validIntrinsics(const sensor_msgs::CameraInfo& info) {
    return info.width > 0 && info.height > 0 &&
           std::isfinite(info.K[0]) && info.K[0] > 0 &&
           std::isfinite(info.K[4]) && info.K[4] > 0 &&
           std::isfinite(info.K[2]) && std::isfinite(info.K[5]);
  }

  static double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }

  void onCameraInfo(const sensor_msgs::CameraInfoConstPtr& info) {
    camera_info_ = info;
    if (!validIntrinsics(*info)) {
      reject("INVALID_INPUT", currentAgeMs(), 0.0);
    }
  }

  void onDepth(const sensor_msgs::ImageConstPtr& image) {
    const auto started = Clock::now();
    output_header_ = image->header;
    if (!output_frame_id_.empty()) output_header_.frame_id = output_frame_id_;
    const double now_s = ros::Time::now().toSec();
    const double stamp_s = image->header.stamp.toSec();
    const double age_ms = (now_s - stamp_s) * 1000.0;
    // Widen before multiplying so malformed dimensions cannot wrap the checks.
    const std::uint64_t expected_step = static_cast<std::uint64_t>(image->width) * 2u;
    const std::uint64_t expected_bytes = static_cast<std::uint64_t>(image->step) * image->height;
    if ((image->encoding != "mono16" && image->encoding != "16UC1") ||
        image->is_bigendian != 0 || image->width == 0 || image->height == 0 ||
        image->step != expected_step || image->data.size() != expected_bytes ||
        now_s < stamp_s) {
      reject("INVALID_INPUT", age_ms, elapsedMs(started));
      return;
    }
    if (!camera_info_) {
      reject("NO_CAMERA_INFO", age_ms, elapsedMs(started));
      return;
    }
    if (!validIntrinsics(*camera_info_) || camera_info_->width != image->width ||
        camera_info_->height != image->height) {
      reject("INVALID_INPUT", age_ms, elapsedMs(started));
      return;
    }
    // Decode explicitly. The ROS byte buffer may be unaligned and input is little-endian.
    std::vector<std::uint16_t> depth(image->data.size() / 2u);
    for (std::size_t i = 0; i < depth.size(); ++i) {
      depth[i] = static_cast<std::uint16_t>(image->data[2u * i]) |
                 static_cast<std::uint16_t>(static_cast<std::uint16_t>(image->data[2u * i + 1u]) << 8u);
    }
    // Clear history even if a recovered depth callback runs before the timer.
    if (elapsedMs(last_valid_receipt_) > config_.depth_max_age_ms) supplement_.reset();
    const auto& k = camera_info_->K;
    const auto result = supplement_.process(depth, image->width, image->height,
                                            {k[0], k[4], k[2], k[5]}, stamp_s, now_s);
    if (result.status != SparseGeomStatus::OK) {
      reject(result.status == SparseGeomStatus::STALE ? "STALE" : "INVALID_INPUT",
             age_ms, elapsedMs(started));
      return;
    }
    last_valid_receipt_ = started;
    last_valid_stamp_ = image->header.stamp;
    have_valid_depth_ = true;
    publish("OK", result.points, age_ms, elapsedMs(started), result.ground);
  }

  double currentAgeMs() const {
    const double receipt_age = elapsedMs(last_valid_receipt_);
    if (!have_valid_depth_) return receipt_age;
    const double stamp_age = (ros::Time::now().toSec() - last_valid_stamp_.toSec()) * 1000.0;
    return stamp_age > receipt_age ? stamp_age : receipt_age;
  }

  void onWatchdog(const ros::WallTimerEvent&) {
    if (currentAgeMs() > config_.depth_max_age_ms) {
      reject("STALE", currentAgeMs(), 0.0);
    }
  }

  void reject(const char* status, double age_ms, double proc_ms) {
    supplement_.reset();
    publish(status, {}, age_ms, proc_ms);
  }

  static void appendFloat(std::vector<std::uint8_t>& bytes, double value) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "PointCloud2 requires IEEE-754 float32");
    const float coordinate = static_cast<float>(value);
    std::uint32_t bits;
    std::memcpy(&bits, &coordinate, sizeof(bits));
    for (unsigned shift = 0; shift < 32; shift += 8) {
      bytes.push_back(static_cast<std::uint8_t>((bits >> shift) & 0xffu));
    }
  }

  void publish(const char* status, const std::vector<Point3D>& points,
               double age_ms, double proc_ms, GroundEstimate ground = {}) {
    sensor_msgs::PointCloud2 cloud;
    cloud.header = output_header_;
    if (!output_frame_id_.empty()) cloud.header.frame_id = output_frame_id_;
    cloud.height = 1;
    cloud.width = static_cast<std::uint32_t>(points.size());
    cloud.fields.resize(3);
    const char* names[] = {"x", "y", "z"};
    for (std::uint32_t i = 0; i < 3; ++i) {
      cloud.fields[i].name = names[i];
      cloud.fields[i].offset = i * 4u;
      cloud.fields[i].datatype = sensor_msgs::PointField::FLOAT32;
      cloud.fields[i].count = 1;
    }
    cloud.is_bigendian = false;
    cloud.point_step = 12;
    cloud.row_step = cloud.width * cloud.point_step;
    cloud.is_dense = true;
    cloud.data.reserve(cloud.row_step);
    for (const auto& point : points) {
      appendFloat(cloud.data, point.x);
      appendFloat(cloud.data, point.y);
      appendFloat(cloud.data, point.z);
    }
    points_pub_.publish(cloud);
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << "status=" << status << " points=" << points.size()
         << std::fixed << std::setprecision(3)
         << " age_ms=" << age_ms << " proc_ms=" << proc_ms;
    const char* mode = ground.mode == GroundMode::FIT ? "FIT" :
                       ground.mode == GroundMode::HELD ? "HELD" :
                       ground.mode == GroundMode::PRIOR ? "PRIOR" : "DISABLED";
    text << " stamp_ns=" << output_header_.stamp.toNSec() << " ground=" << mode << " inliers=" << ground.inliers << "/" << ground.samples
         << " plane=" << ground.a << "," << ground.b << "," << ground.c;
    std_msgs::String message;
    message.data = text.str();
    status_pub_.publish(message);
  }

  ros::NodeHandle nh_;
  ros::NodeHandle private_nh_;
  SparseGeomConfig config_;
  SparseGeomSupplement supplement_;
  std::string output_frame_id_;
  ros::Publisher points_pub_;
  ros::Publisher status_pub_;
  ros::Subscriber camera_info_sub_;
  ros::Subscriber depth_sub_;
  ros::WallTimer watchdog_;
  sensor_msgs::CameraInfoConstPtr camera_info_;
  std_msgs::Header output_header_;
  Clock::time_point last_valid_receipt_;
  ros::Time last_valid_stamp_;
  bool have_valid_depth_ = false;
};

}  // namespace g1_perception_fusion

int main(int argc, char** argv) {
  ros::init(argc, argv, "sparse_geom_node");
  try {
    g1_perception_fusion::SparseGeomNode node;
    // Single-threaded callbacks serialize core state, CameraInfo and watchdog access.
    ros::spin();
  } catch (const std::exception& error) {
    ROS_FATAL_STREAM("sparse_geom_node: " << error.what());
    return 1;
  }
  return 0;
}
