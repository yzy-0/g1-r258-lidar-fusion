#include "g1_perception_fusion/semantic_lidar_fusion.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <g1_perception_msgs/SemanticFrame2D.h>
#include <g1_perception_msgs/TrackedObject3DArray.h>
#include <geometry_msgs/Vector3.h>
#include <ros/ros.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <visualization_msgs/MarkerArray.h>
#ifdef G1_HAS_LIVOX_MSG
#include <livox_ros_driver2/CustomMsg.h>
#endif
using g1_perception_fusion::Detection2D;
using g1_perception_fusion::Extrinsics;
using g1_perception_fusion::FusedObject3D;
using g1_perception_fusion::Intrinsics;
using g1_perception_fusion::LidarPoint;
using g1_perception_fusion::SemanticLidarFusion;
namespace {
constexpr double kRotationOrthogonalityTolerance = 1e-2;
constexpr double kRotationDeterminantTolerance = 1e-2;

void ValidateRotation(const std::vector<double>& rotation) {
  if (rotation.size() != 9 || !std::all_of(rotation.begin(), rotation.end(),
      [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument("extrinsics_R must contain nine finite numbers");
  }
  double max_error = 0.0;
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t col = 0; col < 3; ++col) {
      double product = 0.0;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        product += rotation[axis * 3 + row] * rotation[axis * 3 + col];
      }
      if (!std::isfinite(product)) throw std::invalid_argument("Non-finite extrinsics_R Gram matrix");
      max_error = std::max(max_error, std::abs(product - (row == col ? 1.0 : 0.0)));
    }
  }
  const double determinant = rotation[0] * (rotation[4] * rotation[8] - rotation[5] * rotation[7]) -
      rotation[1] * (rotation[3] * rotation[8] - rotation[5] * rotation[6]) +
      rotation[2] * (rotation[3] * rotation[7] - rotation[4] * rotation[6]);
  if (max_error > kRotationOrthogonalityTolerance || !std::isfinite(determinant) ||
      determinant <= 1.0 - kRotationDeterminantTolerance ||
      determinant >= 1.0 + kRotationDeterminantTolerance) {
    throw std::invalid_argument("extrinsics_R is not SO(3): max|R^T R - I|=" + std::to_string(max_error) +
                                ", det(R)=" + std::to_string(determinant));
  }
}

class SemanticLidarFusionNode {
 public:
  SemanticLidarFusionNode() : private_nh_("~") {
    private_nh_.param<std::string>("lidar_topic", lidar_topic_, "/livox/lidar");
    private_nh_.param<std::string>("lidar_frame_id", lidar_frame_id_, "livox_frame");
    private_nh_.param<std::string>("output_frame_id", output_frame_id_, "base_link");
    if (private_nh_.hasParam("output_invert_lidar_yz") || private_nh_.hasParam("output_z_offset_m"))
      throw std::invalid_argument("Legacy flip/offset parameters conflict with the published LiDAR frame");
    private_nh_.param("marker_lifetime_sec", marker_lifetime_sec_, 1.0);
    private_nh_.param("cloud_max_age_ms", cloud_max_age_ms_, 500.0);
    lidar_to_output_ = loadPose("lidar_to_output");
    if (lidar_to_output_.R[0] <= 0 || lidar_to_output_.R[8] <= 0)
      throw std::invalid_argument("Expected MID-360 driver output with forward +X and upright +Z");
    extrinsics_ = loadPose("extrinsics");
    semantic_sub_ = nh_.subscribe("/perception/semantic_2d", 1, &SemanticLidarFusionNode::semanticCallback, this);
    camera_info_sub_ = nh_.subscribe("/camera/color/camera_info", 1, &SemanticLidarFusionNode::cameraInfoCallback, this);
    objects_pub_ = nh_.advertise<g1_perception_msgs::TrackedObject3DArray>("/perception/tracked_objects_3d", 1);
    marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>("/perception/tracked_markers", 1);
#ifdef G1_HAS_LIVOX_MSG
    livox_sub_ = nh_.subscribe(lidar_topic_, 1, &SemanticLidarFusionNode::livoxCallback, this);
#else
    pointcloud_sub_ = nh_.subscribe(lidar_topic_, 1, &SemanticLidarFusionNode::pointCloudCallback, this);
#endif
  }
 private:
  Extrinsics loadPose(const std::string& prefix) const {
    std::vector<double> rotation, translation;
    if (!private_nh_.getParam(prefix + "_R", rotation) ||
        !private_nh_.getParam(prefix + "_t", translation) || translation.size() != 3 ||
        !std::all_of(translation.begin(), translation.end(), [](double v) { return std::isfinite(v); }))
      throw std::invalid_argument("Missing or invalid pose " + prefix);
    ValidateRotation(rotation);
    Extrinsics pose;
    std::copy(rotation.begin(), rotation.end(), pose.R.begin());
    std::copy(translation.begin(), translation.end(), pose.t.begin());
    return pose;
  }
  bool acceptFrame(const std::string& frame) {
    if (!frame.empty() && frame == lidar_frame_id_) return true;
    cloud_.clear();
    ROS_ERROR_STREAM_THROTTLE(2.0, "Expected " << lidar_frame_id_ << ", got " << frame);
    return false;
  }
  void cameraInfoCallback(const sensor_msgs::CameraInfoConstPtr& message) { intrinsics_.fx = message->K[0]; intrinsics_.fy = message->K[4]; intrinsics_.cx = message->K[2]; intrinsics_.cy = message->K[5]; intrinsics_.width = message->width; intrinsics_.height = message->height; have_camera_info_ = true; }
  void pointCloudCallback(const sensor_msgs::PointCloud2ConstPtr& message) {
    if (!acceptFrame(message->header.frame_id)) return;
    cloud_.clear(); cloud_stamp_ = message->header.stamp;
    int x_offset = -1; int y_offset = -1; int z_offset = -1; int reflectivity_offset = -1;
    for (const auto& field : message->fields) { if (field.name == "x") x_offset = static_cast<int>(field.offset); else if (field.name == "y") y_offset = static_cast<int>(field.offset); else if (field.name == "z") z_offset = static_cast<int>(field.offset); else if (field.name == "reflectivity") reflectivity_offset = static_cast<int>(field.offset); }
    if (x_offset < 0 || y_offset < 0 || z_offset < 0 || message->point_step == 0) return;
    const std::size_t count = static_cast<std::size_t>(message->width) * message->height;
    cloud_.reserve(count);
    for (std::size_t index = 0; index < count; ++index) { const std::size_t offset = index * message->point_step; if (offset + static_cast<std::size_t>(std::max({x_offset, y_offset, z_offset})) + sizeof(float) > message->data.size()) break; LidarPoint point; std::memcpy(&point.x, &message->data[offset + x_offset], sizeof(float)); std::memcpy(&point.y, &message->data[offset + y_offset], sizeof(float)); std::memcpy(&point.z, &message->data[offset + z_offset], sizeof(float)); if (reflectivity_offset >= 0 && offset + static_cast<std::size_t>(reflectivity_offset) + sizeof(float) <= message->data.size()) std::memcpy(&point.reflectivity, &message->data[offset + reflectivity_offset], sizeof(float)); cloud_.push_back(point); }
  }
#ifdef G1_HAS_LIVOX_MSG
  void livoxCallback(const livox_ros_driver2::CustomMsgConstPtr& message) {
    if (!acceptFrame(message->header.frame_id)) return;
    cloud_.clear(); cloud_stamp_ = message->header.stamp; cloud_.reserve(message->points.size()); for (const auto& input : message->points) cloud_.push_back({input.x, input.y, input.z, static_cast<float>(input.reflectivity)}); }
#endif
  void semanticCallback(const g1_perception_msgs::SemanticFrame2DConstPtr& message) {
    if (!have_camera_info_) return;
    static const std::vector<LidarPoint> kEmptyCloud;
    const bool cloud_fresh = !cloud_.empty() && !cloud_stamp_.isZero() &&
                             std::abs((message->header.stamp - cloud_stamp_).toSec()) * 1000.0 <= cloud_max_age_ms_;
    const std::vector<LidarPoint>& active_cloud = cloud_fresh ? cloud_ : kEmptyCloud;
    std::vector<Detection2D> detections; detections.reserve(message->objects.size());
    for (const auto& input : message->objects) { Detection2D detection; detection.class_id = input.class_id; detection.label = input.label; detection.score = input.score; detection.x = input.bbox.x_offset; detection.y = input.bbox.y_offset; detection.width = input.bbox.width; detection.height = input.bbox.height; detections.push_back(detection); }
    const std::vector<FusedObject3D> fused = fusion_.fuseAndTrack(message->header.stamp.toSec(), detections, active_cloud, intrinsics_, extrinsics_, lidar_to_output_);
    g1_perception_msgs::TrackedObject3DArray output; output.header = message->header; output.header.frame_id = output_frame_id_;
    for (const FusedObject3D& object : fused) {
      g1_perception_msgs::TrackedObject3D item; item.header = output.header; item.id = object.id; item.class_id = object.class_id; item.label = object.label; item.score = object.score;
      item.pose.position.x = object.x; item.pose.position.y = object.y; item.pose.position.z = object.z;
      item.pose.orientation.w = 1.0;
      item.size.x = object.sx; item.size.y = object.sy; item.size.z = object.sz;
      item.velocity.x = object.vx; item.velocity.y = object.vy; item.velocity.z = object.vz;
      item.distance_3d_m = static_cast<float>(object.distance_3d_m); item.distance_xy_m = static_cast<float>(object.distance_xy_m); item.obs_age_ms = 0.0F; item.source = object.source; item.is_valid = object.is_valid; output.objects.push_back(item);
    }
    objects_pub_.publish(output);
    if (marker_pub_.getNumSubscribers() > 0) publishMarkers(output);
  }
  void publishMarkers(const g1_perception_msgs::TrackedObject3DArray& objects) {
    visualization_msgs::MarkerArray markers; int marker_id = 0;
    for (const auto& object : objects.objects) { visualization_msgs::Marker cube; cube.header = objects.header; cube.ns = "semantic_lidar_fusion"; cube.id = marker_id++; cube.type = visualization_msgs::Marker::CUBE; cube.action = visualization_msgs::Marker::ADD; cube.pose = object.pose; cube.scale = object.size; cube.color.r = 0.1F; cube.color.g = 0.8F; cube.color.b = 0.2F; cube.color.a = 0.55F; cube.lifetime = ros::Duration(marker_lifetime_sec_); markers.markers.push_back(cube); visualization_msgs::Marker text; text.header = objects.header; text.ns = "semantic_lidar_fusion_label"; text.id = marker_id++; text.type = visualization_msgs::Marker::TEXT_VIEW_FACING; text.action = visualization_msgs::Marker::ADD; text.pose = object.pose; text.pose.position.z += object.size.z * 0.5 + 0.15; text.scale.z = 0.25; text.color.r = 1.0F; text.color.g = 1.0F; text.color.b = 1.0F; text.color.a = 1.0F; text.text = object.label + " #" + std::to_string(object.id) + " " + std::to_string(object.distance_3d_m).substr(0, 4) + "m"; text.lifetime = ros::Duration(marker_lifetime_sec_); markers.markers.push_back(text); }
    marker_pub_.publish(markers);
  }
  ros::NodeHandle nh_; ros::NodeHandle private_nh_; ros::Subscriber semantic_sub_; ros::Subscriber camera_info_sub_; ros::Publisher objects_pub_; ros::Publisher marker_pub_; std::string lidar_topic_; std::string lidar_frame_id_; std::string output_frame_id_; Extrinsics lidar_to_output_; double marker_lifetime_sec_ = 1.0; double cloud_max_age_ms_ = 500.0; Intrinsics intrinsics_; Extrinsics extrinsics_; SemanticLidarFusion fusion_; std::vector<LidarPoint> cloud_; ros::Time cloud_stamp_; bool have_camera_info_ = false;
#ifdef G1_HAS_LIVOX_MSG
  ros::Subscriber livox_sub_;
#else
  ros::Subscriber pointcloud_sub_;
#endif
};
}
int main(int argc, char** argv) {
  ros::init(argc, argv, "semantic_lidar_fusion_node");
  try {
    SemanticLidarFusionNode node;
    ros::spin();
    return 0;
  } catch (const std::invalid_argument& error) {
    ROS_FATAL_STREAM(error.what());
    return 1;
  }
}
