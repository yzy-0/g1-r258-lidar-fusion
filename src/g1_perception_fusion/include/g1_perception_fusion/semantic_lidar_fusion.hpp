#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
namespace g1_perception_fusion {
struct LidarPoint { float x = 0.0F; float y = 0.0F; float z = 0.0F; float reflectivity = 0.0F; };
struct Intrinsics { double fx = 0.0; double fy = 0.0; double cx = 0.0; double cy = 0.0; std::uint32_t width = 0; std::uint32_t height = 0; };
struct Extrinsics { std::array<double, 9> R{}; std::array<double, 3> t{}; };
// Map the published cloud into the tracking frame before computing box extents.
inline constexpr Extrinsics kIdentityPose{{1,0,0, 0,1,0, 0,0,1}, {0,0,0}};
struct Detection2D { std::uint32_t class_id = 0; std::string label; float score = 0.0F; double x = 0.0; double y = 0.0; double width = 0.0; double height = 0.0; double vision_depth_m = 0.0; bool has_vision_depth = false; };
struct FusedObject3D { std::uint32_t id = 0; std::uint32_t class_id = 0; std::string label; float score = 0.0F; double x = 0.0; double y = 0.0; double z = 0.0; double sx = 0.0; double sy = 0.0; double sz = 0.0; double vx = 0.0; double vy = 0.0; double vz = 0.0; double distance_3d_m = 0.0; double distance_xy_m = 0.0; std::uint8_t source = 0; bool is_valid = false; };
struct FusionConfig { double min_z_cam_m = 0.15; double max_range_m = 15.0; double bbox_margin_ratio = 0.15; double depth_cluster_band_m = 0.35; double track_match_dist_m = 0.65; double ema_alpha = 0.5; std::size_t min_lidar_points = 3; std::uint32_t track_max_missed = 3; };
class SemanticLidarFusion {
 public:
  explicit SemanticLidarFusion(const FusionConfig& config = FusionConfig());
  std::vector<FusedObject3D> fuseAndTrack(double timestamp_sec, const std::vector<Detection2D>& detections, const std::vector<LidarPoint>& cloud, const Intrinsics& intrinsics, const Extrinsics& extrinsics,
                                          const Extrinsics& lidar_to_output = kIdentityPose);
  void reset();
 private:
  struct Track { FusedObject3D object; double timestamp_sec = 0.0; std::uint32_t missed = 0; };
  FusionConfig config_;
  std::vector<Track> tracks_;
  std::uint32_t next_id_ = 1;
};
}  // namespace g1_perception_fusion
