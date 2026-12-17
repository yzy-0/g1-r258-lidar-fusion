#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

namespace g1_perception_fusion {

struct SparseGeomConfig {
  double min_depth_m = 0.2;
  double max_depth_m = 3.0;
  double voxel_size_m = 0.05;
  std::size_t stride_px = 4;
  std::size_t min_points_per_voxel = 2;
  // Optical +Y points downward. Infinity disables this uncalibrated filter.
  double ground_y_max_m = std::numeric_limits<double>::infinity();
  std::size_t max_output_points = 2000;
  double depth_max_age_ms = 420.0;
  std::size_t confirm_frames = 2;
  bool adaptive_ground = false;
  bool apply_output_transform = false;
  // Disabled for optical-only users. Applied to each sample before voxelization.
  double min_output_height_m = -std::numeric_limits<double>::infinity();
  std::array<double, 9> optical_to_output_R = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  std::array<double, 3> optical_to_output_t = {0.0, 0.0, 0.0};
};

struct CameraIntrinsics { double fx, fy, cx, cy; };
struct Point3D { double x, y, z; };
enum class SparseGeomStatus { OK, STALE, INVALID_INPUT };
enum class GroundMode { DISABLED, FIT, HELD, PRIOR };
struct GroundEstimate {
  GroundMode mode = GroundMode::DISABLED;
  // In the prior output frame, ground is z = a*x + b*y + c.
  double a = 0, b = 0, c = 0;
  std::size_t samples = 0, inliers = 0;
};
struct SparseGeomResult {
  SparseGeomStatus status = SparseGeomStatus::OK;
  std::vector<Point3D> points;
  GroundEstimate ground;
};

class SparseGeomSupplement {
 public:
  explicit SparseGeomSupplement(SparseGeomConfig config = {});
  // Packed row-major depth, optical-axis Z in millimetres. Times are seconds
  // in the same clock domain. No queue, TF, pose assumption or ROS dependency.
  SparseGeomResult process(const std::vector<std::uint16_t>& depth_mm,
                           std::size_t width, std::size_t height,
                           CameraIntrinsics intrinsics,
                           double frame_time_s, double now_s);
  void reset();

 private:
  using VoxelKey = std::tuple<std::int64_t, std::int64_t, std::int64_t>;
  SparseGeomConfig config_;
  GroundEstimate ground_;
  double last_fit_s_ = -std::numeric_limits<double>::infinity();
  // Consecutive optical-frame voxel hits only, without motion compensation.
  std::map<VoxelKey, std::size_t> confirmations_;
  double last_frame_time_s_ = -std::numeric_limits<double>::infinity();
};

}  // namespace g1_perception_fusion
