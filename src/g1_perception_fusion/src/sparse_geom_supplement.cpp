#include "g1_perception_fusion/sparse_geom_supplement.hpp"

#include <utility>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace g1_perception_fusion {

SparseGeomSupplement::SparseGeomSupplement(SparseGeomConfig config) : config_(config) {
  if (!std::isfinite(config.min_depth_m) || config.min_depth_m <= 0 ||
      !std::isfinite(config.max_depth_m) || config.max_depth_m < config.min_depth_m ||
      !std::isfinite(config.voxel_size_m) || config.voxel_size_m <= 0 ||
      config.stride_px == 0 || config.min_points_per_voxel == 0 ||
      std::isnan(config.ground_y_max_m) ||
      config.ground_y_max_m == -std::numeric_limits<double>::infinity() ||
      config.max_output_points == 0 || !std::isfinite(config.depth_max_age_ms) ||
      config.depth_max_age_ms < 0 || config.confirm_frames == 0) {
    throw std::invalid_argument("Invalid sparse geometry configuration");
  }
  if (config.min_output_height_m != -std::numeric_limits<double>::infinity() &&
      (!config.apply_output_transform || !std::isfinite(config.min_output_height_m)))
    throw std::invalid_argument("Height filtering requires a finite threshold and output transform");
  if (config.apply_output_transform) {
    for (double value : config.optical_to_output_R) {
      if (!std::isfinite(value)) throw std::invalid_argument("Non-finite output rotation");
    }
    for (double value : config.optical_to_output_t) {
      if (!std::isfinite(value)) throw std::invalid_argument("Non-finite output translation");
    }
    double max_orthogonality_error = 0.0;
    for (std::size_t row = 0; row < 3; ++row) {
      for (std::size_t col = 0; col < 3; ++col) {
        double value = 0.0;
        for (std::size_t k = 0; k < 3; ++k)
          value += config.optical_to_output_R[k * 3 + row] * config.optical_to_output_R[k * 3 + col];
        max_orthogonality_error = std::max(max_orthogonality_error, std::abs(value - (row == col ? 1.0 : 0.0)));
      }
    }
    const auto& r = config.optical_to_output_R;
    const double determinant = r[0] * (r[4] * r[8] - r[5] * r[7]) -
        r[1] * (r[3] * r[8] - r[5] * r[6]) + r[2] * (r[3] * r[7] - r[4] * r[6]);
    if (max_orthogonality_error > 1e-2 || determinant <= 0.99)
      throw std::invalid_argument("Invalid optical-to-output rotation");
  }
}

void SparseGeomSupplement::reset() {
  confirmations_.clear();
  last_frame_time_s_ = -std::numeric_limits<double>::infinity();
}

SparseGeomResult SparseGeomSupplement::process(
    const std::vector<std::uint16_t>& depth_mm, std::size_t width,
    std::size_t height, CameraIntrinsics k, double frame_time_s, double now_s) {
  const auto reject = [this](SparseGeomStatus status) {
    reset();
    return SparseGeomResult{status, {}};
  };
  if (!std::isfinite(frame_time_s) || !std::isfinite(now_s) || now_s < frame_time_s) {
    return reject(SparseGeomStatus::INVALID_INPUT);
  }
  if ((now_s - frame_time_s) * 1000.0 > config_.depth_max_age_ms) {
    return reject(SparseGeomStatus::STALE);
  }
  if (width == 0 || height == 0 || width > depth_mm.size() / height ||
      width * height != depth_mm.size() || !std::isfinite(k.fx) || k.fx <= 0 ||
      !std::isfinite(k.fy) || k.fy <= 0 || !std::isfinite(k.cx) || !std::isfinite(k.cy)) {
    return reject(SparseGeomStatus::INVALID_INPUT);
  }
  if (frame_time_s <= last_frame_time_s_ ||
      (frame_time_s - last_frame_time_s_) * 1000.0 > config_.depth_max_age_ms) {
    confirmations_.clear();
  }
  struct Accumulator { double x = 0, y = 0, z = 0; std::size_t count = 0; };
  std::map<VoxelKey, Accumulator> voxels;
  for (std::size_t v = 0; v < height; ) {
    for (std::size_t u = 0; u < width; ) {
      const double z = depth_mm[v * width + u] * 0.001;
      if (z >= config_.min_depth_m && z <= config_.max_depth_m) {
        const Point3D p{(static_cast<double>(u) - k.cx) * z / k.fx,
                        (static_cast<double>(v) - k.cy) * z / k.fy, z};
        const double ix = std::floor(p.x / config_.voxel_size_m);
        const double iy = std::floor(p.y / config_.voxel_size_m);
        const double iz = std::floor(p.z / config_.voxel_size_m);
        // Reject unrepresentable voxel indices before float-to-integer conversion.
        const auto index_ok = [](double i) {
          return std::isfinite(i) && i >= -9223372036854775808.0 &&
                 i < 9223372036854775808.0;
        };
        if (!index_ok(ix) || !index_ok(iy) || !index_ok(iz)) {
          return reject(SparseGeomStatus::INVALID_INPUT);
        }
        const auto& r = config_.optical_to_output_R;
        const double height_m = r[6]*p.x + r[7]*p.y + r[8]*p.z + config_.optical_to_output_t[2];
        if (p.y <= config_.ground_y_max_m &&
            (!config_.apply_output_transform || height_m >= config_.min_output_height_m)) {
          auto& a = voxels[{static_cast<std::int64_t>(ix),
                            static_cast<std::int64_t>(iy), static_cast<std::int64_t>(iz)}];
          a.x += p.x; a.y += p.y; a.z += p.z; ++a.count;
        }
      }
      if (width - u <= config_.stride_px) break;
      u += config_.stride_px;
    }
    if (height - v <= config_.stride_px) break;
    v += config_.stride_px;
  }
  SparseGeomResult result;
  std::map<VoxelKey, std::size_t> next_confirmations;
  for (const auto& entry : voxels) {
    const auto& a = entry.second;
    if (a.count < config_.min_points_per_voxel) continue;
    const auto previous = confirmations_.find(entry.first);
    const std::size_t hits = previous == confirmations_.end() ? 1 :
        (previous->second < config_.confirm_frames ? previous->second + 1 : config_.confirm_frames);
    next_confirmations.emplace(entry.first, hits);
    if (hits >= config_.confirm_frames && result.points.size() < config_.max_output_points) {
      const double n = static_cast<double>(a.count);
      result.points.push_back({a.x / n, a.y / n, a.z / n});
    }
  }
  confirmations_ = std::move(next_confirmations);
  last_frame_time_s_ = frame_time_s;
  if (config_.apply_output_transform) {
    const auto& r = config_.optical_to_output_R;
    const auto& t = config_.optical_to_output_t;
    for (auto& point : result.points) {
      const double x = point.x, y = point.y, z = point.z;
      point = {r[0] * x + r[1] * y + r[2] * z + t[0],
               r[3] * x + r[4] * y + r[5] * z + t[1],
               r[6] * x + r[7] * y + r[8] * z + t[2]};
    }
  }
  return result;
}

}  // namespace g1_perception_fusion
