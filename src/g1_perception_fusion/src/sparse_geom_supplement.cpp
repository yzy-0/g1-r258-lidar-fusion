#include "g1_perception_fusion/sparse_geom_supplement.hpp"

#include <utility>
#include <random>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace g1_perception_fusion {

namespace {
constexpr double kMaxSlope = 0.2125565616700221;  // tan(12 degrees)
constexpr double kMaxIntercept = 0.08;
constexpr double kBand = 0.035;
constexpr double kHoldSeconds = 0.4;

Point3D toBase(const SparseGeomConfig& cfg, Point3D p) {
  const auto& r = cfg.optical_to_output_R;
  const auto& t = cfg.optical_to_output_t;
  return {r[0]*p.x + r[1]*p.y + r[2]*p.z + t[0],
          r[3]*p.x + r[4]*p.y + r[5]*p.z + t[1],
          r[6]*p.x + r[7]*p.y + r[8]*p.z + t[2]};
}

bool physical(const GroundEstimate& g) {
  return std::hypot(g.a, g.b) <= kMaxSlope && std::abs(g.c) <= kMaxIntercept;
}

double residual(const GroundEstimate& g, Point3D p) {
  return p.z - g.a*p.x - g.b*p.y - g.c;
}

// A well-supported plane must span both sides and a range of distances.
// Fit z(x,y) so that a vertical wall cannot supply a valid model.
GroundEstimate fitGround(const std::vector<Point3D>& points) {
  GroundEstimate best;
  best.samples = points.size();
  if (points.size() < 80) return best;
  std::minstd_rand rng(258);
  const auto pick = [&]() { return points[rng() % points.size()]; };
  for (int trial = 0; trial < 64; ++trial) {
    const auto p = pick(), q = pick(), r = pick();
    const double u = q.x-p.x, v = q.y-p.y, w = q.z-p.z;
    const double x = r.x-p.x, y = r.y-p.y, z = r.z-p.z;
    const double det = u*y-v*x;
    if (std::abs(det) < .08) continue;
    GroundEstimate g;
    g.a = (w*y-v*z)/det;
    g.b = (u*z-w*x)/det;
    g.c = p.z-g.a*p.x-g.b*p.y;
    if (!physical(g)) continue;
    g.samples = points.size();
    for (const auto pt : points) g.inliers += std::abs(residual(g, pt)) <= kBand;
    if (g.inliers > best.inliers) best = g;
  }
  if (best.inliers < 80 || best.inliers < .55*points.size()) return best;
  // Two centered least-squares refinements, then recheck the final consensus.
  for (int pass = 0; pass <= 2; ++pass) {
    double x=0, y=0, z=0, xx=0, xy=0, yy=0, xz=0, yz=0;
    std::size_t left=0, right=0;
    best.inliers = 0;
    for (const auto p : points) {
      if (std::abs(residual(best,p)) > kBand) continue;
      ++best.inliers;
      left += p.y > .20;
      right += p.y < -.20;
      x+=p.x; y+=p.y; z+=p.z;
      xx+=p.x*p.x; xy+=p.x*p.y; yy+=p.y*p.y; xz+=p.x*p.z; yz+=p.y*p.z;
    }
    const double n = best.inliers;
    if (n < 80 || n < .55*points.size() || left < .1*n || right < .1*n) return best;
    xx-=x*x/n; xy-=x*y/n; yy-=y*y/n; xz-=x*z/n; yz-=y*z/n;
    const double det=xx*yy-xy*xy;
    if (yy < .09*n || det < .04*n*yy) return best;
    if (pass == 2) break;
    best.a = (xz*yy-yz*xy)/det;
    best.b = (yz*xx-xz*xy)/det;
    best.c = (z-best.a*x-best.b*y)/n;
    if (!physical(best)) return best;
  }
  best.mode = GroundMode::FIT;
  return best;
}

// PRIOR stays static. Reject a continuous floor return only along its own
// image column, without extrapolating across holes, steps or other columns.
// The intercept bound applies at base_link x=0, not at the nearest pixel.
bool onFloorRun(const std::vector<std::uint16_t>& depth, std::size_t width,
                std::size_t height, std::size_t u, std::size_t v,
                const CameraIntrinsics& k, const SparseGeomConfig& cfg, Point3D point) {
  if (v < height/2 || height-v < 80 || std::abs(point.z) > .40) return false;
  const auto sample = [&](std::size_t row) {
    const double z = depth[row*width+u]*.001;
    return toBase(cfg, {(u-k.cx)*z/k.fx, (row-k.cy)*z/k.fy, z});
  };
  const auto near = sample(height-1);
  const double span = point.x-near.x;
  if (!(near.x > .3 && span >= .65)) return false;
  const double slope = (point.z-near.z)/span;
  if (!(std::abs(slope) <= kMaxSlope &&
        std::abs(near.z-slope*near.x) <= kMaxIntercept)) return false;
  for (std::size_t row=v; row<height; ++row) {
    const double z = depth[row*width+u]*.001;
    if (z < cfg.min_depth_m || z > cfg.max_depth_m) return false;
    const auto q = sample(row);
    if (std::abs(q.z-near.z-slope*(q.x-near.x)) > kBand) return false;
  }
  return true;
}
}  // namespace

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
  if (config.adaptive_ground && (!config.apply_output_transform ||
      !std::isfinite(config.min_output_height_m) || config.min_output_height_m < 0))
    throw std::invalid_argument("Adaptive ground requires output transform and height threshold");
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
  ground_ = {};
  last_fit_s_ = -std::numeric_limits<double>::infinity();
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
  if (config_.adaptive_ground) {
    std::vector<Point3D> candidates;
    // Uniform subsampling, independent of obstacle masks or evaluation regions.
    for (std::size_t v = height/2; v < height; v += 12) {
      for (std::size_t u = 0; u < width; u += 12) {
        const double z = depth_mm[v*width+u]*.001;
        if (z < config_.min_depth_m || z > config_.max_depth_m) continue;
        const auto p = toBase(config_, {(u-k.cx)*z/k.fx, (v-k.cy)*z/k.fy, z});
        if (p.x > .3 && p.x < 3.5 && std::abs(p.y) < 2.0 && std::abs(p.z) < .40)
          candidates.push_back(p);
      }
    }
    auto next = fitGround(candidates);
    const bool recent = frame_time_s > last_frame_time_s_ &&
                        frame_time_s - last_fit_s_ <= kHoldSeconds;
    if (next.mode == GroundMode::FIT) {
      if (recent) {
        next.a = .75*ground_.a + .25*next.a;
        next.b = .75*ground_.b + .25*next.b;
        next.c = .75*ground_.c + .25*next.c;
      }
      last_fit_s_ = frame_time_s;
    } else {
      next.mode = recent ? GroundMode::HELD : GroundMode::PRIOR;
      next.a = recent ? ground_.a : 0;
      next.b = recent ? ground_.b : 0;
      next.c = recent ? ground_.c : 0;
      if (!recent) last_fit_s_ = -std::numeric_limits<double>::infinity();
    }
    ground_ = next;
  }
  // Only the filter uses distance to the plane. Published coordinates use static TF.
  const double inv_norm = 1.0 / std::sqrt(1 + ground_.a*ground_.a + ground_.b*ground_.b);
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
        const auto base = toBase(config_, p);
        const double height_m = residual(ground_, base) * inv_norm;
        if (p.y <= config_.ground_y_max_m &&
            (!config_.apply_output_transform || height_m >= config_.min_output_height_m) &&
            !(ground_.mode == GroundMode::PRIOR &&
              onFloorRun(depth_mm, width, height, u, v, k, config_, base))) {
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
  result.ground = ground_;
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
    for (auto& point : result.points) {
      point = toBase(config_, point);
    }
  }
  return result;
}

}  // namespace g1_perception_fusion
