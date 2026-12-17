#include "g1_perception_fusion/semantic_lidar_fusion.hpp"
#include <algorithm>
#include <cmath>
#include <utility>
namespace g1_perception_fusion {
namespace {
std::array<double, 3> outputPoint(const Extrinsics& pose, double x, double y, double z) {
  auto p = pose.t;
  for (std::size_t i = 0; i < 3; ++i)
    p[i] += pose.R[3*i] * x + pose.R[3*i+1] * y + pose.R[3*i+2] * z;
  return p;
}
struct PointCam { double x = 0.0; double y = 0.0; double z = 0.0; LidarPoint lidar; };
bool finite(double value) { return std::isfinite(value); }
bool validIntrinsics(const Intrinsics& k) { return k.width > 0 && k.height > 0 && finite(k.fx) && finite(k.fy) && finite(k.cx) && finite(k.cy) && k.fx > 0.0 && k.fy > 0.0; }
double distance3d(double x, double y, double z) { return std::sqrt(x * x + y * y + z * z); }
double distance2d(double x, double y) { return std::sqrt(x * x + y * y); }
double clampSize(double value) { return std::clamp(value, 0.1, 4.0); }
double percentile(std::vector<double> values, double fraction) { if (values.empty()) return 0.0; std::sort(values.begin(), values.end()); const double position = fraction * static_cast<double>(values.size() - 1); const std::size_t lower = static_cast<std::size_t>(position); const std::size_t upper = std::min(lower + 1, values.size() - 1); const double weight = position - static_cast<double>(lower); return values[lower] * (1.0 - weight) + values[upper] * weight; }
double median(std::vector<double> values) { return percentile(std::move(values), 0.5); }
bool sameSemantic(const FusedObject3D& a, const FusedObject3D& b) { return a.class_id == b.class_id && a.label == b.label; }
}
SemanticLidarFusion::SemanticLidarFusion(const FusionConfig& config) : config_(config) {
  if (!finite(config_.min_z_cam_m) || config_.min_z_cam_m <= 0.0) config_.min_z_cam_m = 0.15;
  if (!finite(config_.max_range_m) || config_.max_range_m <= 0.0) config_.max_range_m = 15.0;
  if (!finite(config_.bbox_margin_ratio) || config_.bbox_margin_ratio < 0.0 || config_.bbox_margin_ratio >= 0.5) config_.bbox_margin_ratio = 0.15;
  if (!finite(config_.depth_cluster_band_m) || config_.depth_cluster_band_m <= 0.0) config_.depth_cluster_band_m = 0.35;
  if (!finite(config_.track_match_dist_m) || config_.track_match_dist_m <= 0.0) config_.track_match_dist_m = 0.65;
  if (!finite(config_.ema_alpha) || config_.ema_alpha <= 0.0 || config_.ema_alpha > 1.0) config_.ema_alpha = 0.5;
  if (config_.min_lidar_points == 0) config_.min_lidar_points = 3;
}
void SemanticLidarFusion::reset() { tracks_.clear(); next_id_ = 1; }
std::vector<FusedObject3D> SemanticLidarFusion::fuseAndTrack(double timestamp_sec, const std::vector<Detection2D>& detections, const std::vector<LidarPoint>& cloud, const Intrinsics& intrinsics, const Extrinsics& extrinsics, const Extrinsics& lidar_to_output) {
  if (!finite(timestamp_sec) || !validIntrinsics(intrinsics)) return {};
  std::vector<PointCam> projected; projected.reserve(cloud.size());
  for (const LidarPoint& point : cloud) {
    if (!finite(point.x) || !finite(point.y) || !finite(point.z)) continue;
    PointCam transformed;
    transformed.x = extrinsics.R[0] * point.x + extrinsics.R[1] * point.y + extrinsics.R[2] * point.z + extrinsics.t[0];
    transformed.y = extrinsics.R[3] * point.x + extrinsics.R[4] * point.y + extrinsics.R[5] * point.z + extrinsics.t[1];
    transformed.z = extrinsics.R[6] * point.x + extrinsics.R[7] * point.y + extrinsics.R[8] * point.z + extrinsics.t[2];
    if (!finite(transformed.x) || !finite(transformed.y) || !finite(transformed.z) || transformed.z < config_.min_z_cam_m || distance3d(transformed.x, transformed.y, transformed.z) > config_.max_range_m) continue;
    const double u = intrinsics.fx * transformed.x / transformed.z + intrinsics.cx;
    const double v = intrinsics.fy * transformed.y / transformed.z + intrinsics.cy;
    if (u < 0.0 || v < 0.0 || u >= static_cast<double>(intrinsics.width) || v >= static_cast<double>(intrinsics.height)) continue;
    transformed.lidar = point; projected.push_back(transformed);
  }
  std::vector<FusedObject3D> observations; observations.reserve(detections.size());
  for (const Detection2D& detection : detections) {
    if (!finite(detection.x) || !finite(detection.y) || !finite(detection.width) || !finite(detection.height) || detection.width <= 0.0 || detection.height <= 0.0) continue;
    const double margin_x = detection.width * config_.bbox_margin_ratio; const double margin_y = detection.height * config_.bbox_margin_ratio;
    const double left = detection.x + margin_x; const double right = detection.x + detection.width - margin_x; const double top = detection.y + margin_y; const double bottom = detection.y + detection.height - margin_y;
    std::vector<PointCam> candidates;
    for (const PointCam& point : projected) { const double u = intrinsics.fx * point.x / point.z + intrinsics.cx; const double v = intrinsics.fy * point.y / point.z + intrinsics.cy; if (u >= left && u <= right && v >= top && v <= bottom) candidates.push_back(point); }
    FusedObject3D object; object.class_id = detection.class_id; object.label = detection.label; object.score = detection.score;
    if (candidates.size() >= config_.min_lidar_points) {
      std::vector<double> depths; depths.reserve(candidates.size()); for (const PointCam& point : candidates) depths.push_back(point.z);
      const double seed = percentile(std::move(depths), 0.25); std::vector<LidarPoint> foreground;
      for (const PointCam& point : candidates) if (std::abs(point.z - seed) <= config_.depth_cluster_band_m) foreground.push_back(point.lidar);
      if (foreground.size() >= config_.min_lidar_points) {
        std::vector<double> xs, ys, zs; xs.reserve(foreground.size()); ys.reserve(foreground.size()); zs.reserve(foreground.size());
        for (const LidarPoint& point : foreground) {
          const auto p = outputPoint(lidar_to_output, point.x, point.y, point.z);
          xs.push_back(p[0]); ys.push_back(p[1]); zs.push_back(p[2]);
        }
        object.x = median(xs); object.y = median(ys); object.z = median(zs); object.sx = clampSize(percentile(xs, 0.9) - percentile(xs, 0.1)); object.sy = clampSize(percentile(ys, 0.9) - percentile(ys, 0.1)); object.sz = clampSize(percentile(zs, 0.9) - percentile(zs, 0.1)); object.source = detection.has_vision_depth ? 3U : 1U; object.is_valid = true;
      }
    }
    if (!object.is_valid && detection.has_vision_depth && finite(detection.vision_depth_m) && detection.vision_depth_m >= config_.min_z_cam_m && detection.vision_depth_m <= config_.max_range_m) {
      const double u = detection.x + detection.width * 0.5; const double v = detection.y + detection.height * 0.5; const double pc_x = (u - intrinsics.cx) * detection.vision_depth_m / intrinsics.fx; const double pc_y = (v - intrinsics.cy) * detection.vision_depth_m / intrinsics.fy; const double pc_z = detection.vision_depth_m;
      object.x = extrinsics.R[0] * (pc_x - extrinsics.t[0]) + extrinsics.R[3] * (pc_y - extrinsics.t[1]) + extrinsics.R[6] * (pc_z - extrinsics.t[2]); object.y = extrinsics.R[1] * (pc_x - extrinsics.t[0]) + extrinsics.R[4] * (pc_y - extrinsics.t[1]) + extrinsics.R[7] * (pc_z - extrinsics.t[2]); object.z = extrinsics.R[2] * (pc_x - extrinsics.t[0]) + extrinsics.R[5] * (pc_y - extrinsics.t[1]) + extrinsics.R[8] * (pc_z - extrinsics.t[2]);
      const auto p = outputPoint(lidar_to_output, object.x, object.y, object.z);
      object.x = p[0]; object.y = p[1]; object.z = p[2];
      object.sx = 0.5; object.sy = 0.5; object.sz = 1.2; object.source = 2U; object.is_valid = finite(object.x) && finite(object.y) && finite(object.z);
    }
    if (object.is_valid) { object.distance_3d_m = distance3d(object.x, object.y, object.z); object.distance_xy_m = distance2d(object.x, object.y); observations.push_back(std::move(object)); }
  }
  std::vector<bool> matched(tracks_.size(), false);
  for (FusedObject3D& observation : observations) {
    std::size_t best_index = tracks_.size(); double best_distance = config_.track_match_dist_m;
    for (std::size_t index = 0; index < tracks_.size(); ++index) { if (matched[index] || !sameSemantic(observation, tracks_[index].object)) continue; const double distance = distance3d(observation.x - tracks_[index].object.x, observation.y - tracks_[index].object.y, observation.z - tracks_[index].object.z); if (distance <= best_distance) { best_distance = distance; best_index = index; } }
    if (best_index == tracks_.size()) { observation.id = next_id_++; tracks_.push_back({observation, timestamp_sec, 0}); matched.push_back(true); continue; }
    Track& track = tracks_[best_index]; const double dt = timestamp_sec - track.timestamp_sec; const double alpha = config_.ema_alpha; const double measured_vx = dt > 1e-9 ? (observation.x - track.object.x) / dt : 0.0; const double measured_vy = dt > 1e-9 ? (observation.y - track.object.y) / dt : 0.0; const double measured_vz = dt > 1e-9 ? (observation.z - track.object.z) / dt : 0.0;
    observation.id = track.object.id; observation.x = alpha * observation.x + (1.0 - alpha) * track.object.x; observation.y = alpha * observation.y + (1.0 - alpha) * track.object.y; observation.z = alpha * observation.z + (1.0 - alpha) * track.object.z; observation.vx = alpha * measured_vx + (1.0 - alpha) * track.object.vx; observation.vy = alpha * measured_vy + (1.0 - alpha) * track.object.vy; observation.vz = alpha * measured_vz + (1.0 - alpha) * track.object.vz; observation.distance_3d_m = distance3d(observation.x, observation.y, observation.z); observation.distance_xy_m = distance2d(observation.x, observation.y); track.object = observation; track.timestamp_sec = timestamp_sec; track.missed = 0; matched[best_index] = true;
  }
  for (std::size_t index = tracks_.size(); index-- > 0;) { if (index >= matched.size() || !matched[index]) { ++tracks_[index].missed; if (tracks_[index].missed > config_.track_max_missed) tracks_.erase(tracks_.begin() + static_cast<std::ptrdiff_t>(index)); } }
  return observations;
}
}  // namespace g1_perception_fusion
