#include "g1_perception_fusion/semantic_lidar_fusion.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using namespace g1_perception_fusion;
namespace {
void require(bool condition, const std::string& message) { if (!condition) throw std::runtime_error(message); }
void near(double actual, double expected, double tolerance = 1e-6) { require(std::abs(actual - expected) <= tolerance, "unexpected numeric value"); }
Intrinsics intrinsics() { return {100.0, 100.0, 50.0, 50.0, 100, 100}; }
Extrinsics identity() { Extrinsics ext; ext.R = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}; ext.t = {0.0, 0.0, 0.0}; return ext; }
Detection2D box(bool depth = false) { return {7, "person", 0.9F, 35.0, 35.0, 30.0, 30.0, 3.0, depth}; }
void projection_and_foreground_cluster() { SemanticLidarFusion fusion; std::vector<LidarPoint> cloud{{0.0F, 0.0F, 3.0F}, {0.1F, 0.0F, 3.1F}, {-0.1F, 0.0F, 2.9F}, {0.0F, 0.0F, 5.0F}, {0.1F, 0.0F, 5.1F}, {-0.1F, 0.0F, 4.9F}}; const auto output = fusion.fuseAndTrack(1.0, {box()}, cloud, intrinsics(), identity()); require(output.size() == 1, "one fused object expected"); require(output[0].source == 1U, "lidar source expected"); near(output[0].z, 3.0, 0.11); require(output[0].z < 4.0, "background wall must be rejected"); }
void vision_fallback_and_fused_source() { SemanticLidarFusion fusion; const auto fallback = fusion.fuseAndTrack(1.0, {box(true)}, {}, intrinsics(), identity()); require(fallback.size() == 1 && fallback[0].source == 2U, "vision depth fallback expected"); near(fallback[0].z, 3.0); const std::vector<LidarPoint> cloud{{0.0F, 0.0F, 3.0F}, {0.1F, 0.0F, 3.0F}, {-0.1F, 0.0F, 3.0F}}; const auto fused = fusion.fuseAndTrack(2.0, {box(true)}, cloud, intrinsics(), identity()); require(fused.size() == 1 && fused[0].source == 3U, "fused source expected"); }
void tracking_velocity_and_timeout() { FusionConfig config; config.track_max_missed = 1; config.ema_alpha = 1.0; SemanticLidarFusion fusion(config); const auto make_cloud = [](float x) { return std::vector<LidarPoint>{{x, 0.0F, 3.0F}, {x + 0.05F, 0.0F, 3.0F}, {x - 0.05F, 0.0F, 3.0F}}; }; const auto first = fusion.fuseAndTrack(1.0, {box()}, make_cloud(0.0F), intrinsics(), identity()); const auto second = fusion.fuseAndTrack(2.0, {box()}, make_cloud(0.2F), intrinsics(), identity()); require(first.size() == 1 && second.size() == 1, "tracking observations expected"); require(first[0].id == second[0].id, "track id must persist"); require(second[0].vx > 0.1, "velocity must point in positive x"); fusion.fuseAndTrack(3.0, {}, {}, intrinsics(), identity()); fusion.fuseAndTrack(4.0, {}, {}, intrinsics(), identity()); const auto recreated = fusion.fuseAndTrack(5.0, {box()}, make_cloud(0.2F), intrinsics(), identity()); require(recreated.size() == 1 && recreated[0].id != first[0].id, "expired track must be removed"); }
void published_frame_to_tracking() {
  // Optical +Z sees published +X. A 3-4-5 pitch makes sign and offset errors visible.
  const Extrinsics optical{{0,-1,0, 0,0,-1, 1,0,0}, {0,0,0}};
  const Extrinsics base{{.8,0,-.6, 0,1,0, .6,0,.8}, {0,0,1.2}};
  FusionConfig config; config.ema_alpha = 1;
  SemanticLidarFusion fusion(config);
  std::vector<LidarPoint> cloud{{3,.1F,0}, {3,.15F,0}, {3,.2F,0}};
  const auto a = fusion.fuseAndTrack(1, {box()}, cloud, intrinsics(), optical, base);
  require(a.size() == 1, "expected front target");
  near(a[0].x, 2.4); near(a[0].y, .15); near(a[0].z, 3.);
  near(a[0].distance_xy_m, std::hypot(2.4, .15));
  for (auto& p : cloud) p.x += .25F;
  const auto b = fusion.fuseAndTrack(2, {box()}, cloud, intrinsics(), optical, base);
  require(b.size() == 1, "second target");
  near(b[0].vx, .2); near(b[0].vy, 0); near(b[0].vz, .15);
  fusion.reset();
  const auto v = fusion.fuseAndTrack(3, {box(true)}, {}, intrinsics(), optical, base);
  require(v.size() == 1, "vision fallback");
  near(v[0].x, 2.4); near(v[0].z, 3.);
}
void invalid_inputs_are_safe() { SemanticLidarFusion fusion; Intrinsics invalid = intrinsics(); invalid.fx = 0.0; require(fusion.fuseAndTrack(1.0, {box()}, {}, invalid, identity()).empty(), "invalid intrinsics must return empty"); const std::vector<LidarPoint> behind{{0.0F, 0.0F, -1.0F}, {0.0F, 0.0F, 0.0F}}; require(fusion.fuseAndTrack(1.0, {}, behind, intrinsics(), identity()).empty(), "behind-camera points must be ignored"); require(fusion.fuseAndTrack(std::numeric_limits<double>::quiet_NaN(), {}, {}, intrinsics(), identity()).empty(), "invalid time must return empty"); }
std::string xmlEscape(const std::string& text) { std::string escaped; for (const char ch : text) { if (ch == '&') escaped += "&amp;"; else if (ch == '<') escaped += "&lt;"; else if (ch == '>') escaped += "&gt;"; else if (ch == '"') escaped += "&quot;"; else if (ch == '\'') escaped += "&apos;"; else escaped += ch; } return escaped; }
}

int main(int argc, char* argv[]) { if (argc != 1 && (argc != 3 || std::string(argv[1]) != "--junit")) { std::cerr << "Usage: test_semantic_lidar_fusion [--junit <path>]\n"; return 1; } const struct TestCase { const char* name; void (*run)(); } tests[] = {{"published_frame_to_tracking", published_frame_to_tracking}, {"projection_and_foreground_cluster", projection_and_foreground_cluster}, {"vision_fallback_and_fused_source", vision_fallback_and_fused_source}, {"tracking_velocity_and_timeout", tracking_velocity_and_timeout}, {"invalid_inputs_are_safe", invalid_inputs_are_safe}}; int failures = 0; std::string cases; for (const auto& test : tests) { cases += std::string("  <testcase classname=\"semantic_lidar_fusion\" name=\"") + test.name + "\">"; try { test.run(); std::cout << "PASS " << test.name << '\n'; } catch (const std::exception& error) { ++failures; std::cerr << "FAIL " << test.name << ": " << error.what() << '\n'; cases += "<failure message=\"" + xmlEscape(error.what()) + "\"/>"; } cases += "</testcase>\n"; } if (argc == 3) { std::ofstream report(argv[2]); report << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n" << "<testsuite name=\"semantic_lidar_fusion\" tests=\"5\" failures=\"" << failures << "\" errors=\"0\" skipped=\"0\">\n" << cases << "</testsuite>\n"; if (!report) return 1; } if (failures == 0) std::cout << "All 5 test groups passed.\n"; return failures == 0 ? 0 : 1; }