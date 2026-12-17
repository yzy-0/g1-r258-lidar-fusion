#include "g1_perception_fusion/sparse_geom_supplement.hpp"

#include <cmath>
#include <array>
#include <iostream>
#include <fstream>
#include <string>
#include <limits>
#include <stdexcept>

using namespace g1_perception_fusion;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected) {
  require(std::abs(actual - expected) < 1e-9, "backprojection/centroid mismatch");
}
SparseGeomConfig config() {
  SparseGeomConfig c;
  c.stride_px = 1;
  c.confirm_frames = 1;
  c.min_points_per_voxel = 1;
  c.voxel_size_m = 0.01;
  return c;
}
void projection_and_noise() {
  auto c = config();
  c.voxel_size_m = 0.1;
  c.min_points_per_voxel = 2;
  SparseGeomSupplement core(c);
  const auto r = core.process({1000, 1000, 1000}, 3, 1, {100, 100, 1, 0}, 1, 1.01);
  require(r.status == SparseGeomStatus::OK && r.points.size() == 1, "voxel noise rejection");
  near(r.points[0].x, 0.005);
  near(r.points[0].y, 0);
  near(r.points[0].z, 1);
  c = config();
  c.stride_px = 2;
  SparseGeomSupplement sparse(c);
  const auto s = sparse.process(std::vector<std::uint16_t>(9, 1000), 3, 3,
                                {2, 4, 1, 1}, 1, 1);
  require(s.points.size() == 4, "stride must sample both axes");
  near(s.points.front().x, -0.5);
  near(s.points.front().y, -0.25);
  near(s.points.front().z, 1);
}
void invalid_depths() {
  SparseGeomSupplement core(config());
  auto r = core.process({0, 0, 0}, 3, 1, {1, 1, 0, 0}, 1, 1);
  require(r.status == SparseGeomStatus::OK && r.points.empty(), "zero depth filtering");
  r = core.process({0, 199, 3001, 65535}, 4, 1, {1, 1, 0, 0}, 2, 2);
  require(r.status == SparseGeomStatus::OK && r.points.empty(), "out-of-range filtering");
  r = core.process({200, 3000}, 2, 1, {1, 1, 0, 0}, 3, 3);
  require(r.points.size() == 2, "inclusive depth bounds");
}
void stale_rejection() {
  auto c = config();
  c.depth_max_age_ms = 420;
  SparseGeomSupplement core(c);
  require(core.process({1000}, 1, 1, {1, 1, 0, 0}, 0, 0.42).points.size() == 1,
          "age equality must be accepted");
  const auto r = core.process({1000}, 1, 1, {1, 1, 0, 0}, 1, 1.421);
  require(r.status == SparseGeomStatus::STALE && r.points.empty(), "stale output must be empty");
  c.depth_max_age_ms = 150;
  SparseGeomSupplement usb3(c);
  const auto u = usb3.process({1000}, 1, 1, {1, 1, 0, 0}, 1, 1.2);
  require(u.status == SparseGeomStatus::STALE && u.points.empty(), "age threshold is configurable");
}
void output_cap() {
  auto c = config();
  c.max_output_points = 3;
  SparseGeomSupplement core(c);
  const auto r = core.process(std::vector<std::uint16_t>(20, 1000), 20, 1,
                              {1, 1, 0, 0}, 1, 1);
  require(r.status == SparseGeomStatus::OK && r.points.size() == 3, "hard output cap");
  near(r.points[0].x, 0);
  near(r.points[2].x, 2);
}
void ground_and_confirmation() {
  auto c = config();
  c.ground_y_max_m = 0;
  c.confirm_frames = 2;
  SparseGeomSupplement core(c);
  const auto run = [&](double stamp) {
    return core.process({1000, 1000, 1000}, 1, 3, {1, 1, 0, 1}, stamp, stamp);
  };
  require(run(1).points.empty(), "first observation requires confirmation");
  require(run(1).points.empty(), "repeated stamp cannot confirm");
  require(run(1.1).points.size() == 2, "optical Y filter and confirmation");
  const auto stale = core.process({1000}, 1, 1, {1, 1, 0, 0}, 1.2, 2);
  require(stale.status == SparseGeomStatus::STALE && stale.points.empty(), "stale reset");
  require(run(2.1).points.empty(), "stale frame clears confirmation");
  require(run(2.2).points.size() == 2, "reconfirmed");
  require(run(3).points.empty(), "long gap clears confirmation");
  core.reset();
  require(run(3.1).points.empty(), "explicit reset");
}
void invalid_inputs() {
  SparseGeomSupplement core(config());
  const auto check = [](const SparseGeomResult& r) {
    require(r.status == SparseGeomStatus::INVALID_INPUT && r.points.empty(), "invalid input status");
  };
  check(core.process({1000}, 2, 1, {1, 1, 0, 0}, 1, 1));
  check(core.process({}, 0, 0, {1, 1, 0, 0}, 1, 1));
  check(core.process({1000}, 1, 1, {0, 1, 0, 0}, 1, 1));
  check(core.process({1000}, 1, 1, {1, 1, 0, 0}, 2, 1));
  check(core.process({1000}, 1, 1, {1, 1, 0, 0}, 1,
                     std::numeric_limits<double>::quiet_NaN()));
  check(core.process({1000}, 1, 1, {1e-300, 1, 1, 0}, 1, 1));
  auto c = config();
  c.stride_px = 0;
  bool threw = false;
  try { SparseGeomSupplement bad(c); } catch (const std::invalid_argument&) { threw = true; }
  require(threw, "invalid config must be rejected");
}
void optical_to_base_transform() {
  auto c = config();
  c.apply_output_transform = true;
  c.optical_to_output_R = {0,0,1, -1,0,0, 0,-1,0};
  c.optical_to_output_t = {0.1,0.0,1.07};
  c.ground_y_max_m = 0.0;
  SparseGeomSupplement core(c);
  const auto r = core.process({1500}, 1, 1, {7.5,15,-1,1}, 1, 1);
  require(r.points.size() == 1, "optical ground filter must run before transform");
  near(r.points[0].x, 1.6); near(r.points[0].y, -0.2); near(r.points[0].z, 1.17);
}
void level_floor_before_cap() {
  auto c = config();
  c.min_output_height_m = .05;
  bool rejected = false;
  try { SparseGeomSupplement bad(c); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "cannot filter height in optical frame");
  c.apply_output_transform = true;
  c.max_output_points = 1;
  c.optical_to_output_R = {0,-.6,.8, -1,0,0, 0,-.8,-.6};
  c.optical_to_output_t = {.102,0,1.2};
  SparseGeomSupplement core(c);
  const auto out = core.process({2000, 1800}, 2, 1, {10,10,0,0}, 1, 1);
  require(out.points.size() == 1, "floor must not consume point cap");
  near(out.points[0].z, .12);
}
void invalid_output_transform_rejected() {
  for (const auto matrix : {std::array<double,9>{0,0,0,0,0,0,0,0,0},
                            std::array<double,9>{-1,0,0,0,1,0,0,0,1}}) {
    auto c = config(); c.apply_output_transform = true; c.optical_to_output_R = matrix;
    bool threw = false;
    try { SparseGeomSupplement bad(c); } catch (const std::invalid_argument&) { threw = true; }
    require(threw, "invalid rotation must be rejected");
  }
}
namespace {
constexpr CameraIntrinsics kFloorCamera{220, 220, 240, 120};
SparseGeomConfig floorConfig() {
  SparseGeomConfig c;
  c.apply_output_transform = true;
  c.optical_to_output_R = {0,0,1, -1,0,0, 0,-1,0};
  c.optical_to_output_t = {0,0,1};
  c.adaptive_ground = true;
  c.min_output_height_m = .05;
  c.confirm_frames = 1;
  return c;
}
std::vector<std::uint16_t> floorFrame(double a, double offset) {
  std::vector<std::uint16_t> depth(480*360);
  for (int y = 120; y < 360; ++y) {
    const double divisor = (y-120)/220.0+a;
    if (divisor <= 0) continue;
    const double z = (1-offset)/divisor;
    if (z > 3.) continue;
    for (int x = 0; x < 480; ++x)
      depth[y*480+x] = static_cast<std::uint16_t>(std::round(z*1000));
  }
  return depth;
}
SparseGeomResult runFloor(SparseGeomSupplement& core, const std::vector<std::uint16_t>& frame, double stamp) {
  return core.process(frame, 480, 360, kFloorCamera, stamp, stamp);
}
void plane_limits() {
  SparseGeomSupplement core(floorConfig());
  const auto floor = runFloor(core, floorFrame(.06, -.03), 1);
  require(floor.ground.mode == GroundMode::FIT && floor.points.empty(), "level floor removed");
  require(std::abs(floor.ground.a-.06)<.002 && std::abs(floor.ground.c+.03)<.002,
          "recover ground orientation and height");
  for (auto bad : {floorFrame(.24,0), floorFrame(0,.15), floorFrame(0,-.12)}) {
    core.reset();
    require(runFloor(core,bad,2).ground.mode == GroundMode::PRIOR, "reject steep or elevated plane");
  }
  auto small = floorFrame(0,0);
  for (int i=0; i<480*360; ++i) if (i%480 > 80) small[i] = 0;
  core.reset();
  require(runFloor(core,small,3).ground.mode == GroundMode::PRIOR, "reject one-sided support");
  auto mixed = floorFrame(0,0);
  const auto upper = floorFrame(0,.18);
  const auto lower = floorFrame(0,-.16);
  for (int i=0; i<480*360; ++i) {
    if ((i%480/12)%3 == 1) mixed[i] = upper[i];
    if ((i%480/12)%3 == 2) mixed[i] = lower[i];
  }
  require(runFloor(core,mixed,4).ground.mode == GroundMode::PRIOR, "reject low consensus");
}
void smooth_hold_recover() {
  SparseGeomSupplement core(floorConfig());
  const auto a = runFloor(core, floorFrame(.02,0), 1);
  const auto b = runFloor(core, floorFrame(.08,0), 1.06);
  require(a.ground.mode == GroundMode::FIT && b.ground.a > .025 && b.ground.a < .045,
          "damp sudden floor change");
  const std::vector<std::uint16_t> wall(480*360, 1600);
  for (double stamp : {1.12,1.25,1.40}) {
    const auto held = runFloor(core, wall, stamp);
    require(held.ground.mode == GroundMode::HELD && held.status == SparseGeomStatus::OK &&
            !held.points.empty(), "occlusion must hold ground and report obstacle");
    near(held.ground.a,b.ground.a);
  }
  const auto prior = runFloor(core,wall,1.48);
  require(prior.ground.mode == GroundMode::PRIOR && !prior.points.empty(),
          "timeout must restore prior and preserve wall");
  near(prior.ground.a,0);
  const auto recovery = runFloor(core,floorFrame(.06,0),1.55);
  require(recovery.ground.mode == GroundMode::FIT && std::abs(recovery.ground.a-.06)<.002,
          "recover after timeout");
  require(runFloor(core,wall,.5).ground.mode == GroundMode::PRIOR,"discard future plane on clock reset");
}
void prior_strip_and_step() {
  auto cfg = floorConfig();
  cfg.confirm_frames = 2;
  SparseGeomSupplement core(cfg);
  auto frame = floorFrame(.125,-.01);
  for (int y=0; y<360; ++y)
    for (int x=0; x<480; ++x)
      if (x<180 || x>=230) frame[y*480+x]=0;
  runFloor(core,frame,1);
  auto result = runFloor(core,frame,1.06);
  require(result.ground.mode == GroundMode::PRIOR, "partial view must retain prior");
  for (const auto& p : result.points) require(p.x<2.1, "continuous floor at distance");
  for (int y=198; y<220; ++y)
    for (int x=180; x<230; ++x) frame[y*480+x] = 1900;
  runFloor(core,frame,1.12);
  result = runFloor(core,frame,1.18);
  int hits=0;
  for (const auto& p:result.points)
    if (std::abs(p.x-1.9)<.001 && p.z>.14 && p.z<.25) ++hits;
  require(hits>=3,"low step interrupts continuous ground");
  core.reset();
  auto raised = floorFrame(0,.13);
  for (int y=0; y<360; ++y)
    for (int x=0; x<480; ++x)
      if (x<180 || x>=230) raised[y*480+x]=0;
  runFloor(core,raised,2);
  const auto obstacle = runFloor(core,raised,2.06);
  require(obstacle.ground.mode == GroundMode::PRIOR && !obstacle.points.empty(),
          "an elevated horizontal surface must not become ground");
}
void cold_start_obstacle() {
  auto c = floorConfig();
  c.confirm_frames = 2;
  SparseGeomSupplement core(c);
  auto frame = floorFrame(.055,0);
  for (int y=204; y<244; ++y)
    for (int x=210; x<270; ++x) frame[y*480+x] = 1450;
  const auto first = runFloor(core,frame,1);
  require(first.ground.mode == GroundMode::FIT && first.points.empty(), "even dense voxels need two frames");
  const auto second = runFloor(core,frame,1.06);
  require(second.ground.mode == GroundMode::FIT && !second.points.empty(), "dense target confirmed");
  // Only the injected patch remains. A fitted slope must never rotate its published XYZ.
  for (const auto& p : second.points) {
    near(p.x, 1.45);
    require(p.z > .18 && p.z < .46, "static base height");
  }
  auto fixed = c;
  fixed.adaptive_ground = false;
  SparseGeomSupplement baseline(fixed);
  auto patch = frame;
  for (int y=0; y<360; ++y)
    for (int x=0; x<480; ++x)
      if (x<210 || x>=270 || y<204 || y>=244) patch[y*480+x] = 0;
  runFloor(baseline, patch, 1);
  const auto reference = runFloor(baseline, patch, 1.06);
  require(reference.points.size() == second.points.size(), "only foreground survives");
  for (std::size_t i=0; i<second.points.size(); ++i) {
    near(second.points[i].x, reference.points[i].x);
    near(second.points[i].y, reference.points[i].y);
    near(second.points[i].z, reference.points[i].z);
  }
  require(runFloor(core,frame,2).points.empty(), "gap requires fresh confirmation");
  core.reset();
  std::vector<std::uint16_t> none(frame.size(),0);
  const auto absent = runFloor(core,none,2);
  require(absent.ground.mode == GroundMode::PRIOR && absent.ground.samples == 0,
          "missing floor uses prior");
  auto invalid = c;
  invalid.apply_output_transform = false;
  bool rejected = false;
  try { SparseGeomSupplement bad(invalid); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "no ground estimation without a prior");
}
}  // namespace
std::string xml_escape(const std::string& text) {
  std::string escaped;
  for (const char ch : text) {
    switch (ch) {
      case '&': escaped += "&amp;"; break;
      case '<': escaped += "&lt;"; break;
      case '>': escaped += "&gt;"; break;
      case '\"': escaped += "&quot;"; break;
      case '\'': escaped += "&apos;"; break;
      default: escaped += ch;
    }
  }
  return escaped;
}

int main(int argc, char* argv[]) {
  if (argc != 1 && (argc != 3 || std::string(argv[1]) != "--junit")) {
    std::cerr << "Usage: test_sparse_geom_supplement [--junit <path>]\n";
    return 1;
  }
  const struct TestCase {
    const char* name;
    void (*run)();
  } tests[] = {
    {"plane_limits", plane_limits},
    {"smooth_hold_recover", smooth_hold_recover},
    {"prior_strip_and_step", prior_strip_and_step},
    {"cold_start_obstacle", cold_start_obstacle},
    {"projection_and_noise", projection_and_noise},
    {"invalid_depths", invalid_depths},
    {"stale_rejection", stale_rejection},
    {"output_cap", output_cap},
    {"ground_and_confirmation", ground_and_confirmation},
    {"invalid_inputs", invalid_inputs},
    {"optical_to_base_transform", optical_to_base_transform},
    {"level_floor_before_cap", level_floor_before_cap},
    {"invalid_output_transform_rejected", invalid_output_transform_rejected},
  };
  int failures = 0;
  std::string cases;
  for (const auto& test : tests) {
    cases += std::string("  <testcase classname=\"sparse_geom_supplement\" name=\"") +
             test.name + "\">";
    try {
      test.run();
      std::cout << "PASS " << test.name << '\n';
    } catch (const std::exception& e) {
      ++failures;
      std::cerr << "FAIL " << test.name << ": " << e.what() << '\n';
      cases += "<failure message=\"" + xml_escape(e.what()) + "\"/>";
    } catch (...) {
      ++failures;
      std::cerr << "FAIL " << test.name << ": unknown exception\n";
      cases += "<failure message=\"unknown exception\"/>";
    }
    cases += "</testcase>\n";
  }
  if (argc == 3) {
    std::ofstream report(argv[2]);
    report << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
           << "<testsuite name=\"sparse_geom_supplement\" tests=\""
           << (sizeof(tests) / sizeof(tests[0])) << "\" failures=\""
           << failures << "\" errors=\"0\" skipped=\"0\">\n"
           << cases << "</testsuite>\n";
    report.close();
    if (!report) {
      std::cerr << "Cannot write JUnit report: " << argv[2] << '\n';
      return 1;
    }
  }
  if (failures == 0) std::cout << "All 13 test groups passed.\n";
  return failures == 0 ? 0 : 1;
}
