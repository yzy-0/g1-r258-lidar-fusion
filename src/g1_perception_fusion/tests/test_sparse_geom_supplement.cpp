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
  if (failures == 0) std::cout << "All 9 test groups passed.\n";
  return failures == 0 ? 0 : 1;
}
