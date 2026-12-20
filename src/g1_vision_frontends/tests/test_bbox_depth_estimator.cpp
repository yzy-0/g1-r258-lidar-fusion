#include "g1_vision_frontends/bbox_depth_estimator.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g1_vision_frontends;

namespace {
void req(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void testForegroundCluster() {
  Config config;
  config.stride_px = 1;
  config.roi_margin_ratio = 0;
  config.min_valid_points = 1;
  config.min_valid_ratio = 0;
  std::vector<uint16_t> depth(100, 1500);
  for (int y=0; y<10; ++y)
    for (int x=7; x<10; ++x)
      depth[size_t(y)*10 + size_t(x)] = 4000;
  const auto result = estimate(depth, 10, 10, {0, 0, 10, 10}, config);
  req(result.has_distance && result.distance_m == 1.5, "nearest foreground cluster");
}

void testMinorityForegroundWinsOverBackground() {
  constexpr size_t width = 100, height = 100;
  std::vector<uint16_t> depth(width * height, 6250);
  // Foreground occupies about 18% of the sampled, inset box. The older
  // lower-quartile seed selected the majority 6.25 m background in this case.
  for (size_t y=20; y<50; ++y)
    for (size_t x=20; x<50; ++x)
      depth[y*width + x] = 2400;
  const auto result = estimate(depth, width, height, {0, 0, 100, 100});
  req(result.has_distance && result.distance_m == 2.4, "minority foreground must win");
}

void testUnsupportedForegroundDoesNotFallBackToBackground() {
  constexpr size_t width = 100, height = 100;
  std::vector<uint16_t> depth(width * height, 6250);
  // A small closer patch is below the 8% support threshold. Do not label the
  // surrounding background as the detected object's distance.
  for (size_t y=20; y<50; ++y)
    for (size_t x=20; x<30; ++x)
      depth[y*width + x] = 2400;
  const auto result = estimate(depth, width, height, {0, 0, 100, 100});
  req(!result.has_distance, "unsupported foreground must produce no range");
}

Estimate personWithWall(size_t flypoints, size_t foreground) {
  Config config;
  config.roi_margin_ratio = 0.30;
  // Central 40x40 pixels at stride 2 give 400 samples. Keep the foreground
  // count exact by putting near outliers at the other end of the ROI.
  std::vector<uint16_t> depth(100 * 100, 6250);
  for (size_t i = 0; i < foreground; ++i)
    depth[(30 + 2 * (i / 20)) * 100 + 30 + 2 * (i % 20)] = 2400;
  for (size_t i = 0; i < flypoints; ++i)
    depth[68 * 100 + 68 - 2 * i] = 400;
  return estimate(depth, 100, 100, {0, 0, 100, 100}, config);
}

void testNearFlypointsBeforePerson() {
  for (size_t n : {1u, 2u}) {
    const auto result = personWithWall(n, 240);
    req(result.valid_points == 400 && result.valid_ratio == 1.0, "ROI sample count");
    req(result.has_distance && result.distance_m == 2.4, "near flypoints hid 60% person");
  }
  req(!personWithWall(3, 240).has_distance, "do not skip a supported near cluster");
  req(!personWithWall(2, 0).has_distance, "do not recover directly to a distant wall");
  const auto far = personWithWall(0, 0);
  req(far.has_distance && far.distance_m == 6.25, "unambiguous far depth stays valid");

  // The 5% cap uses valid samples, not the full ROI. Two of 39 is too many.
  Config config;
  config.roi_margin_ratio = 0;
  config.stride_px = 1;
  std::vector<uint16_t> sparse(100, 0);
  sparse[0] = sparse[1] = 400;
  for (size_t i = 2; i < 39; ++i) sparse[i] = 2400;
  req(!estimate(sparse, 10, 10, {0, 0, 10, 10}, config).has_distance, "over 5% noise");
  sparse[39] = 2400;
  const auto limit = estimate(sparse, 10, 10, {0, 0, 10, 10}, config);
  req(limit.has_distance && limit.distance_m == 2.4, "exactly 5% noise");
}

void testWeakPersonBeforeWall() {
  for (size_t n : {0u, 1u, 2u}) {
    for (size_t count : {1u, 2u, 3u, 19u, 31u})
      req(!personWithWall(n, count).has_distance, "weak person must block 6.25 m wall");
    const auto threshold = personWithWall(n, 32);
    req(threshold.has_distance && threshold.distance_m == 2.4, "exactly 8% person");
  }
}

void testPersonCenterRegion() {
  constexpr size_t width = 100, height = 100;
  std::vector<uint16_t> depth(width * height, 6250);
  // The person occupies the central torso while chair/background pixels
  // surround it. The person-specific inset excludes most surrounding depth.
  for (size_t y=38; y<62; ++y)
    for (size_t x=38; x<62; ++x)
      depth[y*width + x] = 2400;
  Config config;
  config.roi_margin_ratio = 0.30;
  const auto result = estimate(depth, width, height, {0, 0, 100, 100}, config);
  req(result.has_distance && result.distance_m == 2.4, "person center depth");
}

void testInvalidDepth() {
  const auto result = estimate(std::vector<uint16_t>(100), 10, 10, {0, 0, 1, 1});
  req(!result.has_distance, "invalid depth");
}

void testNormalizedCoordinates() {
  std::vector<uint16_t> depth(100, 1500);
  const auto result = estimate(depth, 10, 10, {0, 0, 1, 1});
  req(result.box.width == 10, "normalized box");
}

void testClipping() {
  Config config;
  config.coord_mode = "pixel";
  const auto result = estimate(std::vector<uint16_t>(100, 1500), 10, 10,
                               {-4, -4, 8, 8}, config);
  req(result.box.x == 0 && result.box.width == 4, "clipping");
}

void testRenderBounds() {
  Image image{10, 10, 30, std::vector<uint8_t>(300)};
  req(render(image, {{{-5, -5, 20, 20}, "person", .9, 1.5, true}}, "f/1/0ms"),
      "render bounds");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    testForegroundCluster();
    testMinorityForegroundWinsOverBackground();
    testUnsupportedForegroundDoesNotFallBackToBackground();
    testNearFlypointsBeforePerson();
    testWeakPersonBeforeWall();
    testPersonCenterRegion();
    testInvalidDepth();
    testNormalizedCoordinates();
    testClipping();
    testRenderBounds();
    if (argc == 3 && std::string(argv[1]) == "--junit") {
      std::ofstream output(argv[2]);
      output << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
                "<testsuite name=\"bbox_depth_estimator\" tests=\"10\" failures=\"0\" errors=\"0\">"
                "<testcase name=\"nearest_foreground_cluster\"/>"
                "<testcase name=\"minority_foreground_wins_over_background\"/>"
                "<testcase name=\"unsupported_foreground_no_background_fallback\"/>"
                "<testcase name=\"near_flypoints_before_person\"/>"
                "<testcase name=\"weak_person_before_wall\"/>"
                "<testcase name=\"person_center_depth\"/>"
                "<testcase name=\"invalid_depth\"/>"
                "<testcase name=\"normalized_coordinates\"/>"
                "<testcase name=\"clipping\"/>"
                "<testcase name=\"render_bounds\"/>"
                "</testsuite>\n";
      if (!output) throw std::runtime_error("junit output");
    } else if (argc != 1) {
      throw std::runtime_error("usage");
    }
    std::cout << "all 10 tests passed\n";
  } catch (const std::exception& exception) {
    std::cerr << exception.what() << "\n";
    return 1;
  }
  return 0;
}
