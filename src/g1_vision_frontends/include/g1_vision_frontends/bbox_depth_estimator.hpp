#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace g1_vision_frontends {
struct Box { double x=0, y=0, width=0, height=0; };
struct Config { std::string coord_mode="auto"; double min_depth_m=0.2, max_depth_m=8.0, roi_margin_ratio=0.15, min_valid_ratio=0.05, cluster_band_m=0.25, min_cluster_ratio=0.08; std::size_t stride_px=2, min_valid_points=3; };
struct Estimate { Box box; bool has_distance=false; double distance_m=0, valid_ratio=0; std::size_t valid_points=0; };
Estimate estimate(const std::vector<std::uint16_t>&, std::size_t, std::size_t, Box, const Config& = {});
struct Detection { Box box; std::string label; double score=-1, distance_m=0; bool has_distance=false; };
struct Image { std::size_t width=0,height=0,step=0; std::vector<std::uint8_t> data; };
bool render(Image&, const std::vector<Detection>&, const std::string&);
}
