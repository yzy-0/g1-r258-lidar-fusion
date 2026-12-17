// Little-endian binary pipe for replay_ground.py. No ROS publishers or bag output.
#include "g1_perception_fusion/sparse_geom_supplement.hpp"
#include <chrono>
#include <iostream>
using namespace g1_perception_fusion;
template<class T> bool get(T& v) {
  return bool(std::cin.read(reinterpret_cast<char*>(&v), sizeof(v)));
}
template<class T> void put(T v) {
  std::cout.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
int main() {
  SparseGeomConfig c;
  c.apply_output_transform = true;
  c.adaptive_ground = true;
  for (auto& v : c.optical_to_output_R) if (!get(v)) return 1;
  for (auto& v : c.optical_to_output_t) if (!get(v)) return 1;
  if (!get(c.min_output_height_m) || !get(c.depth_max_age_ms)) return 1;
  SparseGeomSupplement core(c);
  std::vector<std::uint16_t> depth(1280*720);
  double t;
  CameraIntrinsics k;
  while (get(t)) {
    if (!get(k.fx) || !get(k.fy) || !get(k.cx) || !get(k.cy) ||
        !std::cin.read(reinterpret_cast<char*>(depth.data()), depth.size()*2)) return 2;
    const auto start = std::chrono::steady_clock::now();
    const auto out = core.process(depth,1280,720,k,t,t);
    const auto elapsed = std::chrono::steady_clock::now()-start;
    if (out.status != SparseGeomStatus::OK) return 3;
    put(std::chrono::duration<double,std::milli>(elapsed).count());
    put(std::uint32_t(out.ground.mode));
    put(std::uint32_t(out.points.size()));
    for (auto p : out.points) {
      put(float(p.x)); put(float(p.y)); put(float(p.z));
    }
    std::cout.flush();
  }
}
