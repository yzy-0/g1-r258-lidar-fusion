#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <g1_perception_msgs/SemanticFrame2D.h>
#include <g1_perception_msgs/SemanticObject2D.h>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <vision_msgs/Detection2DArray.h>

#include "g1_vision_frontends/bbox_depth_estimator.hpp"

class R258Yolov7DemoNode {
 public:
  R258Yolov7DemoNode() : private_nh_("~") {
    private_nh_.param<std::string>("detections_topic", detections_topic_, "/vision_msgs/vision_msgs/Detections");
    private_nh_.param<std::string>("color_topic", color_topic_, "/camera/color/image_raw");
    private_nh_.param<std::string>("depth_topic", depth_topic_, "/camera/aligned_depth_to_color/image_raw");
    private_nh_.param("sync_tol_ms", sync_tol_ms_, 250.0);
    private_nh_.param("enable_viz", enable_viz_, true);
    private_nh_.param("viz_hold_ms", viz_hold_ms_, 700.0);
    semantic_pub_ = nh_.advertise<g1_perception_msgs::SemanticFrame2D>("/perception/semantic_2d", 1);
    debug_pub_ = nh_.advertise<sensor_msgs::Image>("/perception/debug_image", 1);
    detections_sub_ = nh_.subscribe(detections_topic_, 1, &R258Yolov7DemoNode::detectionsCallback, this);
    color_sub_ = nh_.subscribe(color_topic_, 1, &R258Yolov7DemoNode::colorCallback, this);
    depth_sub_ = nh_.subscribe(depth_topic_, 1, &R258Yolov7DemoNode::depthCallback, this);
  }

 private:
  void detectionsCallback(const vision_msgs::Detection2DArray::ConstPtr& msg) {
    detections_ = msg;
    process();
  }
  void colorCallback(const sensor_msgs::Image::ConstPtr& msg) {
    color_ = msg;
  }
  void depthCallback(const sensor_msgs::Image::ConstPtr& msg) {
    depth_ = msg;
  }
  void process() {
    if (!detections_ || !color_ || !depth_) return;
    if (has_last_det_seq_ && detections_->header.seq == last_det_seq_) return;
    const bool depth_enc_ok = depth_->encoding == sensor_msgs::image_encodings::MONO16 ||
                              depth_->encoding == sensor_msgs::image_encodings::TYPE_16UC1;
    if (color_->encoding != sensor_msgs::image_encodings::RGB8 || !depth_enc_ok ||
        color_->width != depth_->width || color_->height != depth_->height ||
        depth_->step < depth_->width * 2 || depth_->data.size() < depth_->step * depth_->height) {
      ROS_WARN_THROTTLE(1.0, "Drop mismatch: color=%ux%u(%s) depth=%ux%u(%s)",
                        color_->width, color_->height, color_->encoding.c_str(),
                        depth_->width, depth_->height, depth_->encoding.c_str());
      return;
    }
    const ros::Time stamp = color_->header.stamp;
    const double tolerance = sync_tol_ms_ / 1000.0;
    const double dt_det_ms = (detections_->header.stamp - stamp).toSec() * 1000.0;
    const double dt_dep_ms = (depth_->header.stamp - stamp).toSec() * 1000.0;
    if (std::abs(dt_det_ms) > sync_tol_ms_ || std::abs(dt_dep_ms) > sync_tol_ms_) {
      ROS_WARN_THROTTLE(1.0, "Drop sync: dt_det=%.1fms dt_dep=%.1fms tol=%.1fms",
                        dt_det_ms, dt_dep_ms, sync_tol_ms_);
      return;
    }

    std::vector<std::uint16_t> depth_data(static_cast<std::size_t>(depth_->width) * depth_->height);
    for (std::size_t y = 0; y < depth_->height; ++y)
      for (std::size_t x = 0; x < depth_->width; ++x)
        std::memcpy(&depth_data[y * depth_->width + x], &depth_->data[y * depth_->step + x * 2], sizeof(std::uint16_t));

    g1_perception_msgs::SemanticFrame2D frame;
    frame.header = color_->header;
    frame.source_frame_id = detections_->header.seq;
    frame.session_id = session_id_;
    frame.image_width = color_->width;
    frame.image_height = color_->height;
    frame.optical_frame_id = color_->header.frame_id;
    frame.source_id = "r258_yolov7";
    last_det_seq_ = detections_->header.seq;
    has_last_det_seq_ = true;
    std::vector<g1_vision_frontends::Detection> rendered;
    for (const auto& detection : detections_->detections) {
      const auto& box = detection.bbox;
      g1_vision_frontends::Box input{box.center.x - box.size_x / 2.0, box.center.y - box.size_y / 2.0,
                                     box.size_x, box.size_y};
      g1_perception_msgs::SemanticObject2D object;
      object.label = detection.header.frame_id.empty() ? "unknown" : detection.header.frame_id;
      g1_vision_frontends::Config depth_config;
      if (object.label == "person") depth_config.roi_margin_ratio = 0.30;
      const auto estimate = g1_vision_frontends::estimate(
          depth_data, depth_->width, depth_->height, input, depth_config);
      object.class_id = detection.results.empty() ? 0U : static_cast<std::uint32_t>(std::max<std::int64_t>(0, detection.results.front().id));
      object.score = detection.results.empty() ? -1.0F : static_cast<float>(detection.results.front().score);
      object.bbox.x_offset = static_cast<std::uint32_t>(std::max(0.0, estimate.box.x));
      object.bbox.y_offset = static_cast<std::uint32_t>(std::max(0.0, estimate.box.y));
      object.bbox.width = static_cast<std::uint32_t>(estimate.box.width);
      object.bbox.height = static_cast<std::uint32_t>(estimate.box.height);
      object.bbox.do_rectify = false;
      object.mask_encoding = g1_perception_msgs::SemanticObject2D::MASK_NONE;
      frame.objects.push_back(object);
      rendered.push_back({estimate.box, object.label, object.score, estimate.distance_m, estimate.has_distance});
    }
    semantic_pub_.publish(frame);
    if (enable_viz_ && debug_pub_.getNumSubscribers() > 0) {
      const ros::Time now = ros::Time::now();
      if (!rendered.empty()) {
        last_rendered_ = rendered;
        last_rendered_time_ = now;
      } else if (!last_rendered_.empty() && !last_rendered_time_.isZero() &&
                 (now - last_rendered_time_).toSec() * 1000.0 <= viz_hold_ms_) {
        rendered = last_rendered_;
      }
      if (!last_viz_.isZero() && (now - last_viz_).toSec() < 0.2) return;
      g1_vision_frontends::Image image{color_->width, color_->height, color_->step, color_->data};
      if (!g1_vision_frontends::render(image, rendered, "R258 YOLOv7")) return;
      sensor_msgs::Image output = *color_;
      output.encoding = sensor_msgs::image_encodings::RGB8;
      output.data = std::move(image.data);
      debug_pub_.publish(output);
      last_viz_ = now;
    }
  }

  ros::NodeHandle nh_, private_nh_;
  ros::Subscriber detections_sub_, color_sub_, depth_sub_;
  ros::Publisher semantic_pub_, debug_pub_;
  std::string detections_topic_, color_topic_, depth_topic_;
  double sync_tol_ms_ = 250.0;
  bool enable_viz_ = true;
  double viz_hold_ms_ = 700.0;
  std::vector<g1_vision_frontends::Detection> last_rendered_;
  ros::Time last_rendered_time_;
  std::uint32_t session_id_ = 1;
  std::uint32_t last_det_seq_ = 0;
  bool has_last_det_seq_ = false;
  ros::Time last_viz_;
  vision_msgs::Detection2DArray::ConstPtr detections_;
  sensor_msgs::Image::ConstPtr color_, depth_;
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "r258_yolov7_demo_node");
  R258Yolov7DemoNode node;
  ros::spin();
  return 0;
}
