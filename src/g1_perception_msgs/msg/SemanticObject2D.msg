uint32 class_id
string label
float32 score
sensor_msgs/RegionOfInterest bbox
uint8 MASK_NONE=0
uint8 MASK_RAW8=1
uint8 mask_encoding
# RAW8 is bbox.width * bbox.height bytes, ROI-local row-major.
# NONE requires empty mask_data. Payload admission limits belong to the receiver.
uint8[] mask_data
