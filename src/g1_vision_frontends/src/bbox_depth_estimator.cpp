#include "g1_vision_frontends/bbox_depth_estimator.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
namespace g1_vision_frontends {
namespace {
void pixel(Image& a,int x,int y,int r,int g,int b){
 if(x<0||y<0||size_t(x)>=a.width||size_t(y)>=a.height||a.step<a.width*3||a.data.size()<a.step*a.height)return;
 size_t i=size_t(y)*a.step+size_t(x)*3;
 a.data[i]=static_cast<std::uint8_t>(r);a.data[i+1]=static_cast<std::uint8_t>(g);a.data[i+2]=static_cast<std::uint8_t>(b);
}
const char* glyph(char c){
 switch(c){
 case 'A':return "01110100011000111111100011000110001"; case 'B':return "11110100011000111110100011000111110";
 case 'C':return "01111100001000010000100001000001111"; case 'D':return "11110100011000110001100011000111110";
 case 'E':return "11111100001000011110100001000011111"; case 'F':return "11111100001000011110100001000010000";
 case 'G':return "01111100001000010111100011000101111"; case 'H':return "10001100011000111111100011000110001";
 case 'I':return "11111001000010000100001000010011111"; case 'J':return "00111000100001000010000101001001100";
 case 'K':return "10001100101010011000101001001010001"; case 'L':return "10000100001000010000100001000011111";
 case 'M':return "10001110111010110101100011000110001"; case 'N':return "10001110011010110011100011000110001";
 case 'O':return "01110100011000110001100011000101110"; case 'P':return "11110100011000111110100001000010000";
 case 'Q':return "01110100011000110001101011001001101"; case 'R':return "11110100011000111110101001001010001";
 case 'S':return "01111100001000001110000010000111110"; case 'T':return "11111001000010000100001000010000100";
 case 'U':return "10001100011000110001100011000101110"; case 'V':return "10001100011000110001100010101000100";
 case 'W':return "10001100011000110101101011101110001"; case 'X':return "10001100010101000100010101000110001";
 case 'Y':return "10001100010101000100001000010000100"; case 'Z':return "11111000010001000100010001000011111";
 case '0':return "01110100011001110101110011000101110"; case '1':return "00100011000010000100001000010001110";
 case '2':return "01110100010000100010001000100011111"; case '3':return "11110000010000101110000010000111110";
 case '4':return "00010001100101010010111110001000010"; case '5':return "11111100001000011110000010000111110";
 case '6':return "01110100001000011110100011000101110"; case '7':return "11111000010001000100010000100001000";
 case '8':return "01110100011000101110100011000101110"; case '9':return "01110100011000101111000010000101110";
 case ' ':return "00000000000000000000000000000000000"; case '.':return "00000000000000000000000000000110000";
 case ':':return "00000001100011000000001100011000000"; case '/':return "00001000100001000100010001000010000";
 case '-':return "00000000000000011111000000000000000"; case '_':return "00000000000000000000000000000111110";
 case '%':return "11001110100001000100010001011100110"; case '(':return "00010001000100001000010000010000010";
 case ')':return "01000001000001000010000100010001000"; case '+':return "00000001000010011111001000010000000";
 default:return "00000000000000000000000000000000000";
 }
}
int textWidth(const std::string& s){return s.empty()?0:int(s.size())*12-2;}
void text(Image& a,int x,int y,const std::string& s){
 for(char ch:s){const char* bits=glyph(ch>='a'&&ch<='z'?char(ch-'a'+'A'):ch);
  for(int row=0;row<7;++row)for(int col=0;col<5;++col)if(bits[row*5+col]=='1')
   for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx)pixel(a,x+col*2+dx,y+row*2+dy,255,255,0);
  x+=12;
 }
}
void filledRect(Image& a,int x,int y,int w,int h,int r,int g,int b){for(int yy=0;yy<h;++yy)for(int xx=0;xx<w;++xx)pixel(a,x+xx,y+yy,r,g,b);}
}
Estimate estimate(const std::vector<uint16_t>& d, size_t w, size_t h, Box b, const Config& c) {
 Estimate o;
 if (!w || !h || w > SIZE_MAX / h || d.size() < w * h || !c.stride_px ||
     !std::isfinite(c.min_cluster_ratio) || c.min_cluster_ratio <= 0.0 ||
     c.min_cluster_ratio > 1.0 ||
     (c.coord_mode != "auto" && c.coord_mode != "pixel" && c.coord_mode != "normalized")) return o;
 if (c.coord_mode == "normalized" ||
     (c.coord_mode == "auto" && std::max({fabs(b.x), fabs(b.y), fabs(b.width), fabs(b.height)}) <= 1.05)) {
  b.x *= w; b.width *= w; b.y *= h; b.height *= h;
 }
 const double x0 = std::clamp(b.x, 0.0, double(w));
 const double y0 = std::clamp(b.y, 0.0, double(h));
 const double x1 = std::clamp(b.x + b.width, 0.0, double(w));
 const double y1 = std::clamp(b.y + b.height, 0.0, double(h));
 o.box = {x0, y0, std::max(0.0, x1-x0), std::max(0.0, y1-y0)};
 if (x1 <= x0 || y1 <= y0) return o;
 const int left = int(ceil(x0 + (x1-x0)*c.roi_margin_ratio));
 const int right = int(floor(x1 - (x1-x0)*c.roi_margin_ratio));
 const int top = int(ceil(y0 + (y1-y0)*c.roi_margin_ratio));
 const int bottom = int(floor(y1 - (y1-y0)*c.roi_margin_ratio));
 size_t area = 0;
 std::vector<double> z;
 for (int y=top; y<bottom; y+=int(c.stride_px)) {
  for (int x=left; x<right; x+=int(c.stride_px)) {
   ++area;
   const uint16_t mm = d[size_t(y)*w + size_t(x)];
   const double meters = mm / 1000.0;
   if (mm && meters >= c.min_depth_m && meters <= c.max_depth_m) z.push_back(meters);
  }
 }
 o.valid_points = z.size();
 o.valid_ratio = area ? double(z.size()) / double(area) : 0.0;
 if (z.empty() || z.size() < c.min_valid_points || o.valid_ratio < c.min_valid_ratio) return o;
 std::sort(z.begin(), z.end());

 const size_t required = std::max(c.min_valid_points,
     size_t(std::ceil(double(area) * c.min_cluster_ratio)));
 auto first = z.cbegin();
 const auto countCluster = [&](auto start) {
  return size_t(std::upper_bound(start, z.cend(), *start + c.cluster_band_m) - start);
 };
 size_t count = countCluster(first);
 if (count < required) {
  // Retry once for isolated near-camera returns only. A weak person at
  // normal range must block the wall even if just one pixel survived.
  constexpr double maxFlypointM = 0.50;
  constexpr double maxRecoveryM = 3.0;  // Limit only the retry to the near field.
  if (!count || count >= c.min_valid_points || count > 2 || count > z.size() / 20 ||
      z[count - 1] > maxFlypointM) return o;
  first += count;
  if (*first > maxRecoveryM) return o;
  count = countCluster(first);
  if (count < required) return o;
 }
 const auto mid = first + count / 2;
 o.distance_m = (count % 2) ? *mid : (*(mid - 1) + *mid) * 0.5;
 o.has_distance = true;
 return o;
}
bool render(Image&a,const std::vector<Detection>&ds,const std::string&info){
 if(!a.width||!a.height||a.step<a.width*3||a.data.size()<a.step*a.height)return false;
 auto drawLabel=[&](int x,int y,const std::string& label){
  int tx=std::max(0,std::min(x,int(a.width)-textWidth(label)-4));
  int ty=std::max(0,std::min(y,int(a.height)-18));
  filledRect(a,tx,ty,textWidth(label)+4,18,20,20,20);text(a,tx+2,ty+2,label);
 };
 drawLabel(0,0,info);
 for(const auto& d:ds){
  int x=int(d.box.x),y=int(d.box.y),r=int(d.box.x+d.box.width)-1,b=int(d.box.y+d.box.height)-1;
  for(int k=0;k<3;++k){for(int i=x;i<=r;++i){pixel(a,i,y+k,0,255,0);pixel(a,i,b-k,0,255,0);}for(int j=y;j<=b;++j){pixel(a,x+k,j,0,255,0);pixel(a,r-k,j,0,255,0);}}
  char values[64];std::snprintf(values,sizeof(values)," %.2f ",d.score);
  std::string label=d.label+values;
  if(d.has_distance){char dist[32];std::snprintf(dist,sizeof(dist),"%.2fm",d.distance_m);label+=dist;}else label+="N/A";
  drawLabel(x,y>=18?y-18:y,label);
 }
 return true;
}
}
