#include <InuStreams.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <array>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace InuDev;
namespace fs = std::filesystem;
constexpr auto kWindow = "R258 | RGB / mask / overlay";
constexpr unsigned kReadTimeoutMs = 100;
constexpr unsigned kDefaultRgbChannel = 8;
constexpr unsigned kDefaultSyncMs = 50;
constexpr auto kFrameSilence = std::chrono::seconds(5);
constexpr std::uint64_t kNsPerMs = 1000000;
constexpr double kMaskOpacity = 0.45;
constexpr unsigned kClasses = 256;
volatile std::sig_atomic_t stopping = 0;
void Stop(int) { stopping = 1; }

struct Options {
    std::string mode = "yolact";
    fs::path output;
    unsigned channel = kDefaultRgbChannel;
    unsigned syncMs = kDefaultSyncMs;
};

unsigned Number(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected an unsigned integer: " + text);
    const auto number = std::stoul(text);
    if (number > std::numeric_limits<unsigned>::max()) throw std::runtime_error("Integer out of range");
    return static_cast<unsigned>(number);
}

void Check(const CInuError& error, const char* operation) {
    if (error != eOK) {
        std::ostringstream message;
        message << operation << " failed: 0x" << std::hex << static_cast<int>(error);
        throw std::runtime_error(message.str());
    }
}

template<class Stream> struct SessionPart {
    std::shared_ptr<Stream> stream;
    bool initialized = false;
    bool started = false;
    ~SessionPart() {
        if (started && stream->Stop() != eOK) std::cerr << "SDK Stop failed\n";
        if (initialized && stream->Terminate() != eOK) std::cerr << "SDK Terminate failed\n";
    }
    template<class... Args> void Init(Args... args) {
        if (!stream) throw std::runtime_error("SDK returned a null session/stream");
        Check(stream->Init(args...), "Init");
        initialized = true;
    }
    void Start() { Check(stream->Start(), "Start"); started = true; }
};

cv::Mat Mask(const CCnnAppFrame& frame, CCnnAppFrame::EOutputType expected) {
    if (!frame.Valid || frame.GetOutputType() != expected)
        throw std::runtime_error("Invalid/mismatched CNN frame: expected " + std::to_string(expected) +
                                 ", got " + std::to_string(frame.GetOutputType()));
    const auto image = frame.GetSegmentationData();
    const auto width = image ? static_cast<std::int64_t>(image->Width()) : frame.GetWidth();
    const auto height = image ? static_cast<std::int64_t>(image->Height()) : frame.GetHeight();
    const auto buffer = image ? image->BufferSize() : frame.GetDataSize();
    auto* data = image ? image->GetData() : frame.GetData();
    const auto plane = width > 0 && height > 0 ? static_cast<std::uint64_t>(width) * height : 0;
    if (!data || !plane || width > INT_MAX || height > INT_MAX ||
        (image ? (image->Format() != eSegmentationImage || image->BytesPerPixel() != sizeof(std::uint8_t) ||
                  buffer != plane) : buffer < plane))
        throw std::runtime_error("Bad U8 mask: plane_bytes=" + std::to_string(plane) +
                                 " buffer_bytes=" + std::to_string(buffer));
    return cv::Mat(static_cast<int>(height), static_cast<int>(width), CV_8UC1, data).clone();
}

cv::Vec3b Color(unsigned id) {
    return id ? cv::Vec3b(64 + (id * 73) % 192, 64 + (id * 151) % 192, 64 + (id * 199) % 192)
              : cv::Vec3b(0, 0, 0);
}

struct Views {
    cv::Mat rgb, ids, mask, overlay, legend;
    void Render(const std::map<std::uint32_t, std::string>& labels, const std::string& status) {
        cv::Mat aligned;
        cv::resize(ids, aligned, rgb.size(), 0, 0, cv::INTER_NEAREST);
        mask.create(rgb.size(), CV_8UC3);
        overlay.create(rgb.size(), CV_8UC3);
        std::array<cv::Vec3b, kClasses> colors{};
        std::array<std::size_t, kClasses> counts{};
        for (unsigned id = 0; id < colors.size(); ++id) colors[id] = Color(id);
        for (int row = 0; row < ids.rows; ++row)
            for (int col = 0; col < ids.cols; ++col) ++counts[ids.ptr<std::uint8_t>(row)[col]];
        for (int row = 0; row < rgb.rows; ++row) {
            for (int col = 0; col < rgb.cols; ++col) {
                const auto id = aligned.ptr<std::uint8_t>(row)[col];
                mask.ptr<cv::Vec3b>(row)[col] = colors[id];
                const auto pixel = rgb.ptr<cv::Vec3b>(row)[col];
                auto& blended = overlay.ptr<cv::Vec3b>(row)[col];
                for (int channel = 0; channel < 3; ++channel)
                    blended[channel] = id ? cv::saturate_cast<std::uint8_t>(
                        pixel[channel] * (1 - kMaskOpacity) + colors[id][channel] * kMaskOpacity) : pixel[channel];
            }
        }
        constexpr int kLine = 22;
        constexpr int kPadding = 8;
        std::vector<std::string> lines;
        std::vector<unsigned> active;
        for (unsigned id = 0; id < counts.size(); ++id) {
            if (!counts[id]) continue;
            const auto name = labels.find(id);
            std::ostringstream line;
            line << id << ' ' << (name == labels.end() ? "" : name->second) << ' '
                 << std::fixed << std::setprecision(1) << 100.0 * counts[id] / ids.total() << '%';
            lines.push_back(line.str());
            active.push_back(id);
        }
        legend = cv::Mat(kLine * (static_cast<int>(lines.size()) + 1), rgb.cols, CV_8UC3, cv::Scalar(28, 28, 28));
        cv::putText(legend, status, {kPadding, kLine - 5}, cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar(255,255,255));
        for (std::size_t index = 0; index < lines.size(); ++index) {
            const int yPos = kLine * (static_cast<int>(index) + 2) - 5;
            const auto color = colors[active[index]];
            cv::rectangle(legend, {kPadding, yPos - 12, 12, 12}, cv::Scalar(color[0],color[1],color[2]), cv::FILLED);
            cv::putText(legend, lines[index], {3*kPadding, yPos}, cv::FONT_HERSHEY_SIMPLEX, .5, cv::Scalar(255,255,255));
        }
    }
};

int Run(const Options& options) {
    const auto type = options.mode == "seg" ? CCnnAppFrame::eSegmentation : CCnnAppFrame::eYolact;
    std::signal(SIGINT, Stop);
    std::signal(SIGTERM, Stop);
    SessionPart<CInuSensor> sensor{CInuSensor::Create()};
    sensor.Init();
    sensor.Start();
    SessionPart<CImageStream> rgb{sensor.stream->CreateImageStream(options.channel)};
    rgb.Init(CImageStream::eBGR);
    rgb.Start();
    SessionPart<CCnnAppStream> cnn{sensor.stream->CreateCnnAppStream()};
    cnn.Init(type);
    cnn.Start();
    std::map<std::uint32_t, std::string> labels;
    if (cnn.stream->GetSegmentationLabels(labels) != eOK) {
        labels.clear();
        std::cerr << "SDK LUT unavailable; displaying raw IDs\n";
    }
    cv::namedWindow(kWindow, cv::WINDOW_NORMAL);
    std::cout << "R258 viewer started; press q or Esc in the image window to exit" << std::endl;
    auto lastPair = std::chrono::steady_clock::now();
    double fps = 0;
    std::uint64_t rgbTime = 0, maskTime = 0, paired = 0, rejected = 0;
    cv::Mat image, identifiers, canvas;
    Views views;
    int selected = 3;
    while (!stopping) {
        if (!rgbTime) {
            std::shared_ptr<const CImageFrame> frame;
            if (rgb.stream->GetFrame(frame, kReadTimeoutMs) == eOK && frame && frame->Valid && frame->Timestamp) {
                const auto width = frame->Width(), height = frame->Height();
                if (frame->Format() != eBGR || frame->BytesPerPixel() != 3 || !frame->GetData() ||
                    !width || !height || width > INT_MAX || height > INT_MAX ||
                    frame->BufferSize() % height || frame->BufferSize() / height < std::uint64_t(width) * 3)
                    throw std::runtime_error("Invalid BGR stream layout");
                image = cv::Mat(height, width, CV_8UC3, frame->GetData(), frame->BufferSize() / height).clone();
                rgbTime = frame->Timestamp;
            }
        }
        if (!maskTime && !stopping) {
            std::shared_ptr<const CCnnAppFrame> frame;
            if (cnn.stream->GetFrame(frame, kReadTimeoutMs) == eOK && frame) {
                identifiers = Mask(*frame, type);
                maskTime = frame->Timestamp;
            }
        }
        if (rgbTime && maskTime) {
            const auto delta = rgbTime > maskTime ? rgbTime - maskTime : maskTime - rgbTime;
            if (delta > std::uint64_t(options.syncMs) * kNsPerMs) {
                (rgbTime < maskTime ? rgbTime : maskTime) = 0;
                ++rejected;
            } else {
                if (std::int64_t(image.cols) * identifiers.rows != std::int64_t(image.rows) * identifiers.cols)
                    throw std::runtime_error("RGB/mask aspect ratios differ; refusing to overlay");
                const auto now = std::chrono::steady_clock::now();
                fps = 1.0 / std::chrono::duration<double>(now - lastPair).count();
                lastPair = now;
                views.rgb = image;
                views.ids = identifiers;
                std::ostringstream status;
                status << options.mode << " | " << std::fixed << std::setprecision(1) << fps << " FPS | dt "
                       << double(delta)/kNsPerMs << " ms | dropped " << rejected << " | 1 RGB  2 mask  3 overlay  s save  q quit";
                views.Render(labels, status.str());
                if (!paired) std::cout << "First synchronized RGB/mask pair; dt="
                                       << double(delta)/kNsPerMs << " ms" << std::endl;
                ++paired;
                rgbTime = maskTime = 0;
            }
        }
        if (paired) {
            const auto& current = selected == 1 ? views.rgb : selected == 2 ? views.mask : views.overlay;
            cv::vconcat(current, views.legend, canvas);
            cv::imshow(kWindow, canvas);
        } else if (!image.empty()) {
            cv::imshow(kWindow, image);
        }
        const int key = cv::waitKey(1);
        // OpenCV GTK may return -1 for WND_PROP_VISIBLE on an open window.
        // Use explicit keyboard or signal shutdown instead of this property.
        if (key == 'q' || key == 27) break;
        if (key >= '1' && key <= '3') selected = key - '0';
        if (key == 's' && paired) {
            const auto name = options.mode + "-" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
            for (const auto& output : std::array<std::pair<const char*, const cv::Mat*>,4>{{
                    {"-rgb.png", &views.rgb}, {"-ids.pgm", &views.ids},
                    {"-mask.png", &views.mask}, {"-overlay.png", &views.overlay}}}) {
                const auto path = options.output / (name + output.first);
                if (!cv::imwrite(path.string(), *output.second)) throw std::runtime_error("Cannot save " + path.string());
            }
            std::cout << "Saved " << (options.output / name) << "-*\n";
        }
        if (!stopping && std::chrono::steady_clock::now() - lastPair > kFrameSilence)
            throw std::runtime_error("No fresh synchronized RGB/mask pair; check timestamps, format and camera ownership");
    }
    cv::destroyAllWindows();
    std::cout << "R258 viewer stopped; synchronized_pairs=" << paired << std::endl;
    return 0;
}
}

int main(int argc, char** argv) {
    try {
        Options options;
        for (int index = 1; index < argc; ++index) {
            const std::string arg = argv[index];
            if (arg == "--help") {
                std::cout << "Usage: r258_live_seg_viewer --output-dir DIR [--mode yolact|seg] [--rgb-channel N] [--sync-ms N]\n";
                return 0;
            }
            if (index + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
            const std::string value = argv[++index];
            if (arg == "--mode") options.mode = value;
            else if (arg == "--output-dir") options.output = value;
            else if (arg == "--rgb-channel") options.channel = Number(value);
            else if (arg == "--sync-ms") options.syncMs = Number(value);
            else throw std::runtime_error("Unknown option " + arg);
        }
        if ((options.mode != "seg" && options.mode != "yolact") || options.output.empty() || !options.syncMs)
            throw std::runtime_error("Requires --output-dir DIR, a positive sync window, and mode seg or yolact");
        const auto display = std::getenv("DISPLAY");
        if (!display || !*display) throw std::runtime_error("DISPLAY is unset: run from a NoMachine X11 desktop terminal");
        fs::create_directories(options.output);
        return Run(options);
    } catch (const std::exception& error) {
        std::cerr << "R258 viewer: " << error.what() << '\n';
        return 1;
    }
}
