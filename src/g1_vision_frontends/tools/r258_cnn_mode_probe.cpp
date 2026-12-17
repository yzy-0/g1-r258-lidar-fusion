#include <InuStreams.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kDefaultFrames = 12;
constexpr int kDefaultSwitches = 10;
constexpr int kFrameTimeoutMs = 2000;
constexpr int kNotableTimeout = 0x05000033;

struct Mode {
    std::string name;
    InuDev::CCnnAppFrame::EOutputType type;
};

struct Options {
    std::vector<std::string> modeNames{"yolov7", "yolact", "seg", "pose", "hand"};
    int frames = kDefaultFrames;
    int switches = kDefaultSwitches;
};

struct ModeResult {
    Mode mode;
    bool started = false;
};

void PrintUsage(const char* program) {
    std::cout << "Usage: " << program
              << " [--modes yolov7,yolact,seg,pose,hand]"
              << " [--frames 12] [--switches 10]\n";
}

bool ParsePositiveInt(const std::string& text, int& value) {
    try {
        std::size_t consumed = 0;
        const int parsed = std::stoi(text, &consumed);
        if (consumed != text.size() || parsed <= 0) {
            return false;
        }
        value = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

bool ParseModes(const std::string& text, std::vector<std::string>& names) {
    names.clear();
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const std::size_t end = text.find(',', begin);
        const std::string item = text.substr(begin, end == std::string::npos ? end : end - begin);
        if (item.empty()) {
            return false;
        }
        names.push_back(item);
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
    return !names.empty();
}

bool ParseArgs(int argc, char** argv, Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument == "--help" || argument == "-h") {
            PrintUsage(argv[0]);
            return false;
        }
        if (argument == "--modes" || argument == "--frames" || argument == "--switches") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << argument << "\n";
                return false;
            }
            const std::string value(argv[++i]);
            if (argument == "--modes") {
                if (!ParseModes(value, options.modeNames)) {
                    std::cerr << "Invalid --modes value\n";
                    return false;
                }
            } else if (argument == "--frames") {
                if (!ParsePositiveInt(value, options.frames)) {
                    std::cerr << "Invalid --frames value\n";
                    return false;
                }
            } else if (!ParsePositiveInt(value, options.switches)) {
                std::cerr << "Invalid --switches value\n";
                return false;
            }
            continue;
        }
        std::cerr << "Unknown argument: " << argument << "\n";
        PrintUsage(argv[0]);
        return false;
    }
    return true;
}

bool FindMode(const std::string& name, Mode& mode) {
    if (name == "yolov7") {
        mode = {name, InuDev::CCnnAppFrame::eObjectDetectionYoloV7};
    } else if (name == "yolact") {
        mode = {name, InuDev::CCnnAppFrame::eYolact};
    } else if (name == "seg") {
        mode = {name, InuDev::CCnnAppFrame::eSegmentation};
    } else if (name == "pose") {
        mode = {name, InuDev::CCnnAppFrame::ePoseDetection};
    } else if (name == "hand") {
        mode = {name, InuDev::CCnnAppFrame::eHandDetection};
    } else {
        return false;
    }
    return true;
}

void PrintError(const char* label, const InuDev::CInuError& error) {
    const int code = static_cast<int>(error);
    std::cout << label << "=0x" << std::hex << std::setw(8) << std::setfill('0')
              << static_cast<unsigned int>(code) << std::dec << std::setfill(' ');
    if (code == kNotableTimeout) {
        std::cout << " [NOTABLE_0x05000033]";
    }
    std::cout << "\n";
}

template <typename T>
std::size_t DataCount(const std::shared_ptr<T>& data) {
    return data ? data->size() : 0U;
}

template <typename T>
bool HasData(const std::shared_ptr<T>& data) {
    return data && !data->empty();
}

void PrintDataStatus(const std::shared_ptr<const InuDev::CCnnAppFrame>& frame) {
    const auto objects = frame->GetObjectData();
    const auto poses = frame->GetPoseData();
    const auto hands = frame->GetHandsData();
    const auto segmentation = frame->GetSegmentationData();
    const bool hasSeg = segmentation && segmentation->Width() > 0 && segmentation->Height() > 0 && segmentation->GetData() != nullptr;
    std::cout << "  DATA object=" << (HasData(objects) ? "nonempty" : "empty")
              << "/" << DataCount(objects)
              << " pose=" << (HasData(poses) ? "nonempty" : "empty")
              << "/" << DataCount(poses)
              << " hands=" << (HasData(hands) ? "nonempty" : "empty")
              << "/" << DataCount(hands)
              << " segmentation=" << (hasSeg ? "nonempty" : "empty")
              << "/" << (hasSeg ? (std::to_string(segmentation->Width()) + "x" + std::to_string(segmentation->Height())
                                   + " fmt=" + std::to_string(static_cast<int>(segmentation->Format()))
                                   + " bpp=" + std::to_string(segmentation->BytesPerPixel())) : "0") << "\n";
}

std::array<unsigned char, 3> PixelRgb(const unsigned char* pixel, int bytesPerPixel) {
    if (bytesPerPixel <= 0 || pixel == nullptr) {
        return {0, 0, 0};
    }
    if (bytesPerPixel == 1) {
        return {pixel[0], pixel[0], pixel[0]};
    }
    if (bytesPerPixel == 2) {
        return {pixel[0], pixel[0], pixel[0]};
    }
    return {pixel[0], pixel[1], pixel[2]};
}

void PrintPixelSample(const unsigned char* data, int width, int height, int bytesPerPixel) {
    if (data == nullptr || width <= 0 || height <= 0 || bytesPerPixel <= 0) {
        return;
    }
    std::set<std::array<unsigned char, 3>> unique;
    const int sampleCount = std::min(16, width * height);
    for (int index = 0; index < sampleCount; ++index) {
        unique.insert(PixelRgb(data + static_cast<std::size_t>(index) * bytesPerPixel, bytesPerPixel));
    }
    std::cout << "  PIXELS_FIRST16_UNIQUE_RGB=";
    bool first = true;
    for (const auto& pixel : unique) {
        if (!first) {
            std::cout << ";";
        }
        first = false;
        std::cout << "(" << static_cast<int>(pixel[0]) << ","
                  << static_cast<int>(pixel[1]) << ","
                  << static_cast<int>(pixel[2]) << ")";
    }
    std::cout << "\n";
}

bool SavePpm(const std::string& modeName, const std::shared_ptr<InuDev::CImageFrame>& seg) {
    if (!seg || seg->Width() <= 0 || seg->Height() <= 0 || seg->GetData() == nullptr) {
        return false;
    }
    const int width = seg->Width();
    const int height = seg->Height();
    const int bytesPerPixel = seg->BytesPerPixel();
    if (bytesPerPixel <= 0) {
        return false;
    }
    const std::string path = "/tmp/probe_" + modeName + ".ppm";
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        std::cout << "  PPM_ERR=OPEN path=" << path << "\n";
        return false;
    }
    output << "P6\n" << width << " " << height << "\n255\n";
    const auto* data = static_cast<const unsigned char*>(seg->GetData());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto pixel = PixelRgb(data + (static_cast<std::size_t>(y) * width + x) * bytesPerPixel,
                                        bytesPerPixel);
            output.write(reinterpret_cast<const char*>(pixel.data()), 3);
        }
    }
    const bool ok = output.good();
    std::cout << "  PPM_" << (ok ? "SAVED" : "ERR") << "=" << path << "\n";
    return ok;
}

void StopAndTerminate(const std::shared_ptr<InuDev::CCnnAppStream>& stream) {
    if (!stream) {
        return;
    }
    const InuDev::CInuError stopError = stream->Stop();
    if (stopError != InuDev::eOK) {
        PrintError("  CNN_STOP_ERR", stopError);
    }
    const InuDev::CInuError terminateError = stream->Terminate();
    if (terminateError != InuDev::eOK) {
        PrintError("  CNN_TERMINATE_ERR", terminateError);
    }
}

bool ProbeMode(const std::shared_ptr<InuDev::CInuSensor>& sensor,
               const Mode& mode,
               int frameCount,
               ModeResult& result) {
    result.mode = mode;
    result.started = false;
    std::cout << "MODE " << mode.name << ": BEGIN\n";
    std::shared_ptr<InuDev::CCnnAppStream> stream;
    try {
        stream = sensor->CreateCnnAppStream();
        if (!stream) {
            std::cout << "MODE " << mode.name << ": INIT_ERR=0x00000000 [NULL_STREAM]\n";
            return false;
        }
        const InuDev::CInuError initError = stream->Init(mode.type);
        if (initError != InuDev::eOK) {
            std::cout << "MODE " << mode.name << ": ";
            PrintError("INIT_ERR", initError);
            StopAndTerminate(stream);
            return false;
        }
        const InuDev::CInuError startError = stream->Start();
        if (startError != InuDev::eOK) {
            std::cout << "MODE " << mode.name << ": ";
            PrintError("START_ERR", startError);
            StopAndTerminate(stream);
            return false;
        }
        result.started = true;

        int successFrames = 0;
        int timeoutFrames = 0;
        int errorFrames = 0;
        bool firstFrame = true;
        const auto begin = std::chrono::steady_clock::now();
        for (int index = 0; index < frameCount; ++index) {
            std::shared_ptr<const InuDev::CCnnAppFrame> frame;
            const InuDev::CInuError frameError = stream->GetFrame(frame, kFrameTimeoutMs);
            if (frameError != InuDev::eOK || !frame) {
                ++errorFrames;
                const int code = static_cast<int>(frameError);
                if (code == kNotableTimeout) {
                    ++timeoutFrames;
                }
                std::cout << "  FRAME " << (index + 1) << ": ";
                PrintError("ERR", frameError);
                continue;
            }
            ++successFrames;
            const bool inspectFrame = (successFrames == 4 || (index == frameCount - 1 && firstFrame));
            if (inspectFrame) {
                firstFrame = false;
                const int fw = frame->GetWidth();
                const int fh = frame->GetHeight();
                const std::size_t fbuf = frame->GetDataSize();
                const int fbpp = (fw > 0 && fh > 0) ? static_cast<int>(fbuf / (static_cast<std::size_t>(fw) * fh)) : 0;
                std::cout << "  SAMPLE(f#" << successFrames << ") width=" << fw
                          << " height=" << fh
                          << " buf_bytes=" << fbuf
                          << " inferred_bpp=" << fbpp
                          << " data=" << (frame->GetData() != nullptr ? "non-null" : "null") << "\n";
                PrintDataStatus(frame);
                if (mode.name == "seg" || mode.name == "yolact") {
                    const auto seg = frame->GetSegmentationData();
                    if (seg && seg->GetData() != nullptr && seg->Width() > 0 && seg->Height() > 0) {
                        PrintPixelSample(static_cast<const unsigned char*>(seg->GetData()),
                                         seg->Width(), seg->Height(), seg->BytesPerPixel());
                        SavePpm(mode.name, seg);
                    } else if (frame->GetData() != nullptr && fw > 0 && fh > 0 && fbpp > 0) {
                        const auto* raw = static_cast<const unsigned char*>(frame->GetData());
                        PrintPixelSample(raw, fw, fh, fbpp);
                        const std::string path = "/tmp/probe_" + mode.name + ".ppm";
                        std::ofstream out(path, std::ios::binary);
                        if (out) {
                            out << "P6\n" << fw << " " << fh << "\n255\n";
                            for (int y = 0; y < fh; ++y) {
                                for (int x = 0; x < fw; ++x) {
                                    const auto px = PixelRgb(raw + (static_cast<std::size_t>(y) * fw + x) * fbpp, fbpp);
                                    out.write(reinterpret_cast<const char*>(px.data()), 3);
                                }
                            }
                            std::cout << "  RAW_PPM_SAVED=" << path << " bpp=" << fbpp << "\n";
                        }
                    }
                }
            }
        }
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        const double fps = elapsed > 0.0 ? static_cast<double>(successFrames) / elapsed : 0.0;
        std::cout << "MODE " << mode.name
                  << ": frames=" << successFrames << "/" << frameCount
                  << " timeout=" << timeoutFrames
                  << " errors=" << errorFrames
                  << " measured_fps=" << std::fixed << std::setprecision(3) << fps
                  << std::defaultfloat << "\n";
        StopAndTerminate(stream);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        return true;
    } catch (const std::exception& exception) {
        std::cout << "MODE " << mode.name << ": EXCEPTION=" << exception.what() << "\n";
        StopAndTerminate(stream);
        return false;
    } catch (...) {
        std::cout << "MODE " << mode.name << ": EXCEPTION=unknown\n";
        StopAndTerminate(stream);
        return false;
    }
}

void RunSwitchStress(const std::shared_ptr<InuDev::CInuSensor>& sensor,
                     const std::vector<ModeResult>& modes,
                     int switches) {
    if (switches <= 0 || modes.empty()) {
        return;
    }
    int successes = 0;
    int timeouts = 0;
    int errors = 0;
    std::cout << "SWITCH_STRESS begin count=" << switches << " modes=" << modes.size() << "\n";
    for (int index = 0; index < switches; ++index) {
        const Mode& mode = modes[static_cast<std::size_t>(index) % modes.size()].mode;
        std::shared_ptr<InuDev::CCnnAppStream> stream;
        bool counted = false;
        try {
            stream = sensor->CreateCnnAppStream();
            if (!stream) {
                ++errors;
                std::cout << "  SWITCH " << (index + 1) << " mode=" << mode.name << " ERR=NULL_STREAM\n";
                continue;
            }
            const InuDev::CInuError initError = stream->Init(mode.type);
            if (initError != InuDev::eOK) {
                ++errors;
                std::cout << "  SWITCH " << (index + 1) << " mode=" << mode.name << " ";
                PrintError("INIT_ERR", initError);
                StopAndTerminate(stream);
                continue;
            }
            const InuDev::CInuError startError = stream->Start();
            if (startError != InuDev::eOK) {
                ++errors;
                std::cout << "  SWITCH " << (index + 1) << " mode=" << mode.name << " ";
                PrintError("START_ERR", startError);
                StopAndTerminate(stream);
                continue;
            }
            for (int frameIndex = 0; frameIndex < 2; ++frameIndex) {
                std::shared_ptr<const InuDev::CCnnAppFrame> frame;
                const InuDev::CInuError frameError = stream->GetFrame(frame, kFrameTimeoutMs);
                if (frameError != InuDev::eOK || !frame) {
                    ++timeouts;
                    counted = true;
                    std::cout << "  SWITCH " << (index + 1) << " mode=" << mode.name << " ";
                    PrintError("FRAME_ERR", frameError);
                    break;
                }
            }
            if (!counted) {
                ++successes;
            }
            StopAndTerminate(stream);
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
        } catch (...) {
            ++errors;
            StopAndTerminate(stream);
            std::cout << "  SWITCH " << (index + 1) << " mode=" << mode.name << " EXCEPTION\n";
        }
    }
    std::cout << "SWITCH_STRESS success=" << successes
              << " timeout=" << timeouts
              << " errors=" << errors << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    if (!ParseArgs(argc, argv, options)) {
        return 2;
    }

    std::vector<Mode> modes;
    for (const std::string& name : options.modeNames) {
        Mode mode;
        if (!FindMode(name, mode)) {
            std::cerr << "Unknown mode: " << name << "\n";
            return 2;
        }
        modes.push_back(mode);
    }

    std::shared_ptr<InuDev::CInuSensor> sensor;
    try {
        sensor = InuDev::CInuSensor::Create();
        if (!sensor) {
            std::cerr << "SENSOR CREATE_ERR\n";
            return 3;
        }
        const InuDev::CInuError initError = sensor->Init();
        if (initError != InuDev::eOK) {
            PrintError("SENSOR INIT_ERR", initError);
            sensor->Terminate();
            return 3;
        }
        const InuDev::CInuError startError = sensor->Start();
        if (startError != InuDev::eOK) {
            PrintError("SENSOR START_ERR", startError);
            sensor->Terminate();
            return 3;
        }
        std::cout << "SENSOR started fps=15 resolution=Full\n";
        auto rgbStream = sensor->CreateImageStream(8);
        if (rgbStream && rgbStream->Init() == InuDev::eOK && rgbStream->Start() == InuDev::eOK) {
            std::cout << "RGB_STREAM_CH8 started\n";
            std::this_thread::sleep_for(std::chrono::milliseconds(800));
        }

        std::vector<ModeResult> successfulModes;
        for (const Mode& mode : modes) {
            ModeResult result;
            if (ProbeMode(sensor, mode, options.frames, result) && result.started) {
                successfulModes.push_back(result);
            }
        }
        RunSwitchStress(sensor, successfulModes, options.switches);

        if (rgbStream) { rgbStream->Stop(); rgbStream->Terminate(); }
        const InuDev::CInuError stopError = sensor->Stop();
        if (stopError != InuDev::eOK) {
            PrintError("SENSOR STOP_ERR", stopError);
        }
        const InuDev::CInuError terminateError = sensor->Terminate();
        if (terminateError != InuDev::eOK) {
            PrintError("SENSOR TERMINATE_ERR", terminateError);
        }
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "SENSOR EXCEPTION=" << exception.what() << "\n";
        if (sensor) {
            sensor->Stop();
            sensor->Terminate();
        }
        return 4;
    } catch (...) {
        std::cerr << "SENSOR EXCEPTION=unknown\n";
        if (sensor) {
            sensor->Stop();
            sensor->Terminate();
        }
        return 4;
    }
}
