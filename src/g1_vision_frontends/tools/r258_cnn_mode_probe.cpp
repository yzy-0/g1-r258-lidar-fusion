#include <InuStreams.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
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
    std::string segPgm;
    std::string yolactPgm;
};

struct ModeResult {
    Mode mode;
    bool started = false;
};

void PrintUsage(const char* program) {
    std::cout << "Usage: " << program
              << " [--modes yolov7,yolact,seg,pose,hand]"
              << " [--frames 12] [--switches 10] [--seg-pgm PATH] [--yolact-pgm PATH]\n";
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
        if (argument == "--modes" || argument == "--frames" || argument == "--switches" ||
            argument == "--seg-pgm" || argument == "--yolact-pgm") {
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
            } else if (argument == "--seg-pgm" || argument == "--yolact-pgm") {
                if (value.empty() || value.compare(0, 2, "--") == 0) {
                    std::cerr << "Missing path for " << argument << "\n";
                    return false;
                }
                (argument == "--seg-pgm" ? options.segPgm : options.yolactPgm) = value;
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
    if (!options.segPgm.empty() && options.segPgm == options.yolactPgm) {
        std::cerr << "Use distinct PGM paths for seg and yolact\n";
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

constexpr std::size_t kMaskBytesPerPixel = sizeof(std::uint8_t);
constexpr unsigned int kMaxClassId = std::numeric_limits<std::uint8_t>::max();
using SegmentationLabels = std::map<std::uint32_t, std::string>;

bool IsMaskMode(const Mode& mode) {
    return mode.type == InuDev::CCnnAppFrame::eSegmentation || mode.type == InuDev::CCnnAppFrame::eYolact;
}

void ProbeMask(const InuDev::CCnnAppFrame& frame, const Mode& mode,
               const SegmentationLabels& labels, bool report, const std::string& path) {
    if (!frame.Valid || frame.GetOutputType() != mode.type) {
        throw std::runtime_error("Invalid CNN frame or unexpected output type");
    }
    const auto image = frame.GetSegmentationData();
    if (image && (image->Format() != InuDev::eSegmentationImage || image->BytesPerPixel() != kMaskBytesPerPixel)) {
        throw std::runtime_error("GetSegmentationData returned an unexpected image format or BPP");
    }
    const std::int64_t width = image ? static_cast<std::int64_t>(image->Width()) : frame.GetWidth();
    const std::int64_t height = image ? static_cast<std::int64_t>(image->Height()) : frame.GetHeight();
    const auto* data = image ? image->GetData() : frame.GetData();
    const auto bufferBytes = image ? image->BufferSize() : frame.GetDataSize();
    const auto planeBytes = width > 0 && height > 0 ? static_cast<std::uint64_t>(width) * height : 0;
    const auto* source = image ? "GetSegmentationData" : "GetData";
    if (!data || planeBytes == 0 || (image ? bufferBytes != planeBytes : bufferBytes < planeBytes)) {
        throw std::runtime_error(std::string(source) + " is not a packed U8 mask: " +
                                 std::to_string(width) + "x" + std::to_string(height) +
                                 ", plane_bytes=" + std::to_string(planeBytes) +
                                 ", buffer_bytes=" + std::to_string(bufferBytes));
    }
    if (!report) return;

    std::array<std::size_t, kMaxClassId + 1> counts{};
    for (std::size_t index = 0; index < planeBytes; ++index) ++counts[data[index]];
    std::cout << "  MASK source=" << source << " width=" << width << " height=" << height
              << " plane_bytes=" << planeBytes << " buffer_bytes=" << bufferBytes
              << " nonzero_pixels=" << (planeBytes - counts[0]) << "\n";
    for (std::uint32_t id = 0; id < counts.size(); ++id) {
        if (!counts[id]) continue;
        const auto label = labels.find(id);
        std::cout << "  MASK_CLASS id=" << id << " pixels=" << counts[id];
        if (label != labels.end()) std::cout << " label=" << label->second;
        std::cout << "\n";
    }
    if (path.empty()) return;
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot open PGM: " + path);
    output << "P5\n" << width << " " << height << "\n" << kMaxClassId << "\n";
    output.write(reinterpret_cast<const char*>(data), planeBytes);
    output.close();
    if (!output) throw std::runtime_error("Cannot write PGM: " + path);
    std::cout << "  PGM_SAVED=" << path << "\n";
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
               const std::string& pgmPath,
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
        const bool maskMode = IsMaskMode(mode);
        SegmentationLabels labels;
        if (maskMode) {
            const auto labelError = stream->GetSegmentationLabels(labels);
            if (labelError != InuDev::eOK) {
                PrintError("  SEGMENTATION_LABELS_ERR", labelError);
                labels.clear();
            }
        }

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
            if (maskMode) {
                ProbeMask(*frame, mode, labels, successFrames == 1, pgmPath);
                continue;
            }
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
            }
        }
        if (maskMode && successFrames == 0) throw std::runtime_error("No mask frames received");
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
        bool maskFailed = false;
        for (const Mode& mode : modes) {
            ModeResult result;
            const auto& pgmPath = mode.type == InuDev::CCnnAppFrame::eYolact ? options.yolactPgm : options.segPgm;
            if (ProbeMode(sensor, mode, options.frames, pgmPath, result) && result.started) {
                successfulModes.push_back(result);
            } else if (IsMaskMode(mode)) {
                maskFailed = true;
                break;
            }
        }
        if (!maskFailed) RunSwitchStress(sensor, successfulModes, options.switches);

        if (rgbStream) { rgbStream->Stop(); rgbStream->Terminate(); }
        const InuDev::CInuError stopError = sensor->Stop();
        if (stopError != InuDev::eOK) {
            PrintError("SENSOR STOP_ERR", stopError);
        }
        const InuDev::CInuError terminateError = sensor->Terminate();
        if (terminateError != InuDev::eOK) {
            PrintError("SENSOR TERMINATE_ERR", terminateError);
        }
        return maskFailed ? 4 : 0;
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
