#define NOMINMAX
#include <windows.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// A forward declaration in Galaxy's Windows headers needs an explicit type in GCC.
enum GX_AUTO_CONNECTION_STATUS_ENTRY : int;
#include "GxIAPI.h"

namespace {

constexpr double exposureUs = 2000.0;
constexpr double gainDb = 0.0;
constexpr uint32_t discoveryTimeoutMs = 1000;
constexpr uint32_t frameTimeoutMs = 5000;

void check(GX_STATUS status, const std::string& operation)
{
    if (status == GX_STATUS_SUCCESS) {
        return;
    }

    char detail[512]{};
    size_t length = sizeof(detail);
    GX_STATUS lastStatus{};
    GXGetLastError(&lastStatus, detail, &length);
    throw std::runtime_error(operation + " failed (" + std::to_string(status) +
                             "): " + detail);
}

struct CameraSession {
    GX_DEV_HANDLE device = nullptr;
    bool acquiring = false;

    CameraSession()
    {
        check(GXInitLib(), "GXInitLib");
    }

    ~CameraSession()
    {
        if (acquiring) {
            GXSetCommandValue(device, "AcquisitionStop");
        }
        if (device) {
            GXCloseDevice(device);
        }
        GXCloseLib();
    }
};

void setOptionalEnum(GX_DEV_HANDLE device, const char* name, const char* value)
{
    GX_NODE_ACCESS_MODE access{};
    if (GXGetNodeAccessMode(device, name, &access) == GX_STATUS_SUCCESS &&
        (access == GX_NODE_ACCESS_MODE_RW || access == GX_NODE_ACCESS_MODE_WO)) {
        check(GXSetEnumValueByString(device, name, value), name);
    }
}

void setManualValue(GX_DEV_HANDLE device, const char* name, double requested)
{
    GX_FLOAT_VALUE feature{};
    check(GXGetFloatValue(device, name, &feature), name);
    if (requested < feature.dMin || requested > feature.dMax) {
        throw std::runtime_error(std::string(name) + " must be in [" +
                                 std::to_string(feature.dMin) + ", " +
                                 std::to_string(feature.dMax) + "]");
    }

    double value = requested;
    if (feature.bIncIsValid && feature.dInc > 0.0) {
        const double lastStep = std::floor((feature.dMax - feature.dMin) / feature.dInc);
        const double step = std::round((requested - feature.dMin) / feature.dInc);
        value = feature.dMin + (step < lastStep ? step : lastStep) * feature.dInc;
    }
    check(GXSetFloatValue(device, name, value), name);
    check(GXGetFloatValue(device, name, &feature), name);
    std::cout << name << " = " << feature.dCurValue << ' ' << feature.szUnit << '\n';
}

std::string selectCamera(const std::string& requestedSerial)
{
    uint32_t count = 0;
    check(GXUpdateAllDeviceListEx(GX_TL_TYPE_GEV, &count, discoveryTimeoutMs),
          "Enumerate GigE cameras");

    std::string selected;
    for (uint32_t index = 1; index <= count; ++index) {
        GX_DEVICE_INFO info{};
        check(GXGetDeviceInfo(index, &info), "GXGetDeviceInfo");
        if (info.emDevType != GX_DEVICE_CLASS_GEV) {
            continue;
        }

        const auto& camera = info.DevInfo.stGEVDevInfo;
        const std::string serial(reinterpret_cast<const char*>(camera.chSerialNumber),
                                 strnlen(reinterpret_cast<const char*>(camera.chSerialNumber),
                                         sizeof(camera.chSerialNumber)));
        std::cout << index << ". " << camera.chModelName << "  SN=" << serial;
        GX_DEVICE_IP_INFO ip{};
        if (GXGetDeviceIPInfo(index, &ip) == GX_STATUS_SUCCESS) {
            std::cout << "  IP=" << ip.szIP;
        }
        std::cout << '\n';

        if (selected.empty() && (requestedSerial.empty() || requestedSerial == serial)) {
            selected = serial;
        }
    }

    if (selected.empty()) {
        throw std::runtime_error(requestedSerial.empty() ? "No GigE camera found."
                                 : "GigE camera not found: " + requestedSerial);
    }
    return selected;
}

void saveBmp(const GX_FRAME_DATA& frame, const std::filesystem::path& path)
{
    if (frame.nWidth <= 0 || frame.nHeight <= 0 || frame.nImgSize <= 0) {
        throw std::runtime_error("Invalid frame dimensions or image size.");
    }

    const size_t rowBytes = static_cast<size_t>(frame.nWidth) * 3;
    const size_t stride = (rowBytes + 3) & ~size_t{3};
    const size_t height = frame.nHeight;
    constexpr size_t headerBytes = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);
    if (stride > (std::numeric_limits<int>::max() - headerBytes) / height) {
        throw std::runtime_error("Frame is too large for BMP conversion.");
    }

    const auto* pixels = static_cast<const unsigned char*>(frame.pImgBuf);
    std::vector<unsigned char> converted;
    const bool packedColor = frame.nPixelFormat == GX_PIXEL_FORMAT_BGR8 ||
                             frame.nPixelFormat == GX_PIXEL_FORMAT_RGB8;
    const size_t pixelCount = static_cast<size_t>(frame.nWidth) * height;
    if (static_cast<size_t>(frame.nImgSize) < pixelCount * (packedColor ? 3 : 1)) {
        throw std::runtime_error("Incomplete image data.");
    }
    if (frame.nPixelFormat != GX_PIXEL_FORMAT_BGR8) {
        converted.resize(rowBytes * height);
        if (frame.nPixelFormat == GX_PIXEL_FORMAT_MONO8) {
            for (size_t i = 0; i < pixelCount; ++i) {
                converted[3 * i] = converted[3 * i + 1] = converted[3 * i + 2] = pixels[i];
            }
        } else if (frame.nPixelFormat == GX_PIXEL_FORMAT_RGB8) {
            for (size_t i = 0; i < converted.size(); i += 3) {
                converted[i] = pixels[i + 2];
                converted[i + 1] = pixels[i + 1];
                converted[i + 2] = pixels[i];
            }
        } else {
            // Each pattern lists the BGR channel indices of its 2x2 Bayer tile.
            const char* pattern;
            switch (frame.nPixelFormat) {
                case GX_PIXEL_FORMAT_BAYER_RG8: pattern = "2110"; break;
                case GX_PIXEL_FORMAT_BAYER_GR8: pattern = "1201"; break;
                case GX_PIXEL_FORMAT_BAYER_GB8: pattern = "1021"; break;
                case GX_PIXEL_FORMAT_BAYER_BG8: pattern = "0112"; break;
                default:
                    throw std::runtime_error("Select Mono8, Bayer8, RGB8 or BGR8 on the camera.");
            }
            const int width = frame.nWidth;
            const int rows = frame.nHeight;
            for (int y = 0; y < rows; ++y) {
                for (int x = 0; x < width; ++x) {
                    const size_t index = static_cast<size_t>(y) * width + x;
                    const int nativeChannel = pattern[(y % 2) * 2 + x % 2] - '0';
                    int sums[3]{};
                    int counts[3]{};
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int nx = x + dx;
                            const int ny = y + dy;
                            if (nx < 0 || nx >= width || ny < 0 || ny >= rows) {
                                continue;
                            }
                            const int channel = pattern[(ny % 2) * 2 + nx % 2] - '0';
                            sums[channel] += pixels[static_cast<size_t>(ny) * width + nx];
                            ++counts[channel];
                        }
                    }
                    for (int channel = 0; channel < 3; ++channel) {
                        converted[index * 3 + channel] =
                            channel == nativeChannel || counts[channel] == 0
                                ? pixels[index] : sums[channel] / counts[channel];
                    }
                }
            }
        }
        pixels = converted.data();
    }

    BITMAPFILEHEADER fileHeader{};
    fileHeader.bfType = 0x4D42;
    fileHeader.bfOffBits = headerBytes;
    fileHeader.bfSize = static_cast<DWORD>(headerBytes + stride * height);

    BITMAPINFOHEADER infoHeader{};
    infoHeader.biSize = sizeof(infoHeader);
    infoHeader.biWidth = frame.nWidth;
    infoHeader.biHeight = -frame.nHeight; // Top-down rows.
    infoHeader.biPlanes = 1;
    infoHeader.biBitCount = 24;
    infoHeader.biCompression = BI_RGB;
    infoHeader.biSizeImage = static_cast<DWORD>(stride * height);

    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(&fileHeader), sizeof(fileHeader));
    output.write(reinterpret_cast<const char*>(&infoHeader), sizeof(infoHeader));
    const char padding[3]{};
    for (size_t row = 0; row < height; ++row) {
        output.write(reinterpret_cast<const char*>(pixels + row * rowBytes), rowBytes);
        output.write(padding, stride - rowBytes);
    }
    output.close();
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc > 2) {
        std::cerr << "Usage: camera.exe [camera_serial_number]\n";
        return 2;
    }

    try {
        CameraSession camera;
        std::string serial = selectCamera(argc == 2 ? argv[1] : "");
        std::cout << "Opening GigE camera SN=" << serial << '\n';
        GX_OPEN_PARAM open{};
        open.pszContent = serial.data();
        open.openMode = GX_OPEN_SN;
        open.accessMode = GX_ACCESS_CONTROL;
        check(GXOpenDevice(&open, &camera.device), "GXOpenDevice");

        const GX_DEV_HANDLE device = camera.device;
        setOptionalEnum(device, "TriggerSelector", "FrameStart");
        check(GXSetEnumValueByString(device, "TriggerMode", "Off"), "TriggerMode Off");
        check(GXSetEnumValueByString(device, "AcquisitionMode", "Continuous"), "AcquisitionMode");
        setOptionalEnum(device, "ExposureMode", "Timed");
        setOptionalEnum(device, "ExposureAuto", "Off");
        setOptionalEnum(device, "GainAuto", "Off");
        /*setOptionalEnum(device, "GainSelector", "All");*/
        check(GXSetEnumValueByString(device, "PixelFormat", "BayerRG8"), "PixelFormat Mono8");
        setManualValue(device, "ExposureTime", exposureUs);
        /*setManualValue(device, "Gain", gainDb);*/
        check(GXSetEnumValueByString(device, "TriggerMode", "On"), "TriggerMode On");
        check(GXSetEnumValueByString(device, "TriggerSource", "Software"), "TriggerSource");

        GX_INT_VALUE payload{};
        check(GXGetIntValue(device, "PayloadSize", &payload), "PayloadSize");
        if (payload.nCurValue <= 0 || payload.nCurValue > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error("Invalid camera payload size.");
        }
        std::vector<unsigned char> buffer(static_cast<size_t>(payload.nCurValue));
        GX_FRAME_DATA frame{};
        frame.pImgBuf = buffer.data();

        check(GXSetCommandValue(device, "AcquisitionStart"), "AcquisitionStart");
        camera.acquiring = true;
        check(GXSetCommandValue(device, "TriggerSoftware"), "TriggerSoftware");
        check(GXGetImage(device, &frame, frameTimeoutMs), "GXGetImage");
        if (frame.nStatus != GX_FRAME_STATUS_SUCCESS ||
            frame.nImgSize <= 0 || static_cast<size_t>(frame.nImgSize) > buffer.size()) {
            throw std::runtime_error("Incomplete frame, status=" + std::to_string(frame.nStatus));
        }
        check(GXSetCommandValue(device, "AcquisitionStop"), "AcquisitionStop");
        camera.acquiring = false;

        // Pass the absolute path to camera.cpp when compiling to anchor the output.
        const auto path = std::filesystem::absolute(__FILE__).parent_path() / "capture.bmp";
        saveBmp(frame, path);
        std::cout << "Saved " << frame.nWidth << 'x' << frame.nHeight << " to " << path << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
