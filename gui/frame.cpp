// gui/frame.cpp -- 图像容器、像素格式转换（含 Bayer 去马赛克）、BMP 保存。
#include "frame.h"

#include <windows.h>

// Galaxy 的 Windows 头文件里有前向声明在 GCC 下需要显式类型（同 camera.cpp）。
enum GX_AUTO_CONNECTION_STATUS_ENTRY : int;
#include "GxIAPI.h"
#include "DxImageProc.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

void Image::create(int w, int h)
{
    width = w;
    height = h;
    step = static_cast<size_t>(w) * 3;
    data.resize(step * static_cast<size_t>(h));
}

namespace {

void requireSize(size_t srcSize, size_t need)
{
    if (srcSize < need) {
        throw std::runtime_error("图像数据不完整：缓冲区小于一帧所需大小");
    }
}

} // namespace

Image ConvertToBgr(const void* src, int width, int height, int64_t pixelFormat, size_t srcSize)
{
    if (!src || width <= 0 || height <= 0) {
        throw std::runtime_error("图像尺寸或数据指针无效");
    }

    const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
    const auto* in = static_cast<const uint8_t*>(src);

    Image out;
    out.create(width, height);

    switch (static_cast<GX_PIXEL_FORMAT_ENTRY>(pixelFormat)) {
        case GX_PIXEL_FORMAT_MONO8: {
            requireSize(srcSize, pixelCount);
            uint8_t* dst = out.data.data();
            for (size_t i = 0; i < pixelCount; ++i) {
                const uint8_t value = in[i];
                dst[3 * i] = value;
                dst[3 * i + 1] = value;
                dst[3 * i + 2] = value;
            }
            break;
        }
        case GX_PIXEL_FORMAT_RGB8: {
            requireSize(srcSize, pixelCount * 3);
            uint8_t* dst = out.data.data();
            for (size_t i = 0; i < pixelCount; ++i) {
                dst[3 * i] = in[3 * i + 2];
                dst[3 * i + 1] = in[3 * i + 1];
                dst[3 * i + 2] = in[3 * i];
            }
            break;
        }
        case GX_PIXEL_FORMAT_BGR8:
            requireSize(srcSize, pixelCount * 3);
            std::memcpy(out.data.data(), in, pixelCount * 3);
            break;
        case GX_PIXEL_FORMAT_BAYER_RG8:
        case GX_PIXEL_FORMAT_BAYER_GR8:
        case GX_PIXEL_FORMAT_BAYER_GB8:
        case GX_PIXEL_FORMAT_BAYER_BG8: {
            requireSize(srcSize, pixelCount);
            DX_PIXEL_COLOR_FILTER filter = BAYERRG;
            switch (pixelFormat) {
                case GX_PIXEL_FORMAT_BAYER_RG8: filter = BAYERRG; break;
                case GX_PIXEL_FORMAT_BAYER_GR8: filter = BAYERGR; break;
                case GX_PIXEL_FORMAT_BAYER_GB8: filter = BAYERGB; break;
                case GX_PIXEL_FORMAT_BAYER_BG8: filter = BAYERBG; break;
                default: break;
            }
            const int ret = DxRaw8toRGB24Ex(const_cast<uint8_t*>(in), out.data.data(),
                                            static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                                            RAW2RGB_ADAPTIVE, filter, false, DX_ORDER_BGR);
            if (ret != DX_OK) {
                throw std::runtime_error("Bayer 去马赛克失败 (DxRaw8toRGB24Ex 返回 " +
                                         std::to_string(ret) + ")");
            }
            break;
        }
        default:
            throw std::runtime_error("不支持的像素格式（枚举值 " + std::to_string(pixelFormat) +
                                     "），请改用 Mono8 / BayerRG8 / BayerGR8 / BayerGB8 / BayerBG8 / RGB8 / BGR8");
    }
    return out;
}

double MeanBrightness(const Image& img)
{
    if (img.empty()) {
        return 0.0;
    }
    const size_t total = img.step * static_cast<size_t>(img.height);
    uint64_t sum = 0;
    const uint8_t* p = img.data.data();
    for (size_t i = 0; i < total; ++i) {
        sum += p[i];
    }
    return static_cast<double>(sum) / static_cast<double>(total);
}

void SaveBmp(const Image& img, const std::string& path)
{
    if (img.empty()) {
        throw std::runtime_error("没有可保存的图像");
    }

    const size_t rowBytes = img.step;
    const size_t stride = (rowBytes + 3) & ~size_t{3};
    const size_t height = static_cast<size_t>(img.height);
    constexpr size_t headerBytes = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);
    if (stride > (static_cast<size_t>(std::numeric_limits<int>::max()) - headerBytes) / height) {
        throw std::runtime_error("图像过大，无法转换为 BMP");
    }

    BITMAPFILEHEADER fileHeader{};
    fileHeader.bfType = 0x4D42;
    fileHeader.bfOffBits = static_cast<DWORD>(headerBytes);
    fileHeader.bfSize = static_cast<DWORD>(headerBytes + stride * height);

    BITMAPINFOHEADER infoHeader{};
    infoHeader.biSize = sizeof(infoHeader);
    infoHeader.biWidth = img.width;
    infoHeader.biHeight = -img.height; // 自上而下存储。
    infoHeader.biPlanes = 1;
    infoHeader.biBitCount = 24;
    infoHeader.biCompression = BI_RGB;
    infoHeader.biSizeImage = static_cast<DWORD>(stride * height);

    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    try {
        output.open(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(&fileHeader), sizeof(fileHeader));
        output.write(reinterpret_cast<const char*>(&infoHeader), sizeof(infoHeader));
        const char padding[3]{};
        for (size_t row = 0; row < height; ++row) {
            output.write(reinterpret_cast<const char*>(img.data.data() + row * rowBytes),
                         static_cast<std::streamsize>(rowBytes));
            output.write(padding, static_cast<std::streamsize>(stride - rowBytes));
        }
        output.close();
    } catch (const std::ios_base::failure&) {
        throw std::runtime_error("保存 BMP 失败：无法写入 " + path);
    }
}

std::string ExeDirectory()
{
    char buffer[MAX_PATH]{};
    const DWORD len = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) {
        return ".";
    }
    const std::filesystem::path p(buffer);
    std::string dir = p.parent_path().string();
    return dir.empty() ? std::string(".") : dir;
}
