// gui/frame.h -- 统一的图像容器、相机帧转换、BMP 保存。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// 统一的图像容器：8bit BGR 三通道交错、行主序、自上而下。
// 内存布局与 OpenCV cv::Mat(CV_8UC3) 完全一致，后续引入 OpenCV 时可直接零拷贝包装：
//     cv::Mat m(img.height, img.width, CV_8UC3,
//               const_cast<uint8_t*>(img.data.data()), img.step);
struct Image
{
    int width = 0;
    int height = 0;
    size_t step = 0;             // 每行字节数（= width * 3）
    std::vector<uint8_t> data;   // BGR BGR ... 自上而下

    bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
    void create(int w, int h);
};

// 把相机原始帧缓冲区转为 BGR24 Image。
// 支持: Mono8 / BayerRG8 / BayerGR8 / BayerGB8 / BayerBG8（DxImageProc 去马赛克）/ RGB8 / BGR8。
// 不支持的格式抛出 std::runtime_error（消息为 UTF-8）。
Image ConvertToBgr(const void* src, int width, int height, int64_t pixelFormat, size_t srcSize);

// 整幅图像的平均亮度（0 ~ 255）。
double MeanBrightness(const Image& img);

// 以 24bit BMP 保存。失败抛出 std::runtime_error（消息为 UTF-8）。
void SaveBmp(const Image& img, const std::string& path);

// 可执行文件所在目录（即项目根目录），用于把输出文件固定在根目录内。
std::string ExeDirectory();
