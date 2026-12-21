// gui/process.cpp -- ProcessFrame 的 OpenCV 实现（直通演示）。
// 接入模型推理时在此替换/扩展实现，接口约定与示例见 process.h。
#include "process.h"

#include <opencv2/core.hpp>

#include <cstring>

// TODO(模型推理): 在此加载 ONNX 模型并推理（dnn 模块已静态链接），示例：
//   #include <opencv2/dnn.hpp>
//   static cv::dnn::Net net = cv::dnn::readNetFromONNX("path/to/model.onnx");
//   cv::Mat blob = cv::dnn::blobFromImage(in, 1.0 / 255.0, cv::Size(640, 640));
//   net.setInput(blob);
//   cv::Mat out = net.forward();
//   ... 后处理（NMS 等）与结果绘制，返回新的 Image（BGR24）。

Image ProcessFrame(const Image& rawBgr)
{
    // 零拷贝包装原始帧（BGR24，布局同 cv::Mat CV_8UC3）。
    const cv::Mat in(rawBgr.height, rawBgr.width, CV_8UC3,
                     const_cast<uint8_t*>(rawBgr.data.data()), rawBgr.step);

    // 直通演示：输出一份拷贝，用于验证 "采集 -> OpenCV -> 右侧预览" 链路。
    cv::Mat out;
    in.copyTo(out);

    Image result;
    result.create(out.cols, out.rows);
    if (out.isContinuous()) {
        std::memcpy(result.data.data(), out.data, result.data.size());
    } else {
        for (int y = 0; y < out.rows; ++y) {
            std::memcpy(result.data.data() + static_cast<size_t>(y) * result.step, out.ptr(y),
                        result.step);
        }
    }
    return result;
}
