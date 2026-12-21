// gui/process.h -- 图像处理扩展接口（OpenCV 已接入，dnn 模块可用）。
#pragma once

#include "frame.h"

// ============================ 图像处理扩展接口 ============================
//
// 采集线程每拿到一帧，会先转换为统一的 BGR24 Image（8bit 三通道交错、行主序、
// 自上而下，内存布局同 OpenCV cv::Mat CV_8UC3，见 frame.h），随后调用：
//
//     Image ProcessFrame(const Image& raw);
//
//   - 返回非空 Image  -> 显示在界面右侧"处理后图像"区域
//   - 返回空 Image    -> 右侧显示占位提示
//
// 当前实现（process.cpp）：OpenCV 直通演示（拷贝一份返回），用于验证
// "采集 -> OpenCV -> 右侧预览"整条链路。当前不加载模型。
//
// 后续接入模型推理的示例（OpenCV 通过 core/imgproc/imgcodecs/dnn 静态链接，
// 头文件位于 third_party/opencv/include）：
//
//     Image ProcessFrame(const Image& raw) {
//         cv::Mat in(raw.height, raw.width, CV_8UC3,
//                    const_cast<uint8_t*>(raw.data.data()), raw.step); // 零拷贝包装
//         cv::dnn::Net net = cv::dnn::readNetFromONNX(".../model.onnx");
//         cv::Mat blob = cv::dnn::blobFromImage(in, 1.0 / 255.0,
//                                               cv::Size(640, 640));
//         net.setInput(blob);
//         cv::Mat out = net.forward();
//         // ... 后处理（NMS 等建议在 C++ 中完成）并绘制结果到 BGR24 的 Image
//         return result;
//     }
//
// 注意：本函数在采集线程中同步调用。若模型推理耗时较长，建议在实现内部
// 做异步推理/跳帧，只返回最近一次结果，避免拖慢采集与预览。
// 抛出的异常不会导致程序退出，界面会弹窗提示一次并继续采集。
//
Image ProcessFrame(const Image& rawBgr);
