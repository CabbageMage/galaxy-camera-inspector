// gui/process.h -- 图像处理接口：ZipperInformer 缺陷检测（ZipperInformer.onnx，ONNX Runtime + DirectML GPU 推理）。
#pragma once

#include "frame.h"

// 单帧处理结果
struct ProcessResult
{
    Image image;            // 处理后图像（空 = 界面右侧显示占位提示）
    double inferMs = 0.0;   // 本次处理耗时（毫秒：预处理 + 推理 + 后处理 + 绘制）
    bool usedGpu = false;   // true = 本次用显卡（DirectML）推理，false = CPU
};

// 采集线程每拿到一帧，先转换为统一的 BGR24 Image（8bit 三通道交错、行主序、
// 自上而下，内存布局同 OpenCV cv::Mat CV_8UC3，见 frame.h），随后调用：
//
//     ProcessResult ProcessFrame(const Image& raw);
//
// 当前实现（process.cpp，测试接入 ZipperInformer）：
//   - 加载 exe 同目录的 ZipperInformer.onnx，输入 rgb uint8 [1,3,1200,1920]（NCHW RGB 原始像素，
//     与原图同分辨率不缩放不归一化），输出 detections [N,6] = x1,y1,x2,y2,score,class_id
//     （模型内部已完成 NMS）；类别 0=stain 污渍 / 1=missing_teeth 缺齿
//   - 推理后端：ONNX Runtime + DirectML（GPU，DX12）；DirectML 失败自动退回 ORT CPU
//   - 边框/类别/置信度绘制在原图副本上返回，供界面右侧"处理后图像"区域显示
//   - inferMs 记录本次处理耗时，usedGpu 记录本次推理后端，界面状态框实时显示
// 换模型需同步修改 process.cpp 顶部的 kModelFile / kInputW / kInputH、
// 输入张量形状/类型与 Decode 解码逻辑。
//
// 注意：本函数在采集线程中同步调用，推理耗时直接叠加到采集节奏上。
// 抛出的异常不会导致程序退出：界面会弹窗提示一次（每次采集开始重置），并继续采集。
//
ProcessResult ProcessFrame(const Image& rawBgr);
