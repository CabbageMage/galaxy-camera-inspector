// gui/process.h -- 图像处理接口：YOLO11n 缺陷检测（best_512_320.onnx，优先 ONNX Runtime + DirectML GPU 推理）。
#pragma once

#include "frame.h"

// 单帧处理结果
struct ProcessResult
{
    Image image;            // 处理后图像（空 = 界面右侧显示占位提示）
    double inferMs = 0.0;   // 本次处理耗时（毫秒：预处理 + 推理 + 后处理 + 绘制）
    bool usedGpu = false;   // true = 本次用显卡推理（DirectML 或 OpenCL），false = CPU
};

// 采集线程每拿到一帧，先转换为统一的 BGR24 Image（8bit 三通道交错、行主序、
// 自上而下，内存布局同 OpenCV cv::Mat CV_8UC3，见 frame.h），随后调用：
//
//     ProcessResult ProcessFrame(const Image& raw);
//
// 当前实现（process.cpp）：
//   - 加载 exe 同目录的 best_512_320.onnx（Ultralytics YOLO11n 检测模型，输入 512x320，
//     类别 0=stain 污渍 / 1=missing_teeth 缺齿；元数据见 ONNX 内 names）
//   - 推理后端优先级：
//       1) ONNX Runtime + DirectML 执行提供者（GPU，DX12）——onnxruntime.dll 放 exe 同目录、
//          运行时动态加载（无需链接库）；DirectML 会话失败自动退回 ORT CPU；
//       2) onnxruntime.dll 不存在时回退 OpenCV dnn（OpenCL/CPU）
//   - letterbox 到 640 -> 推理 -> 置信度过滤(0.25) -> 按类 NMS(0.45)
//   - 边框/类别/置信度绘制在原图副本上返回，供界面右侧"处理后图像"区域显示
//   - inferMs 记录本次处理耗时，usedGpu 记录本次推理后端，界面状态框实时显示
// 换模型只需替换 best.onnx，必要时同步修改 process.cpp 顶部的类别名/阈值常量。
//
// 注意：本函数在采集线程中同步调用，推理耗时直接叠加到采集节奏上。
// 抛出的异常不会导致程序退出：界面会弹窗提示一次（每次采集开始重置），并继续采集。
//
ProcessResult ProcessFrame(const Image& rawBgr);
