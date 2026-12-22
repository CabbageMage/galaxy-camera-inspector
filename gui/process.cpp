// gui/process.cpp -- 模型推理实现：Ultralytics YOLO11n 检测（best.onnx，模型放在 exe 同目录）。
// 检测结果（边框 + 类别 + 置信度）绘制在画面副本上，返回给界面右侧"处理后图像"区显示。
//
// 模型信息（来自 ONNX 元数据）：
//   输入 : images  [1, 3, 640, 640]   RGB, 归一化 1/255, 无内置 NMS
//   输出 : output0 [1, 4+2, 8400]     cx,cy,w,h + 2 类分数（已 sigmoid）
//   类别 : 0 = stain（污渍）, 1 = missing_teeth（缺齿）
#include "process.h"

#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* const kModelFile = "best.onnx";   // 与 exe 同目录
constexpr int kInputSize = 640;               // 模型固定输入尺寸
constexpr float kConfThreshold = 0.25f;       // 置信度阈值
constexpr float kNmsThreshold = 0.45f;        // NMS IoU 阈值

// 检测到显卡时是否优先用 GPU 推理。
// 实测（RTX 3050 Laptop + OpenCV OpenCL 后端，YOLO11n @640）：GPU ~280 ms/帧，CPU ~75 ms/帧。
// OpenCV 经典 dnn 的 OpenCL 后端缺 clBLAS，小模型上 GPU 反而更慢；
// 若追求速度可改 false 强制 CPU，或换 ONNX Runtime(DirectML/CUDA) 等加速方案。
constexpr bool kPreferGpu = true;

// 类别名与模型元数据 names 一致；换模型时改这里（数量以模型输出为准，多出的自动用 classN 兜底）
const char* const kClassNames[] = { "stain", "missing_teeth" };
constexpr int kClassCount = static_cast<int>(sizeof(kClassNames) / sizeof(kClassNames[0]));

struct Detection
{
    cv::Rect box;
    float score = 0.f;
    int cls = 0;
};

// 当前推理是否走 GPU(OpenCL)：由 Model() 初始化时检测决定，运行期失败会回退为 false。
bool g_useGpu = false;

// 显卡状态判断：存在可用的 OpenCL 设备（NVIDIA/AMD/Intel 显卡驱动）即视为有显卡。
bool GpuAvailable()
{
    if (!cv::ocl::haveOpenCL() || !cv::ocl::useOpenCL()) {
        return false;
    }
    try {
        cv::ocl::Context& ctx = cv::ocl::Context::getDefault();
        if (ctx.ndevices() <= 0) {
            return false;
        }
        return ctx.device(0).available();
    } catch (const cv::Exception&) {
        return false;
    }
}

// 懒加载模型（在采集线程中首次调用时加载；失败抛异常，界面弹窗一次，下次采集中再重试）。
cv::dnn::Net& Model()
{
    static cv::dnn::Net net;
    static bool loaded = false;
    if (!loaded) {
        const std::string path = ExeDirectory() + "\\" + kModelFile;
        try {
            net = cv::dnn::readNetFromONNX(path);
        } catch (const cv::Exception& e) {
            throw std::runtime_error("加载模型失败（" + path + "）：请确认 best.onnx 位于 exe 同目录。" +
                                     std::string(e.msg));
        }
        // OpenCL 内核编译缓存固定到 exe 同目录的 ocl_cache（项目内），
        // 避免默认写到系统临时目录（%TEMP%\opencv\...）。
        const std::string oclCacheDir = ExeDirectory() + "\\ocl_cache";
        _putenv_s("OPENCV_OPENCL_CACHE_DIR", oclCacheDir.c_str());

        // 显卡检测：能识别到显卡就调用显卡推理，否则用 CPU（kPreferGpu 可强制关闭）。
        g_useGpu = kPreferGpu && GpuAvailable();
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(g_useGpu ? cv::dnn::DNN_TARGET_OPENCL : cv::dnn::DNN_TARGET_CPU);
        loaded = true;
    }
    return net;
}

std::string ClassName(int cls)
{
    if (cls >= 0 && cls < kClassCount) {
        return kClassNames[cls];
    }
    return "class" + std::to_string(cls);
}

// 解码 + 按类别 NMS + 把边框从 640 letterbox 坐标还原到原图坐标。
std::vector<Detection> Decode(const cv::Mat& out, float scale, int imgW, int imgH)
{
    // out: [1, 4+nc, 8400]
    if (out.dims != 3 || out.size[1] <= 4) {
        throw std::runtime_error("模型输出形状不符合 YOLO 检测格式");
    }
    const int rows = out.size[1];
    const int cols = out.size[2];
    const int ncls = rows - 4;
    const float* data = out.ptr<float>();

    std::vector<Detection> dets;
    for (int i = 0; i < cols; ++i) {
        int best = -1;
        float bestScore = 0.f;
        for (int c = 0; c < ncls; ++c) {
            const float s = data[(4 + c) * cols + i];
            if (s > bestScore) {
                bestScore = s;
                best = c;
            }
        }
        if (best < 0 || bestScore < kConfThreshold) {
            continue;
        }
        const float cx = data[0 * cols + i];
        const float cy = data[1 * cols + i];
        const float w = data[2 * cols + i];
        const float h = data[3 * cols + i];
        // letterbox 左上贴齐，只需除以缩放比例；再钳位到原图范围。
        const float x1 = std::clamp((cx - w * 0.5f) / scale, 0.f, static_cast<float>(imgW));
        const float y1 = std::clamp((cy - h * 0.5f) / scale, 0.f, static_cast<float>(imgH));
        const float x2 = std::clamp((cx + w * 0.5f) / scale, 0.f, static_cast<float>(imgW));
        const float y2 = std::clamp((cy + h * 0.5f) / scale, 0.f, static_cast<float>(imgH));
        if (x2 - x1 < 1.f || y2 - y1 < 1.f) {
            continue;
        }
        Detection d;
        d.box = cv::Rect(cv::Point(static_cast<int>(std::lround(x1)), static_cast<int>(std::lround(y1))),
                         cv::Point(static_cast<int>(std::lround(x2)), static_cast<int>(std::lround(y2))));
        d.score = bestScore;
        d.cls = best;
        dets.push_back(d);
    }

    // 按类别分别做 NMS，避免不同类别的重叠框互相抑制。
    std::vector<Detection> kept;
    for (int c = 0; c < ncls; ++c) {
        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> owners;
        for (int i = 0; i < static_cast<int>(dets.size()); ++i) {
            if (dets[i].cls == c) {
                boxes.push_back(dets[i].box);
                scores.push_back(dets[i].score);
                owners.push_back(i);
            }
        }
        if (boxes.empty()) {
            continue;
        }
        std::vector<int> picked;
        cv::dnn::NMSBoxes(boxes, scores, kConfThreshold, kNmsThreshold, picked);
        for (const int k : picked) {
            kept.push_back(dets[owners[k]]);
        }
    }
    return kept;
}

void DrawDetections(cv::Mat& img, const std::vector<Detection>& dets)
{
    const double fontScale = std::max(0.6, img.cols / 1600.0);
    const int thickness = std::max(2, static_cast<int>(std::lround(fontScale * 2)));
    for (const auto& d : dets) {
        // 两类用不同颜色：stain 红，missing_teeth 蓝（BGR）。
        const cv::Scalar color = (d.cls % 2 == 0) ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 80, 0);
        cv::rectangle(img, d.box, color, thickness);

        char scoreText[32]{};
        std::snprintf(scoreText, sizeof(scoreText), " %.2f", static_cast<double>(d.score));
        const std::string label = ClassName(d.cls) + scoreText;

        int baseline = 0;
        const cv::Size ts =
            cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
        const int bgHeight = ts.height + baseline + 8;
        // 标签条贴在检测框上沿；若超出画面顶部则贴住画面顶。
        const int top = std::max(0, d.box.y - bgHeight);
        cv::rectangle(img, cv::Rect(d.box.x, top, ts.width + 8, bgHeight), color, cv::FILLED);
        cv::putText(img, label, cv::Point(d.box.x + 4, top + 4 + ts.height),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(255, 255, 255), thickness,
                    cv::LINE_AA);
    }
}

} // namespace

ProcessResult ProcessFrame(const Image& rawBgr)
{
    if (rawBgr.empty()) {
        return ProcessResult{};
    }
    // 计时：预处理 + 推理 + 后处理 + 绘制的整帧处理耗时。
    const auto startTime = std::chrono::steady_clock::now();

    // 零拷贝包装原始帧（BGR24，布局同 cv::Mat CV_8UC3）。
    const cv::Mat in(rawBgr.height, rawBgr.width, CV_8UC3,
                     const_cast<uint8_t*>(rawBgr.data.data()), rawBgr.step);

    // 1. LetterBox：保持比例缩放到 640x640 内，右下补 (114,114,114)（Ultralytics 约定）。
    const float scale = std::min(static_cast<float>(kInputSize) / static_cast<float>(in.cols),
                                 static_cast<float>(kInputSize) / static_cast<float>(in.rows));
    const int newW = static_cast<int>(std::lround(in.cols * scale));
    const int newH = static_cast<int>(std::lround(in.rows * scale));
    cv::Mat letter;
    cv::resize(in, letter, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(letter, letter, 0, kInputSize - newH, 0, kInputSize - newW,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    // 2. 推理（模型期望 RGB、1/255）。GPU(OpenCL) 推理失败时自动回退 CPU 重试一次。
    cv::dnn::Net& net = Model();
    cv::Mat blob = cv::dnn::blobFromImage(letter, 1.0 / 255.0, cv::Size(kInputSize, kInputSize),
                                          cv::Scalar(), true, false);
    cv::Mat out;
    try {
        net.setInput(blob, "images");
        out = net.forward();
    } catch (const cv::Exception&) {
        if (!g_useGpu) {
            throw;
        }
        g_useGpu = false; // 驱动/显存等运行时问题：本进程此后固定用 CPU
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        net.setInput(blob, "images");
        out = net.forward();
    }

    // 3. 解码 + NMS + 绘制。
    const std::vector<Detection> dets = Decode(out, scale, in.cols, in.rows);
    cv::Mat annotated = in.clone();
    DrawDetections(annotated, dets);

    // 4. 拷贝回 Image（BGR24 布局）。
    ProcessResult result;
    result.image.create(annotated.cols, annotated.rows);
    if (annotated.isContinuous()) {
        std::memcpy(result.image.data.data(), annotated.data, result.image.data.size());
    } else {
        for (int y = 0; y < annotated.rows; ++y) {
            std::memcpy(result.image.data.data() + static_cast<size_t>(y) * result.image.step,
                        annotated.ptr(y), result.image.step);
        }
    }
    result.inferMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startTime)
            .count();
    result.usedGpu = g_useGpu;
    return result;
}
