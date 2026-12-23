// gui/process.cpp -- ZipperInformer 缺陷检测推理实现（测试接入）。
// 推理后端：ONNX Runtime + DirectML（GPU，DirectX 12）。onnxruntime.dll 放在 exe 同目录，
// 运行时动态加载（无链接库依赖）；DirectML 会话创建/推理失败会自动退回 ORT CPU。
// 检测结果（边框 + 类别 + 置信度）绘制在画面副本上，返回给界面右侧"处理后图像"区显示。
//
// 模型信息（ZipperInformer.onnx，输入/输出由探针确认）：
//   输入 : rgb        [1, 3, 1200, 1920]  uint8, NCHW, RGB 原始像素（不缩放不归一化）
//   输出 : detections [N, 6]              float: x1,y1,x2,y2,score,class_id（模型内部已做 NMS）
//   类别 : 0 = stain（污渍）, 1 = missing_teeth（缺齿）
#include "process.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <onnxruntime_c_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* const kModelFile = "ZipperInformer.onnx";   // 与 exe 同目录（自定义检测模型）
constexpr int kInputW = 1920;   // 模型固定输入宽（rgb uint8 [1,3,1200,1920] NCHW RGB）
constexpr int kInputH = 1200;   // 模型固定输入高
constexpr float kConfThreshold = 0.25f;       // 置信度阈值（模型输出已含 NMS）

// 是否优先用显卡推理（DirectML）。实测（RTX 3050 Laptop，YOLO11n @512x320）：DirectML ~8 ms/帧。
// 设为 false 可强制 CPU（不附加 DirectML 执行提供者）。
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

std::string ClassName(int cls)
{
    if (cls >= 0 && cls < kClassCount) {
        return kClassNames[cls];
    }
    return "class" + std::to_string(cls);
}

// ===========================================================================
// ONNX Runtime + DirectML 推理
// ===========================================================================

using DmlAppendFn = OrtStatus* (ORT_API_CALL*)(OrtSessionOptions*, int);

// 简化 ORT 状态检查：出错取错误消息后抛 std::runtime_error。
void CheckOrt(const OrtApi* api, OrtStatus* status, const char* what)
{
    if (!status) {
        return;
    }
    const std::string msg = api->GetErrorMessage(status);
    api->ReleaseStatus(status);
    throw std::runtime_error(std::string(what) + "：" + msg);
}

// ORT 会话（DirectML GPU 优先，失败退回 ORT CPU）。
struct OrtContext
{
    HMODULE module = nullptr;
    const OrtApi* api = nullptr;
    DmlAppendFn dmlAppend = nullptr;

    OrtEnv* env = nullptr;
    OrtMemoryInfo* memoryInfo = nullptr;
    OrtSessionOptions* options = nullptr;
    OrtSession* session = nullptr;   // ORT 会话句柄（OrtSession 为 onnxruntime_c_api.h 中的类型）
    std::string inputName;
    std::string outputName;
    std::vector<char> modelData;
    bool gpu = false;

    void ReleaseSession()
    {
        if (session) {
            api->ReleaseSession(session);
            session = nullptr;
        }
        if (options) {
            api->ReleaseSessionOptions(options);
            options = nullptr;
        }
    }

    // 创建会话；useDml=true 且 DLL 提供 DML 接口时附加 DirectML 执行提供者。
    void CreateSession(bool useDml)
    {
        ReleaseSession();
        CheckOrt(api, api->CreateSessionOptions(&options), "ORT 创建会话选项");
        CheckOrt(api, api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL),
                 "ORT 设置图优化级别");
        gpu = false;
        if (useDml && dmlAppend) {
            CheckOrt(api, dmlAppend(options, 0), "ORT 附加 DirectML 执行提供者");
            gpu = true;
        }
        CheckOrt(api, api->CreateSessionFromArray(env, modelData.data(), modelData.size(), options,
                                                  &session),
                 "ORT 创建推理会话");
    }

    // 初始化：动态加载 DLL → 建环境 → 读模型 → 建会话（DirectML 失败自动退 ORT CPU）。
    // DLL 缺失/损坏/版本不符或模型读取失败时抛异常（界面弹窗一次，下次采集中再重试）。
    void Initialize()
    {
        module = LoadLibraryW(L"onnxruntime.dll"); // 从 exe 同目录加载
        if (!module) {
            throw std::runtime_error(
                "加载 onnxruntime.dll 失败：请确认 onnxruntime.dll 与 onnxruntime_providers_shared.dll "
                "位于 exe 同目录。");
        }
        using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*)();
        const auto getApiBase = reinterpret_cast<GetApiBaseFn>(
            reinterpret_cast<void*>(GetProcAddress(module, "OrtGetApiBase")));
        if (!getApiBase) {
            throw std::runtime_error("onnxruntime.dll 缺少 OrtGetApiBase 导出，文件可能损坏。");
        }
        const OrtApiBase* base = getApiBase();
        api = base ? base->GetApi(ORT_API_VERSION) : nullptr;
        if (!api) {
            throw std::runtime_error("onnxruntime.dll 版本不兼容：请更新为与头文件匹配的 ORT 版本。");
        }
        dmlAppend = reinterpret_cast<DmlAppendFn>(reinterpret_cast<void*>(
            GetProcAddress(module, "OrtSessionOptionsAppendExecutionProvider_DML")));

        CheckOrt(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "camera_gui", &env), "ORT 创建环境");
        CheckOrt(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memoryInfo),
                 "ORT 创建内存描述");

        const std::string path = ExeDirectory() + "\\" + kModelFile;
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            throw std::runtime_error("加载模型失败（" + path + "）：请确认 " + kModelFile +
                                     " 位于 exe 同目录。");
        }
        const std::streamsize size = file.tellg();
        file.seekg(0);
        if (size <= 0) {
            throw std::runtime_error("模型文件为空：" + path);
        }
        modelData.resize(static_cast<size_t>(size));
        if (!file.read(modelData.data(), size)) {
            throw std::runtime_error("读取模型文件失败：" + path);
        }

        // 显卡可用则先尝试 DirectML 会话，失败退回 ORT CPU 会话。
        if (kPreferGpu && dmlAppend) {
            try {
                CreateSession(true);
            } catch (const std::exception&) {
                CreateSession(false);
            }
        } else {
            CreateSession(false);
        }

        OrtAllocator* allocator = nullptr;
        CheckOrt(api, api->GetAllocatorWithDefaultOptions(&allocator), "ORT 获取分配器");
        char* name = nullptr;
        CheckOrt(api, api->SessionGetInputName(session, 0, allocator, &name), "ORT 读取输入名");
        inputName = name;
        allocator->Free(allocator, name);
        CheckOrt(api, api->SessionGetOutputName(session, 0, allocator, &name), "ORT 读取输出名");
        outputName = name;
        allocator->Free(allocator, name);
    }
};

// 全局 ORT 上下文（懒初始化；失败抛异常，界面弹窗一次，下次采集中再重试）。
OrtContext& GetOrt()
{
    static OrtContext ort;
    static bool initialized = false;
    if (!initialized) {
        ort.Initialize();
        initialized = true;
    }
    return ort;
}

// 用 ORT 跑一帧。输入为连续内存张量（形状/类型由调用方给定）；返回输出张量的 float Mat 拷贝。
cv::Mat OrtRun(OrtContext& s, const void* data, size_t bytes, const int64_t* shape, size_t rank,
               ONNXTensorElementDataType dtype, bool& usedGpu)
{
    const OrtApi* api = s.api;
    const char* inNames[] = { s.inputName.c_str() };
    const char* outNames[] = { s.outputName.c_str() };

    OrtValue* input = nullptr;
    CheckOrt(api,
             api->CreateTensorWithDataAsOrtValue(s.memoryInfo, const_cast<void*>(data), bytes,
                                                 shape, rank, dtype, &input),
             "ORT 创建输入张量");

    const OrtValue* inputs[] = { input };
    OrtValue* outputs[] = { nullptr };
    OrtStatus* status = api->Run(s.session, nullptr, inNames, inputs, 1, outNames, 1, outputs);
    if (status && s.gpu) {
        // DirectML 推理失败（驱动/显存等）：重建 CPU 会话并重试一次。
        api->ReleaseStatus(status);
        s.CreateSession(false);
        status = api->Run(s.session, nullptr, inNames, inputs, 1, outNames, 1, outputs);
    }
    if (status) {
        api->ReleaseValue(input);
        CheckOrt(api, status, "ORT 推理"); // 抛出；无其它需释放的资源
    }
    api->ReleaseValue(input);
    OrtValue* output = outputs[0];

    // 读取输出形状与数据，拷贝为 cv::Mat（随后释放 ORT 输出）。
    cv::Mat out;
    try {
        OrtTensorTypeAndShapeInfo* info = nullptr;
        CheckOrt(api, api->GetTensorTypeAndShape(output, &info), "ORT 读取输出形状");
        size_t dimCount = 0;
        CheckOrt(api, api->GetDimensionsCount(info, &dimCount), "ORT 读取输出维度");
        if (dimCount == 0 || dimCount > 8) {
            api->ReleaseTensorTypeAndShapeInfo(info);
            throw std::runtime_error("ORT 输出维度数异常 (" + std::to_string(dimCount) + ")");
        }
        int64_t dims[8]{};
        CheckOrt(api, api->GetDimensions(info, dims, dimCount), "ORT 读取输出尺寸");
        api->ReleaseTensorTypeAndShapeInfo(info);

        float* data = nullptr;
        CheckOrt(api, api->GetTensorMutableData(output, reinterpret_cast<void**>(&data)),
                 "ORT 读取输出数据");
        std::vector<int> sizes(dimCount);
        for (size_t i = 0; i < dimCount; ++i) {
            sizes[i] = static_cast<int>(dims[i]);
        }
        out.create(static_cast<int>(dimCount), sizes.data(), CV_32F);
        if (out.total() > 0) {
            std::memcpy(out.data, data, out.total() * sizeof(float));
        }
    } catch (...) {
        api->ReleaseValue(output);
        throw;
    }
    api->ReleaseValue(output);
    usedGpu = s.gpu;
    return out;
}

// ===========================================================================
// 解码 / NMS / 绘制（与推理后端无关）
// ===========================================================================

// 解码 ZipperInformer 输出 detections [N,6]：每行 x1,y1,x2,y2,score,class_id（模型内部已做 NMS），
// 坐标为模型输入分辨率 (1920x1200) 下的像素值，按 scaleX/scaleY 换回原图坐标。
std::vector<Detection> Decode(const cv::Mat& out, float scaleX, float scaleY, int imgW, int imgH)
{
    if (out.dims != 2 || out.size[1] != 6) {
        throw std::runtime_error("模型输出形状不符合检测格式（应为 [N,6]）");
    }
    const int rows = out.size[0];
    const float* data = rows > 0 ? out.ptr<float>() : nullptr;
    std::vector<Detection> dets;
    for (int r = 0; r < rows; ++r) {
        const float* row = data + r * 6;
        const float score = row[4];
        if (score < kConfThreshold) {
            continue;
        }
        const float x1 = std::clamp(row[0] * scaleX, 0.f, static_cast<float>(imgW));
        const float y1 = std::clamp(row[1] * scaleY, 0.f, static_cast<float>(imgH));
        const float x2 = std::clamp(row[2] * scaleX, 0.f, static_cast<float>(imgW));
        const float y2 = std::clamp(row[3] * scaleY, 0.f, static_cast<float>(imgH));
        if (x2 - x1 < 1.f || y2 - y1 < 1.f) {
            continue;
        }
        Detection d;
        d.box = cv::Rect(cv::Point(static_cast<int>(std::lround(x1)), static_cast<int>(std::lround(y1))),
                         cv::Point(static_cast<int>(std::lround(x2)), static_cast<int>(std::lround(y2))));
        d.score = score;
        d.cls = static_cast<int>(std::lround(row[5]));
        dets.push_back(d);
    }
    return dets;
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

    // 1. 预处理成模型输入：RGB、NCHW、uint8，[1,3,1200,1920]（与原图同分辨率，不缩放不归一化；
    //    若输入分辨率不同则缩放到 1920x1200，检测框随后按比例还原）。
    //    用 mixChannels 一次遍历把 BGR 拆成 R/G/B 三个连续平面，直接写入复用的 CHW 缓冲。
    cv::Mat modelInput = in;
    if (in.cols != kInputW || in.rows != kInputH) {
        cv::resize(in, modelInput, cv::Size(kInputW, kInputH), 0, 0, cv::INTER_LINEAR);
    }
    static std::vector<uint8_t> chw; // 复用缓冲区（仅在采集线程中调用，无并发）
    const size_t planeSize = static_cast<size_t>(kInputW) * kInputH;
    chw.resize(3 * planeSize);
    cv::Mat planes[3] = {
        cv::Mat(kInputH, kInputW, CV_8UC1, chw.data()),
        cv::Mat(kInputH, kInputW, CV_8UC1, chw.data() + planeSize),
        cv::Mat(kInputH, kInputW, CV_8UC1, chw.data() + 2 * planeSize),
    };
    const int fromTo[] = {2, 0, 1, 1, 0, 2}; // 平面0=R(源通道2) 平面1=G(源1) 平面2=B(源0)
    cv::mixChannels(&modelInput, 1, planes, 3, fromTo, 3);

    // 2. 推理：ONNX Runtime + DirectML(GPU)，失败自动退 ORT CPU。
    bool usedGpu = false;
    const int64_t inputShape[4] = {1, 3, kInputH, kInputW};
    const cv::Mat out = OrtRun(GetOrt(), chw.data(), chw.size(), inputShape, 4,
                               ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, usedGpu);

    // 3. 解码（模型输出 [N,6] 已含 NMS）。
    const float scaleX = static_cast<float>(in.cols) / kInputW;
    const float scaleY = static_cast<float>(in.rows) / kInputH;
    const std::vector<Detection> dets = Decode(out, scaleX, scaleY, in.cols, in.rows);

    // 4. 原图拷贝一次到结果 Image 并就地画框（避免 clone + 二次整帧拷贝）。
    ProcessResult result;
    result.image.create(in.cols, in.rows);
    if (in.isContinuous()) {
        std::memcpy(result.image.data.data(), in.data, result.image.data.size());
    } else {
        for (int y = 0; y < in.rows; ++y) {
            std::memcpy(result.image.data.data() + static_cast<size_t>(y) * result.image.step,
                        in.ptr(y), result.image.step);
        }
    }
    cv::Mat annotated(in.rows, in.cols, CV_8UC3, result.image.data.data(), result.image.step);
    DrawDetections(annotated, dets);
    result.inferMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startTime)
            .count();
    result.usedGpu = usedGpu;
    return result;
}
