// gui/process.cpp -- YOLO11n 缺陷检测推理实现。
// 推理后端优先级：
//   1. ONNX Runtime + DirectML（GPU，DirectX 12）：onnxruntime.dll 放在 exe 同目录，
//      运行时动态加载（无链接库依赖）；DirectML 会话创建/推理失败会自动退回 ORT CPU。
//   2. OpenCV dnn（OPENCL/CPU）：onnxruntime.dll 不存在时的兜底路径（原有实现）。
// 检测结果（边框 + 类别 + 置信度）绘制在画面副本上，返回给界面右侧"处理后图像"区显示。
//
// 模型信息（来自 ONNX 元数据，best_512_320.onnx，imgsz [320, 512] = [高, 宽]）：
//   输入 : images  [1, 3, 320, 512]   RGB, 归一化 1/255, 无内置 NMS
//   输出 : output0 [1, 4+2, 3360]     cx,cy,w,h + 2 类分数（已 sigmoid）
//   类别 : 0 = stain（污渍）, 1 = missing_teeth（缺齿）
#include "process.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <onnxruntime_c_api.h>
#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/dnn.hpp>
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

const char* const kModelFile = "best_512_320.onnx";   // 与 exe 同目录（YOLO11n，输入 512x320）
constexpr int kInputW = 512;   // 模型固定输入宽（ONNX 元数据 imgsz [320, 512] = [高, 宽]）
constexpr int kInputH = 320;   // 模型固定输入高
constexpr float kConfThreshold = 0.25f;       // 置信度阈值
constexpr float kNmsThreshold = 0.45f;        // NMS IoU 阈值

// 是否允许显卡推理：优先 ONNX Runtime + DirectML(GPU)；回退到 OpenCV 时对应 OpenCL。
// 实测（RTX 3050 Laptop，YOLO11n，参考值见 CLAUDE.md）：
//   ORT DirectML @512x320 ~8 ms/帧、@640 ~12 ms/帧；OpenCV CPU ~75 ms/帧；OpenCV OpenCL ~280 ms/帧。
// 设为 false 可强制 CPU（ORT 不附加 DirectML，OpenCV 回退也不开 OpenCL）。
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
// 后端一：ONNX Runtime + DirectML（优先，GPU 推理）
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
    // 返回 false 表示 onnxruntime.dll 不可用（调用方回退 OpenCV 推理）；其它错误抛异常。
    bool Initialize()
    {
        module = LoadLibraryW(L"onnxruntime.dll"); // 优先从 exe 同目录加载
        if (!module) {
            return false;
        }
        using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*)();
        const auto getApiBase = reinterpret_cast<GetApiBaseFn>(
            reinterpret_cast<void*>(GetProcAddress(module, "OrtGetApiBase")));
        if (!getApiBase) {
            return false;
        }
        const OrtApiBase* base = getApiBase();
        api = base ? base->GetApi(ORT_API_VERSION) : nullptr;
        if (!api) {
            return false;
        }
        dmlAppend = reinterpret_cast<DmlAppendFn>(reinterpret_cast<void*>(
            GetProcAddress(module, "OrtSessionOptionsAppendExecutionProvider_DML")));

        CheckOrt(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "camera_gui", &env), "ORT 创建环境");
        CheckOrt(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memoryInfo),
                 "ORT 创建内存描述");

        const std::string path = ExeDirectory() + "\\" + kModelFile;
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            throw std::runtime_error("加载模型失败（" + path +
                                     "）：请确认 best.onnx 位于 exe 同目录。");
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
        return true;
    }
};

// 取全局 ORT 会话；onnxruntime.dll 不存在时返回 nullptr（回退 OpenCV 推理）。
OrtContext* GetOrt()
{
    static OrtContext ort;
    static bool attempted = false;
    static bool available = false;
    if (!attempted) {
        attempted = true;
        available = ort.Initialize();
    }
    return available ? &ort : nullptr;
}

// 用 ORT 跑一帧。blob 为 [1,3,640,640] CV_32F 连续内存；返回 [1, 4+nc, 8400] 的 float Mat 拷贝。
cv::Mat OrtRun(OrtContext& s, const cv::Mat& blob, bool& usedGpu)
{
    const OrtApi* api = s.api;
    const int64_t inputShape[4] = {1, 3, kInputH, kInputW};
    const char* inNames[] = { s.inputName.c_str() };
    const char* outNames[] = { s.outputName.c_str() };

    OrtValue* input = nullptr;
    CheckOrt(api,
             api->CreateTensorWithDataAsOrtValue(s.memoryInfo, blob.data,
                                                 blob.total() * blob.elemSize(), inputShape, 4,
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input),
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
        std::memcpy(out.data, data, out.total() * sizeof(float));
    } catch (...) {
        api->ReleaseValue(output);
        throw;
    }
    api->ReleaseValue(output);
    usedGpu = s.gpu;
    return out;
}

// ===========================================================================
// 后端二：OpenCV dnn（回退路径，onnxruntime.dll 不存在时使用）
// ===========================================================================

// OpenCV 路径当前是否走 OpenCL：由 Model() 初始化时检测决定，运行期失败会回退为 false。
bool g_ocvUseGpu = false;

// OpenCV 路径的显卡状态判断：存在可用的 OpenCL 设备即视为有显卡。
bool OcvGpuAvailable()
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

// 懒加载 OpenCV 模型（失败抛异常，界面弹窗一次，下次采集中再重试）。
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
        g_ocvUseGpu = kPreferGpu && OcvGpuAvailable();
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(g_ocvUseGpu ? cv::dnn::DNN_TARGET_OPENCL : cv::dnn::DNN_TARGET_CPU);
        loaded = true;
    }
    return net;
}

// 用 OpenCV dnn 跑一帧；GPU(OpenCL) 失败时自动回退 CPU 重试一次。
cv::Mat OpenCvRun(const cv::Mat& blob, bool& usedGpu)
{
    cv::dnn::Net& net = Model();
    cv::Mat out;
    try {
        net.setInput(blob, "images");
        out = net.forward();
    } catch (const cv::Exception&) {
        if (!g_ocvUseGpu) {
            throw;
        }
        g_ocvUseGpu = false; // 驱动/显存等运行时问题：本进程此后固定用 CPU
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        net.setInput(blob, "images");
        out = net.forward();
    }
    usedGpu = g_ocvUseGpu;
    return out;
}

// ===========================================================================
// 解码 / NMS / 绘制（与推理后端无关）
// ===========================================================================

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

    // 1. LetterBox：保持比例缩放到 512x320 内，右下补 (114,114,114)（Ultralytics 约定）。
    const float scale = std::min(static_cast<float>(kInputW) / static_cast<float>(in.cols),
                                 static_cast<float>(kInputH) / static_cast<float>(in.rows));
    const int newW = static_cast<int>(std::lround(in.cols * scale));
    const int newH = static_cast<int>(std::lround(in.rows * scale));
    cv::Mat letter;
    cv::resize(in, letter, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(letter, letter, 0, kInputH - newH, 0, kInputW - newW,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    // 2. 预处理成 [1,3,320,512] float（模型期望 RGB、1/255），两种后端共用。
    const cv::Mat blob = cv::dnn::blobFromImage(letter, 1.0 / 255.0,
                                                cv::Size(kInputW, kInputH), cv::Scalar(),
                                                true, false);

    // 3. 推理：优先 ONNX Runtime + DirectML(GPU)；DLL 缺失时回退 OpenCV dnn。
    bool usedGpu = false;
    cv::Mat out;
    if (OrtContext* ort = GetOrt()) {
        out = OrtRun(*ort, blob, usedGpu);
    } else {
        out = OpenCvRun(blob, usedGpu);
    }

    // 4. 解码 + NMS + 绘制。
    const std::vector<Detection> dets = Decode(out, scale, in.cols, in.rows);
    cv::Mat annotated = in.clone();
    DrawDetections(annotated, dets);

    // 5. 拷贝回 Image（BGR24 布局）。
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
    result.usedGpu = usedGpu;
    return result;
}
