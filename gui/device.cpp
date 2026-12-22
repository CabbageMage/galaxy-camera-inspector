// gui/device.cpp -- 银河相机设备封装与采集工作线程。
// 设计：UI 线程把命令放入队列并唤醒工作线程；工作线程独占设备句柄，
// 串行执行 SDK 调用；错误通过 WM_APP_WORKER_ERROR 交给 UI 弹窗，不会导致进程退出。
#include "device.h"

#include "process.h"
#include "util.h"

// Galaxy 的 Windows 头文件里有前向声明在 GCC 下需要显式类型（同 camera.cpp）。
enum GX_AUTO_CONNECTION_STATUS_ENTRY : int;
#include "GxIAPI.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {

constexpr uint32_t kDiscoveryTimeoutMs = 1000;
constexpr uint32_t kFrameTimeoutMs = 5000;      // 单次/定时触发等待图像超时
constexpr uint32_t kExternalGrabTimeoutMs = 200; // 外触发轮询：超时代表暂时没有触发脉冲
constexpr DWORD kSyncWaitMs = 5000;

std::string GxErrorText(const std::string& operation, GX_STATUS status)
{
    char detail[512]{};
    size_t length = sizeof(detail);
    GX_STATUS lastStatus{};
    GXGetLastError(&lastStatus, detail, &length);
    std::string text = operation + " 失败 (错误码 " + std::to_string(static_cast<int>(status)) + ")";
    if (detail[0] != '\0') {
        text += "：" + AnsiToUtf8(detail);
    }
    return text;
}

enum class GrabResult { Ok, Timeout, Error };

} // namespace

struct CameraWorker::Command
{
    enum class Type
    {
        Enumerate,
        Open,
        Close,
        SetFloat,
        SetSaveDir,
        Single,
        StartTimed,
        StartExternal,
        Stop,
        Quit,
    };

    struct Signal
    {
        HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Signal()
        {
            if (event) {
                CloseHandle(event);
            }
        }
        Signal() = default;
        Signal(const Signal&) = delete;
        Signal& operator=(const Signal&) = delete;
    };

    Type type = Type::Quit;
    std::string name;    // Open: 序列号；SetFloat: 特征名；StartExternal: 触发源
    std::string option;  // 像素格式（Single/StartTimed/StartExternal）
    double value = 0.0;  // SetFloat 目标值
    int intValue = 0;    // StartTimed: 间隔毫秒

    // 命令结果（工作线程填写，同步调用方读取）
    bool ok = false;
    std::string error;
    double applied = 0.0;
    FeatureInfo exposureInfo;
    FeatureInfo gainInfo;
    FeatureInfo delayInfo;
    std::vector<CameraBrief> devices;

    std::shared_ptr<Signal> signal; // 同步调用时非空
};

struct CameraWorker::Impl
{
    HWND hwnd = nullptr;
    std::thread thread;

    std::mutex queueMutex;
    std::deque<std::shared_ptr<Command>> queue;
    HANDLE cmdEvent = nullptr; // 自动复位事件：有新命令时唤醒工作线程

    // ---- 以下成员仅工作线程访问 ----
    bool libOk = false;
    GX_DEV_HANDLE device = nullptr;
    int stateFlag = ACQ_IDLE;
    std::string activePixelFormat;
    std::vector<unsigned char> frameBuffer;
    ULONGLONG nextTriggerTick = 0;
    int timedIntervalMs = 0;
    bool processErrorReported = false;
    std::string saveDir;       // 自动保存目录（ANSI 窄字符路径，空 = 不保存）
    uint32_t saveCounter = 0;

    // ---- 帧共享（UI 线程经 Snapshot 读取，用 frameCs 保护） ----
    CRITICAL_SECTION frameCs{};
    std::shared_ptr<Image> latestRaw;
    std::shared_ptr<Image> latestProcessed;
    uint64_t rawSeq = 0;
    uint64_t procSeq = 0;
    AcquisitionStats stats;
    uint64_t fpsWindowFrames = 0;
    ULONGLONG fpsWindowStart = 0;

    Impl()
    {
        InitializeCriticalSection(&frameCs);
        cmdEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    }

    ~Impl()
    {
        if (cmdEvent) {
            CloseHandle(cmdEvent);
        }
        DeleteCriticalSection(&frameCs);
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    void PostError(const std::wstring& text);
    void SetState(int s);
    bool SubmitSync(std::shared_ptr<Command> cmd, DWORD timeoutMs);

    void Run();
    void HandleCommand(Command& cmd);
    void HandleEnumerate(Command& cmd);
    void HandleOpen(Command& cmd);
    void HandleClose(Command& cmd);
    void HandleSetFloat(Command& cmd);
    void HandleSetSaveDir(Command& cmd);
    void HandleSingle(Command& cmd);
    void HandleStartTimed(Command& cmd);
    void HandleStartExternal(Command& cmd);
    void HandleStop(Command& cmd);

    void StepTimed();
    void StepExternal();

    bool ReadFeature(const char* name, FeatureInfo& info, std::string& err);
    bool SetOptionalEnum(const char* name, const char* value, std::string& err);
    bool SetRequiredEnum(const char* name, const char* value, std::string& err);
    bool ConfigureAcquisition(const std::string& pixelFormat, const std::string& triggerSource,
                              std::string& err);
    void StopAcquisitionInternal();
    void CloseDeviceInternal();
    void ResetFrames();
    GrabResult GrabFrame(uint32_t timeoutMs, GX_FRAME_DATA& frame, std::string& err);
    bool GrabAndPublish(uint32_t timeoutMs, std::string& err);
    void PublishFrame(GX_FRAME_DATA& frame);
    void SaveFrameToDisk(const Image& frame);
    void NotifySaveDir();
    void FailAcquisition(const std::string& err);
};

// ---------------------------------------------------------------------------
// 工作线程 -> UI
// ---------------------------------------------------------------------------

void CameraWorker::Impl::PostError(const std::wstring& text)
{
    if (!hwnd) {
        return;
    }
    auto* heap = new std::wstring(text);
    if (!PostMessageW(hwnd, WM_APP_WORKER_ERROR, 0, reinterpret_cast<LPARAM>(heap))) {
        delete heap;
    }
}

void CameraWorker::Impl::SetState(int s)
{
    stateFlag = s;
    if (hwnd) {
        PostMessageW(hwnd, WM_APP_STATE_CHANGE, static_cast<WPARAM>(s), 0);
    }
}

bool CameraWorker::Impl::SubmitSync(std::shared_ptr<Command> cmd, DWORD timeoutMs)
{
    auto signal = std::make_shared<Command::Signal>();
    cmd->signal = signal;
    {
        std::lock_guard<std::mutex> lock(queueMutex);
        queue.push_back(cmd);
    }
    SetEvent(cmdEvent);
    return WaitForSingleObject(signal->event, timeoutMs) == WAIT_OBJECT_0;
}

// ---------------------------------------------------------------------------
// 工作线程主循环
// ---------------------------------------------------------------------------

void CameraWorker::Impl::Run()
{
    {
        const GX_STATUS s = GXInitLib();
        if (s == GX_STATUS_SUCCESS) {
            libOk = true;
        } else {
            PostError(L"银河 SDK 初始化失败：" + Utf8ToWide(GxErrorText("GXInitLib", s)));
        }
    }

    for (;;) {
        std::shared_ptr<Command> cmd;
        for (;;) {
            {
                std::lock_guard<std::mutex> lock(queueMutex);
                if (queue.empty()) {
                    break;
                }
                cmd = queue.front();
                queue.pop_front();
            }
            const Command::Type type = cmd->type;
            HandleCommand(*cmd);
            if (cmd->signal) {
                SetEvent(cmd->signal->event);
            }
            if (type == Command::Type::Quit) {
                StopAcquisitionInternal();
                CloseDeviceInternal();
                if (libOk) {
                    GXCloseLib();
                    libOk = false;
                }
                return;
            }
        }

        if (stateFlag == ACQ_TIMED) {
            StepTimed();
        } else if (stateFlag == ACQ_EXTERNAL) {
            StepExternal();
        } else {
            WaitForSingleObject(cmdEvent, 50);
        }
    }
}

void CameraWorker::Impl::HandleCommand(Command& cmd)
{
    switch (cmd.type) {
        case Command::Type::Enumerate:     HandleEnumerate(cmd); break;
        case Command::Type::Open:          HandleOpen(cmd); break;
        case Command::Type::Close:         HandleClose(cmd); break;
        case Command::Type::SetFloat:      HandleSetFloat(cmd); break;
        case Command::Type::SetSaveDir:    HandleSetSaveDir(cmd); break;
        case Command::Type::Single:        HandleSingle(cmd); break;
        case Command::Type::StartTimed:    HandleStartTimed(cmd); break;
        case Command::Type::StartExternal: HandleStartExternal(cmd); break;
        case Command::Type::Stop:          HandleStop(cmd); break;
        case Command::Type::Quit:          break;
    }
}

// ---------------------------------------------------------------------------
// 命令处理
// ---------------------------------------------------------------------------

void CameraWorker::Impl::HandleEnumerate(Command& cmd)
{
    if (!libOk) {
        cmd.error = "银河 SDK 未初始化";
        return;
    }
    uint32_t count = 0;
    GX_STATUS s = GXUpdateAllDeviceListEx(GX_TL_TYPE_GEV, &count, kDiscoveryTimeoutMs);
    if (s != GX_STATUS_SUCCESS) {
        cmd.error = GxErrorText("枚举 GigE 相机", s);
        return;
    }
    for (uint32_t index = 1; index <= count; ++index) {
        GX_DEVICE_INFO info{};
        if (GXGetDeviceInfo(index, &info) != GX_STATUS_SUCCESS) {
            continue;
        }
        if (info.emDevType != GX_DEVICE_CLASS_GEV) {
            continue;
        }
        const auto& camera = info.DevInfo.stGEVDevInfo;
        CameraBrief brief;
        const auto* modelName = reinterpret_cast<const char*>(camera.chModelName);
        brief.model.assign(modelName, strnlen(modelName, sizeof(camera.chModelName)));
        const auto* serialNumber = reinterpret_cast<const char*>(camera.chSerialNumber);
        brief.serial.assign(serialNumber, strnlen(serialNumber, sizeof(camera.chSerialNumber)));
        GX_DEVICE_IP_INFO ip{};
        if (GXGetDeviceIPInfo(index, &ip) == GX_STATUS_SUCCESS) {
            brief.ip = ip.szIP;
        }
        cmd.devices.push_back(std::move(brief));
    }
    cmd.ok = true;
}

void CameraWorker::Impl::HandleOpen(Command& cmd)
{
    if (!libOk) {
        cmd.error = "银河 SDK 未初始化";
        return;
    }
    if (device) {
        CloseDeviceInternal();
    }
    GX_OPEN_PARAM open{};
    open.pszContent = cmd.name.data();
    open.openMode = GX_OPEN_SN;
    open.accessMode = GX_ACCESS_CONTROL;
    GX_DEV_HANDLE dev = nullptr;
    const GX_STATUS s = GXOpenDevice(&open, &dev);
    if (s != GX_STATUS_SUCCESS) {
        cmd.error = GxErrorText("打开相机 (SN=" + cmd.name + ")", s);
        return;
    }
    device = dev;
    SetState(ACQ_IDLE);
    ResetFrames();

    std::string readErr;
    if (!ReadFeature("ExposureTime", cmd.exposureInfo, readErr)) {
        // 读不到就保持默认值，后续应用参数时会给出具体报错
    }
    if (!ReadFeature("Gain", cmd.gainInfo, readErr)) {
    }
    if (!ReadFeature("TriggerDelay", cmd.delayInfo, readErr)) {
        // 某些相机没有 TriggerDelay（外触发才需要），界面会禁用该行
    }
    cmd.ok = true;
}

void CameraWorker::Impl::HandleClose(Command& cmd)
{
    StopAcquisitionInternal();
    SetState(ACQ_IDLE);
    if (device) {
        const GX_STATUS s = GXCloseDevice(device);
        device = nullptr;
        ResetFrames();
        if (s != GX_STATUS_SUCCESS) {
            cmd.error = GxErrorText("GXCloseDevice", s);
            return;
        }
    }
    cmd.ok = true;
}

void CameraWorker::Impl::HandleSetFloat(Command& cmd)
{
    if (!device) {
        cmd.error = "未连接相机";
        return;
    }
    const std::string& name = cmd.name;
    std::string ignored;
    if (name == "ExposureTime") {
        SetOptionalEnum("ExposureAuto", "Off", ignored);
    } else if (name == "Gain") {
        SetOptionalEnum("GainAuto", "Off", ignored);
    } else if (name == "TriggerDelay") {
        // TriggerDelay 作用于当前 TriggerSelector，先确保选中帧起始触发。
        SetOptionalEnum("TriggerSelector", "FrameStart", ignored);
    }

    GX_FLOAT_VALUE feature{};
    GX_STATUS s = GXGetFloatValue(device, name.c_str(), &feature);
    if (s != GX_STATUS_SUCCESS) {
        cmd.error = GxErrorText("读取 " + name, s);
        return;
    }

    double value = cmd.value;
    if (value < feature.dMin) {
        value = feature.dMin;
    }
    if (value > feature.dMax) {
        value = feature.dMax;
    }
    if (feature.bIncIsValid && feature.dInc > 0.0) {
        const double lastStep = std::floor((feature.dMax - feature.dMin) / feature.dInc);
        double step = std::round((value - feature.dMin) / feature.dInc);
        if (step < 0.0) {
            step = 0.0;
        }
        if (step > lastStep) {
            step = lastStep;
        }
        value = feature.dMin + step * feature.dInc;
    }

    s = GXSetFloatValue(device, name.c_str(), value);
    if (s != GX_STATUS_SUCCESS) {
        cmd.error = GxErrorText("设置 " + name, s);
        return;
    }
    s = GXGetFloatValue(device, name.c_str(), &feature);
    cmd.applied = (s == GX_STATUS_SUCCESS) ? feature.dCurValue : value;
    cmd.ok = true;
}

void CameraWorker::Impl::HandleSetSaveDir(Command& cmd)
{
    if (!cmd.name.empty()) {
        const DWORD attr = GetFileAttributesA(cmd.name.c_str());
        if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            cmd.error = "所选路径不存在或不是文件夹：" + cmd.name;
            return;
        }
    }
    saveDir = cmd.name;
    saveCounter = 0;
    cmd.ok = true;
}

void CameraWorker::Impl::HandleSingle(Command& cmd)
{
    if (!device) {
        PostError(L"未连接相机，无法触发采集");
        return;
    }
    if (stateFlag == ACQ_TIMED || stateFlag == ACQ_EXTERNAL) {
        PostError(L"连续采集进行中，请先停止后再单次触发");
        return;
    }

    std::string err;
    if (stateFlag != ACQ_SINGLE_READY || cmd.option != activePixelFormat) {
        if (!ConfigureAcquisition(cmd.option, "Software", err)) {
            PostError(L"单次触发配置失败：" + Utf8ToWide(err));
            StopAcquisitionInternal();
            SetState(ACQ_IDLE);
            return;
        }
        SetState(ACQ_SINGLE_READY);
    }

    const GX_STATUS s = GXSetCommandValue(device, "TriggerSoftware");
    if (s != GX_STATUS_SUCCESS) {
        FailAcquisition(GxErrorText("TriggerSoftware", s));
        return;
    }
    if (!GrabAndPublish(kFrameTimeoutMs, err)) {
        FailAcquisition(err);
    }
}

void CameraWorker::Impl::HandleStartTimed(Command& cmd)
{
    if (!device) {
        cmd.error = "未连接相机";
        return;
    }
    if (cmd.intValue < 1) {
        cmd.error = "定时触发间隔必须 ≥ 1 毫秒";
        return;
    }

    StopAcquisitionInternal();
    if (stateFlag != ACQ_IDLE) {
        SetState(ACQ_IDLE);
    }

    std::string err;
    if (!ConfigureAcquisition(cmd.option, "Software", err)) {
        SetState(ACQ_IDLE);
        cmd.error = err;
        return;
    }
    timedIntervalMs = cmd.intValue;
    nextTriggerTick = GetTickCount64(); // 立即触发第一帧
    EnterCriticalSection(&frameCs);
    fpsWindowFrames = 0;
    fpsWindowStart = 0;
    LeaveCriticalSection(&frameCs);
    SetState(ACQ_TIMED);
    cmd.ok = true;
}

void CameraWorker::Impl::HandleStartExternal(Command& cmd)
{
    if (!device) {
        cmd.error = "未连接相机";
        return;
    }
    if (cmd.name.empty()) {
        cmd.error = "未选择外触发源";
        return;
    }

    StopAcquisitionInternal();
    if (stateFlag != ACQ_IDLE) {
        SetState(ACQ_IDLE);
    }

    std::string err;
    if (!ConfigureAcquisition(cmd.option, cmd.name, err)) {
        SetState(ACQ_IDLE);
        cmd.error = err;
        return;
    }
    EnterCriticalSection(&frameCs);
    fpsWindowFrames = 0;
    fpsWindowStart = 0;
    LeaveCriticalSection(&frameCs);
    SetState(ACQ_EXTERNAL);
    cmd.ok = true;
}

void CameraWorker::Impl::HandleStop(Command& cmd)
{
    StopAcquisitionInternal();
    SetState(ACQ_IDLE);
    cmd.ok = true;
}

// ---------------------------------------------------------------------------
// 采集步进（工作线程循环内执行）
// ---------------------------------------------------------------------------

void CameraWorker::Impl::StepTimed()
{
    const ULONGLONG now = GetTickCount64();
    if (now < nextTriggerTick) {
        const ULONGLONG remain = nextTriggerTick - now;
        const DWORD slice = static_cast<DWORD>(remain > 20 ? 20 : remain);
        WaitForSingleObject(cmdEvent, slice);
        return;
    }

    const GX_STATUS s = GXSetCommandValue(device, "TriggerSoftware");
    if (s != GX_STATUS_SUCCESS) {
        FailAcquisition(GxErrorText("TriggerSoftware", s));
        return;
    }
    std::string err;
    if (!GrabAndPublish(kFrameTimeoutMs, err)) {
        FailAcquisition(err);
        return;
    }
    nextTriggerTick = GetTickCount64() + static_cast<ULONGLONG>(timedIntervalMs);
}

void CameraWorker::Impl::StepExternal()
{
    GX_FRAME_DATA frame{};
    std::string err;
    const GrabResult result = GrabFrame(kExternalGrabTimeoutMs, frame, err);
    if (result == GrabResult::Timeout) {
        return; // 暂时没有外触发脉冲：正常，继续等待
    }
    if (result == GrabResult::Error) {
        FailAcquisition(err);
        return;
    }
    try {
        PublishFrame(frame);
    } catch (const std::exception& e) {
        FailAcquisition(e.what());
    }
}

// ---------------------------------------------------------------------------
// 设备/采集辅助
// ---------------------------------------------------------------------------

bool CameraWorker::Impl::ReadFeature(const char* name, FeatureInfo& info, std::string& err)
{
    GX_FLOAT_VALUE feature{};
    const GX_STATUS s = GXGetFloatValue(device, name, &feature);
    if (s != GX_STATUS_SUCCESS) {
        err = GxErrorText(std::string("读取 ") + name, s);
        return false;
    }
    info.min = feature.dMin;
    info.max = feature.dMax;
    info.inc = feature.dInc;
    info.cur = feature.dCurValue;
    info.incValid = feature.bIncIsValid;
    info.unit = feature.szUnit;
    return true;
}

bool CameraWorker::Impl::SetOptionalEnum(const char* name, const char* value, std::string& err)
{
    GX_NODE_ACCESS_MODE access{};
    if (GXGetNodeAccessMode(device, name, &access) != GX_STATUS_SUCCESS) {
        return true; // 设备没有该特征：跳过
    }
    if (access != GX_NODE_ACCESS_MODE_RW && access != GX_NODE_ACCESS_MODE_WO) {
        return true;
    }
    const GX_STATUS s = GXSetEnumValueByString(device, name, value);
    if (s != GX_STATUS_SUCCESS) {
        err = GxErrorText(std::string(name) + "=" + value, s);
        return false;
    }
    return true;
}

bool CameraWorker::Impl::SetRequiredEnum(const char* name, const char* value, std::string& err)
{
    const GX_STATUS s = GXSetEnumValueByString(device, name, value);
    if (s != GX_STATUS_SUCCESS) {
        err = GxErrorText(std::string(name) + "=" + value, s);
        return false;
    }
    return true;
}

bool CameraWorker::Impl::ConfigureAcquisition(const std::string& pixelFormat,
                                              const std::string& triggerSource,
                                              std::string& err)
{
    StopAcquisitionInternal();

    if (!SetOptionalEnum("TriggerSelector", "FrameStart", err)) {
        return false;
    }
    if (!SetRequiredEnum("TriggerMode", "Off", err)) {
        return false;
    }
    if (!SetOptionalEnum("AcquisitionMode", "Continuous", err)) {
        return false;
    }
    if (!SetOptionalEnum("ExposureAuto", "Off", err)) {
        return false;
    }
    if (!SetOptionalEnum("GainAuto", "Off", err)) {
        return false;
    }
    if (!SetRequiredEnum("PixelFormat", pixelFormat.c_str(), err)) {
        return false;
    }
    if (!SetRequiredEnum("TriggerSource", triggerSource.c_str(), err)) {
        return false;
    }
    if (!SetOptionalEnum("TriggerActivation", "RisingEdge", err)) {
        return false;
    }
    if (!SetRequiredEnum("TriggerMode", "On", err)) {
        return false;
    }

    GX_INT_VALUE payload{};
    GX_STATUS s = GXGetIntValue(device, "PayloadSize", &payload);
    if (s != GX_STATUS_SUCCESS) {
        err = GxErrorText("读取 PayloadSize", s);
        return false;
    }
    if (payload.nCurValue <= 0 || payload.nCurValue > (int64_t{1} << 31)) {
        err = "相机的 PayloadSize 异常 (" + std::to_string(payload.nCurValue) + ")";
        return false;
    }
    frameBuffer.resize(static_cast<size_t>(payload.nCurValue));

    s = GXSetCommandValue(device, "AcquisitionStart");
    if (s != GX_STATUS_SUCCESS) {
        err = GxErrorText("AcquisitionStart", s);
        StopAcquisitionInternal();
        return false;
    }
    activePixelFormat = pixelFormat;
    processErrorReported = false;
    return true;
}

void CameraWorker::Impl::StopAcquisitionInternal()
{
    if (device) {
        GXSetCommandValue(device, "AcquisitionStop"); // 失败忽略：可能本来就没在采集
    }
    frameBuffer.clear();
    activePixelFormat.clear();
    nextTriggerTick = 0;
    timedIntervalMs = 0;
}

void CameraWorker::Impl::CloseDeviceInternal()
{
    StopAcquisitionInternal();
    if (device) {
        GXCloseDevice(device);
        device = nullptr;
    }
}

void CameraWorker::Impl::ResetFrames()
{
    EnterCriticalSection(&frameCs);
    latestRaw.reset();
    latestProcessed.reset();
    ++rawSeq; // 通知 UI 刷新为占位画面
    ++procSeq;
    stats = AcquisitionStats{};
    fpsWindowFrames = 0;
    fpsWindowStart = 0;
    LeaveCriticalSection(&frameCs);
}

GrabResult CameraWorker::Impl::GrabFrame(uint32_t timeoutMs, GX_FRAME_DATA& frame, std::string& err)
{
    frame = GX_FRAME_DATA{};
    frame.pImgBuf = frameBuffer.data();
    const GX_STATUS s = GXGetImage(device, &frame, timeoutMs);
    if (s == GX_STATUS_SUCCESS) {
        if (frame.nStatus != GX_FRAME_STATUS_SUCCESS) {
            err = "接收到的图像帧不完整 (frame status=" + std::to_string(frame.nStatus) + ")";
            return GrabResult::Error;
        }
        if (frame.nImgSize <= 0 || static_cast<size_t>(frame.nImgSize) > frameBuffer.size()) {
            err = "接收到的图像帧大小异常 (" + std::to_string(frame.nImgSize) + " 字节)";
            return GrabResult::Error;
        }
        return GrabResult::Ok;
    }
    if (s == GX_STATUS_TIMEOUT) {
        return GrabResult::Timeout;
    }
    err = GxErrorText("GXGetImage", s);
    return GrabResult::Error;
}

bool CameraWorker::Impl::GrabAndPublish(uint32_t timeoutMs, std::string& err)
{
    GX_FRAME_DATA frame{};
    const GrabResult result = GrabFrame(timeoutMs, frame, err);
    if (result != GrabResult::Ok) {
        if (result == GrabResult::Timeout) {
            err = "等待图像超时（" + std::to_string(timeoutMs) + " ms）";
        }
        return false;
    }
    try {
        PublishFrame(frame);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

void CameraWorker::Impl::PublishFrame(GX_FRAME_DATA& frame)
{
    Image raw = ConvertToBgr(frame.pImgBuf, frame.nWidth, frame.nHeight, frame.nPixelFormat,
                             static_cast<size_t>(frame.nImgSize));
    auto rawPtr = std::make_shared<Image>(std::move(raw));

    ProcessResult processed;
    try {
        processed = ProcessFrame(*rawPtr);
    } catch (const std::exception& e) {
        if (!processErrorReported) {
            processErrorReported = true;
            PostError(L"图像处理接口 ProcessFrame 抛出异常：" + Utf8ToWide(e.what()));
        }
    } catch (...) {
        if (!processErrorReported) {
            processErrorReported = true;
            PostError(L"图像处理接口 ProcessFrame 抛出未知异常");
        }
    }
    const double mean = MeanBrightness(*rawPtr);

    // 自动保存：三种触发模式都会经过这里，设置保存目录后每帧落盘为 BMP。
    if (!saveDir.empty()) {
        try {
            SaveFrameToDisk(*rawPtr);
        } catch (const std::exception& e) {
            PostError(L"自动保存图像失败，已停止自动保存：" + Utf8ToWide(e.what()));
            saveDir.clear();
            NotifySaveDir();
        }
    }

    EnterCriticalSection(&frameCs);
    latestRaw = rawPtr;
    ++rawSeq;
    if (!processed.image.empty()) {
        latestProcessed = std::make_shared<Image>(std::move(processed.image));
        ++procSeq;
    } else if (latestProcessed) {
        latestProcessed.reset();
        ++procSeq;
    }
    ++stats.totalFrames;
    ++fpsWindowFrames;
    stats.width = frame.nWidth;
    stats.height = frame.nHeight;
    stats.meanBrightness = mean;
    stats.inferMs = processed.inferMs;
    stats.inferGpu = processed.usedGpu;
    const ULONGLONG now = GetTickCount64();
    if (fpsWindowStart == 0) {
        fpsWindowStart = now;
    }
    const ULONGLONG elapsed = now - fpsWindowStart;
    if (elapsed >= 500) {
        stats.fps = static_cast<double>(fpsWindowFrames) * 1000.0 / static_cast<double>(elapsed);
        fpsWindowFrames = 0;
        fpsWindowStart = now;
    }
    LeaveCriticalSection(&frameCs);
}

void CameraWorker::Impl::SaveFrameToDisk(const Image& frame)
{
    SYSTEMTIME st{};
    GetLocalTime(&st);
    char fileName[96]{};
    snprintf(fileName, sizeof(fileName), "%04u%02u%02u_%02u%02u%02u_%06u.bmp", st.wYear,
             st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, ++saveCounter);
    SaveBmp(frame, saveDir + "\\" + fileName); // 失败抛 std::runtime_error
    EnterCriticalSection(&frameCs);
    ++stats.savedFrames;
    LeaveCriticalSection(&frameCs);
}

void CameraWorker::Impl::NotifySaveDir()
{
    if (!hwnd) {
        return;
    }
    auto* heap = new std::wstring(Utf8ToWide(AnsiToUtf8(saveDir.c_str())));
    if (!PostMessageW(hwnd, WM_APP_SAVE_DIR, 0, reinterpret_cast<LPARAM>(heap))) {
        delete heap;
    }
}

void CameraWorker::Impl::FailAcquisition(const std::string& err)
{
    const wchar_t* prefix = L"采集失败：";
    if (stateFlag == ACQ_TIMED) {
        prefix = L"定时连续采集失败：";
    } else if (stateFlag == ACQ_EXTERNAL) {
        prefix = L"外触发连续采集失败：";
    } else if (stateFlag == ACQ_SINGLE_READY) {
        prefix = L"单次采集失败：";
    }
    PostError(std::wstring(prefix) + Utf8ToWide(err));
    StopAcquisitionInternal();
    SetState(ACQ_IDLE);
}

// ---------------------------------------------------------------------------
// CameraWorker 对外接口
// ---------------------------------------------------------------------------

CameraWorker::CameraWorker(HWND notifyWnd)
    : impl_(std::make_unique<Impl>())
{
    impl_->hwnd = notifyWnd;
    impl_->thread = std::thread([this] { impl_->Run(); });
}

CameraWorker::~CameraWorker()
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::Quit;
    {
        std::lock_guard<std::mutex> lock(impl_->queueMutex);
        impl_->queue.push_back(cmd);
    }
    SetEvent(impl_->cmdEvent);
    if (impl_->thread.joinable()) {
        impl_->thread.join();
    }
}

bool CameraWorker::Enumerate(std::vector<CameraBrief>& out, std::string& error)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::Enumerate;
    if (!impl_->SubmitSync(cmd, kSyncWaitMs)) {
        error = "设备线程未在限定时间内响应";
        return false;
    }
    if (!cmd->ok) {
        error = cmd->error;
        return false;
    }
    out = std::move(cmd->devices);
    return true;
}

bool CameraWorker::Open(const std::string& serial, FeatureInfo& exposureInfo,
                        FeatureInfo& gainInfo, FeatureInfo& delayInfo, std::string& error)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::Open;
    cmd->name = serial;
    if (!impl_->SubmitSync(cmd, kSyncWaitMs)) {
        error = "设备线程未在限定时间内响应";
        return false;
    }
    if (!cmd->ok) {
        error = cmd->error;
        return false;
    }
    exposureInfo = cmd->exposureInfo;
    gainInfo = cmd->gainInfo;
    delayInfo = cmd->delayInfo;
    return true;
}

bool CameraWorker::SetSaveDir(const std::string& dir, std::string& error)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::SetSaveDir;
    cmd->name = dir;
    if (!impl_->SubmitSync(cmd, kSyncWaitMs)) {
        error = "设备线程未在限定时间内响应";
        return false;
    }
    if (!cmd->ok) {
        error = cmd->error;
        return false;
    }
    return true;
}

bool CameraWorker::Close(std::string& error)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::Close;
    if (!impl_->SubmitSync(cmd, kSyncWaitMs + 2000)) {
        error = "设备线程未在限定时间内响应";
        return false;
    }
    if (!cmd->ok) {
        error = cmd->error;
        return false;
    }
    return true;
}

bool CameraWorker::SetFloat(const std::string& feature, double value, double& applied,
                            std::string& error)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::SetFloat;
    cmd->name = feature;
    cmd->value = value;
    if (!impl_->SubmitSync(cmd, kSyncWaitMs + 2000)) {
        error = "设备线程未在限定时间内响应";
        return false;
    }
    if (!cmd->ok) {
        error = cmd->error;
        return false;
    }
    applied = cmd->applied;
    return true;
}

void CameraWorker::SingleTrigger(const std::string& pixelFormat)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::Single;
    cmd->option = pixelFormat;
    {
        std::lock_guard<std::mutex> lock(impl_->queueMutex);
        impl_->queue.push_back(cmd);
    }
    SetEvent(impl_->cmdEvent);
}

bool CameraWorker::StartTimed(int intervalMs, const std::string& pixelFormat, std::string& error)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::StartTimed;
    cmd->intValue = intervalMs;
    cmd->option = pixelFormat;
    if (!impl_->SubmitSync(cmd, kSyncWaitMs)) {
        error = "设备线程未在限定时间内响应";
        return false;
    }
    if (!cmd->ok) {
        error = cmd->error;
        return false;
    }
    return true;
}

bool CameraWorker::StartExternal(const std::string& triggerSource, const std::string& pixelFormat,
                                 std::string& error)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::StartExternal;
    cmd->name = triggerSource;
    cmd->option = pixelFormat;
    if (!impl_->SubmitSync(cmd, kSyncWaitMs)) {
        error = "设备线程未在限定时间内响应";
        return false;
    }
    if (!cmd->ok) {
        error = cmd->error;
        return false;
    }
    return true;
}

bool CameraWorker::Stop(std::string& error)
{
    auto cmd = std::make_shared<Command>();
    cmd->type = Command::Type::Stop;
    if (!impl_->SubmitSync(cmd, kSyncWaitMs)) {
        error = "设备线程未在限定时间内响应";
        return false;
    }
    if (!cmd->ok) {
        error = cmd->error;
        return false;
    }
    return true;
}

void CameraWorker::Snapshot(std::shared_ptr<Image>& raw, uint64_t& rawSeq,
                            std::shared_ptr<Image>& processed, uint64_t& procSeq,
                            AcquisitionStats& stats)
{
    EnterCriticalSection(&impl_->frameCs);
    raw = impl_->latestRaw;
    rawSeq = impl_->rawSeq;
    processed = impl_->latestProcessed;
    procSeq = impl_->procSeq;
    stats = impl_->stats;
    LeaveCriticalSection(&impl_->frameCs);
}
