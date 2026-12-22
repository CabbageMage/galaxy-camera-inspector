// gui/device.h -- 银河相机设备封装：命令队列 + 采集工作线程。
// UI 线程只通过本类接口与相机交互，所有 Galaxy SDK 调用都在工作线程中执行。
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "frame.h"

// 工作线程 -> UI 线程的自定义消息
#define WM_APP_WORKER_ERROR (WM_APP + 1)   // lParam: std::wstring*（UI 线程 delete 并弹窗）
#define WM_APP_STATE_CHANGE (WM_APP + 2)   // wParam: 新的采集状态 (AcqState)
#define WM_APP_SAVE_DIR (WM_APP + 3)       // lParam: std::wstring*（新的保存目录，空 = 已停止保存）

struct CameraBrief
{
    std::string model;
    std::string serial;
    std::string ip;
};

struct FeatureInfo
{
    double min = 0.0;
    double max = 0.0;
    double inc = 0.0;
    double cur = 0.0;
    bool incValid = false;
    std::string unit;
};

struct AcquisitionStats
{
    uint64_t totalFrames = 0;
    uint64_t savedFrames = 0;   // 自动保存到磁盘的帧数
    double fps = 0.0;
    double meanBrightness = 0.0;
    double inferMs = 0.0;       // 最近一帧的推理（处理）耗时
    bool inferGpu = false;      // 最近一帧是否使用 GPU 推理
    int width = 0;
    int height = 0;
};

// 采集状态
enum AcqState : int
{
    ACQ_IDLE = 0,          // 未采集（相机可能已连接）
    ACQ_SINGLE_READY = 1,  // 软触发单次模式已启动采集，等待/已完成触发
    ACQ_TIMED = 2,         // 定时软触发连续采集
    ACQ_EXTERNAL = 3,      // 外触发连续采集
};

class CameraWorker
{
public:
    explicit CameraWorker(HWND notifyWnd);
    ~CameraWorker();

    CameraWorker(const CameraWorker&) = delete;
    CameraWorker& operator=(const CameraWorker&) = delete;

    // ---------- 同步命令（UI 线程调用；超时返回 false 并给出 error） ----------
    bool Enumerate(std::vector<CameraBrief>& out, std::string& error);
    bool Open(const std::string& serial, FeatureInfo& exposureInfo, FeatureInfo& gainInfo,
              FeatureInfo& delayInfo, std::string& error);
    bool Close(std::string& error);
    bool SetFloat(const std::string& feature, double value, double& applied, std::string& error);
    bool SetSaveDir(const std::string& dir, std::string& error); // 空串 = 停止自动保存

    // ---------- 异步 / 半异步命令 ----------
    void SingleTrigger(const std::string& pixelFormat);   // 异步：完成后自动发布帧
    bool StartTimed(int intervalMs, const std::string& pixelFormat, std::string& error);
    bool StartExternal(const std::string& triggerSource, const std::string& pixelFormat,
                       std::string& error);
    bool Stop(std::string& error);

    // ---------- 状态共享（UI 线程读取） ----------
    void Snapshot(std::shared_ptr<Image>& raw, uint64_t& rawSeq,
                  std::shared_ptr<Image>& processed, uint64_t& procSeq,
                  AcquisitionStats& stats);

private:
    struct Impl;
    struct Command;

    std::unique_ptr<Impl> impl_;
};
