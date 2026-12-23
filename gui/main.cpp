// gui/main.cpp -- 银河相机调试工具：Win32 GUI。
// 左侧参数/控制面板，右侧"原始图像"与"处理后图像"（检测框叠加）双预览区。
// 所有错误通过消息框提示，程序不会因相机/SDK 错误退出。
#define NOMINMAX
#include <windows.h>

#include <objbase.h>
#include <shobjidl.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <memory>
#include <string>
#include <vector>

#include "device.h"
#include "frame.h"
#include "process.h"
#include "util.h"

namespace {

enum ControlId : int
{
    ID_BTN_REFRESH = 100,
    ID_COMBO_DEV,
    ID_BTN_CONNECT,
    ID_EDIT_EXPOSURE,
    ID_BTN_APPLY_EXPOSURE,
    ID_LBL_EXPOSURE_RANGE,
    ID_EDIT_GAIN,
    ID_BTN_APPLY_GAIN,
    ID_LBL_GAIN_RANGE,
    ID_COMBO_PIXFMT,
    ID_BTN_SINGLE,
    ID_EDIT_INTERVAL,
    ID_BTN_TIMED,
    ID_COMBO_TRIGSRC,
    ID_BTN_EXT,
    ID_EDIT_DELAY,
    ID_BTN_APPLY_DELAY,
    ID_LBL_DELAY_RANGE,
    ID_BTN_CHOOSE_DIR,
    ID_BTN_STOP_SAVE,
    ID_LBL_SAVE_DIR,
    ID_LBL_STATS,
    ID_BTN_SAVE,
    ID_LBL_STATUS,
};

const int kPanelWidth = 330; // 左侧控制面板宽度
const UINT_PTR kTimerId = 1;
const UINT kTimerIntervalMs = 33;
const wchar_t* const kWindowClass = L"GalaxyCameraDebugGui";

HWND g_hwnd = nullptr;
CameraWorker* g_worker = nullptr;
HFONT g_font = nullptr;

bool g_connected = false;
int g_runState = ACQ_IDLE;
std::vector<CameraBrief> g_devices;
std::wstring g_saveDir;        // 自动保存目录（空 = 不自动保存）
bool g_delayAvailable = false; // 当前相机是否支持 TriggerDelay

RECT g_rawRect{};
RECT g_procRect{};

// 预览双缓冲
HDC g_memDC = nullptr;
HBITMAP g_memBmp = nullptr;
int g_memW = 0;
int g_memH = 0;

// UI 线程持有的最新帧引用（由 33ms 定时器从工作线程拉取）
std::shared_ptr<Image> g_viewRaw;
std::shared_ptr<Image> g_viewProc;
uint64_t g_rawSeq = 0;
uint64_t g_procSeq = 0;
std::wstring g_statsText;

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------

std::wstring FormatNumber(double v)
{
    wchar_t buf[64]{};
    swprintf(buf, 64, L"%.6g", v);
    return buf;
}

std::wstring RangeText(const FeatureInfo& info)
{
    if (info.max <= info.min) {
        return L"范围: -";
    }
    wchar_t buf[192]{};
    swprintf(buf, 192, L"范围: %.6g ~ %.6g", info.min, info.max);
    std::wstring text = buf;
    if (!info.unit.empty()) {
        text += L" " + Utf8ToWide(info.unit);
    }
    if (info.incValid && info.inc > 0.0) {
        swprintf(buf, 192, L"，步进 %.6g", info.inc);
        text += buf;
    }
    return text;
}

bool ReadEditDouble(int id, double& out)
{
    wchar_t buf[64]{};
    GetDlgItemTextW(g_hwnd, id, buf, 64);
    wchar_t* end = nullptr;
    const double value = wcstod(buf, &end);
    if (end == buf) {
        return false;
    }
    while (*end == L' ' || *end == L'\t') {
        ++end;
    }
    if (*end != L'\0' || !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

std::string GetComboTextA(int id)
{
    wchar_t buf[128]{};
    GetDlgItemTextW(g_hwnd, id, buf, 128);
    return WideToUtf8(buf);
}

void SetStatus(const std::wstring& text)
{
    SetDlgItemTextW(g_hwnd, ID_LBL_STATUS, text.c_str());
}

void ShowError(const std::wstring& text)
{
    SetDlgItemTextW(g_hwnd, ID_LBL_STATUS, text.c_str());
    MessageBoxW(g_hwnd, text.c_str(), L"相机错误", MB_OK | MB_ICONERROR);
}

void UpdateSaveDirLabel()
{
    SetDlgItemTextW(g_hwnd, ID_LBL_SAVE_DIR,
                    g_saveDir.empty() ? L"未设置（不自动保存）" : g_saveDir.c_str());
}

bool PickFolder(HWND owner, std::wstring& outPath)
{
    IFileOpenDialog* dialog = nullptr;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_IFileOpenDialog,
                                reinterpret_cast<void**>(&dialog))) ||
        !dialog) {
        return false;
    }
    bool ok = false;
    DWORD options = 0;
    if (SUCCEEDED(dialog->GetOptions(&options)) &&
        SUCCEEDED(dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM))) {
        dialog->SetTitle(L"选择图像保存文件夹");
        IShellItem* item = nullptr;
        if (SUCCEEDED(dialog->Show(owner)) && SUCCEEDED(dialog->GetResult(&item)) && item) {
            PWSTR path = nullptr;
            if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path) {
                outPath = path;
                CoTaskMemFree(path);
                ok = true;
            }
            item->Release();
        }
    }
    dialog->Release();
    return ok;
}

// ---------------------------------------------------------------------------
// 界面状态
// ---------------------------------------------------------------------------

void UpdateControls()
{
    const bool conn = g_connected;
    const bool timedRun = (g_runState == ACQ_TIMED);
    const bool extRun = (g_runState == ACQ_EXTERNAL);
    const bool contRun = timedRun || extRun;

    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_REFRESH), !conn);
    EnableWindow(GetDlgItem(g_hwnd, ID_COMBO_DEV), !conn);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_CONNECT), TRUE);
    EnableWindow(GetDlgItem(g_hwnd, ID_EDIT_EXPOSURE), conn);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_APPLY_EXPOSURE), conn);
    EnableWindow(GetDlgItem(g_hwnd, ID_EDIT_GAIN), conn);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_APPLY_GAIN), conn);
    EnableWindow(GetDlgItem(g_hwnd, ID_COMBO_PIXFMT), conn && !contRun);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_SINGLE), conn && !contRun);
    EnableWindow(GetDlgItem(g_hwnd, ID_EDIT_INTERVAL), conn && !contRun);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_TIMED), conn);
    EnableWindow(GetDlgItem(g_hwnd, ID_COMBO_TRIGSRC), conn && !contRun);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_EXT), conn);
    EnableWindow(GetDlgItem(g_hwnd, ID_EDIT_DELAY), conn && g_delayAvailable);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_APPLY_DELAY), conn && g_delayAvailable);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_CHOOSE_DIR), TRUE);
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_STOP_SAVE), !g_saveDir.empty());
    EnableWindow(GetDlgItem(g_hwnd, ID_BTN_SAVE), TRUE);

    SetDlgItemTextW(g_hwnd, ID_BTN_CONNECT, conn ? L"断开" : L"连接");
    SetDlgItemTextW(g_hwnd, ID_BTN_TIMED, timedRun ? L"停止采集" : L"开始采集");
    SetDlgItemTextW(g_hwnd, ID_BTN_EXT, extRun ? L"停止采集" : L"开始采集");
}

// ---------------------------------------------------------------------------
// 控件创建与布局
// ---------------------------------------------------------------------------

HWND MakeCtl(const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int h,
             int id)
{
    HWND ctl = CreateWindowExW(0, cls, text, style | WS_CHILD | WS_VISIBLE, x, y, w, h, g_hwnd,
                               reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                               GetModuleHandleW(nullptr), nullptr);
    if (ctl && g_font) {
        SendMessageW(ctl, WM_SETFONT, reinterpret_cast<WPARAM>(g_font), TRUE);
    }
    return ctl;
}

void CreateControls()
{
    MakeCtl(L"BUTTON", L"刷新设备", BS_PUSHBUTTON | WS_TABSTOP, 10, 10, 76, 26, ID_BTN_REFRESH);
    MakeCtl(L"BUTTON", L"连接", BS_PUSHBUTTON | WS_TABSTOP, 92, 10, 76, 26, ID_BTN_CONNECT);
    MakeCtl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 10, 42, 310, 240,
            ID_COMBO_DEV);

    MakeCtl(L"BUTTON", L"曝光 / 增益", BS_GROUPBOX, 8, 76, 314, 148, 0);
    MakeCtl(L"STATIC", L"曝光时间(µs)", SS_LEFT, 18, 100, 86, 20, 0);
    MakeCtl(L"EDIT", L"", ES_LEFT | ES_AUTOHSCROLL | WS_BORDER | WS_TABSTOP, 108, 98, 84, 24,
            ID_EDIT_EXPOSURE);
    MakeCtl(L"BUTTON", L"应用", BS_PUSHBUTTON | WS_TABSTOP, 198, 97, 52, 26, ID_BTN_APPLY_EXPOSURE);
    MakeCtl(L"STATIC", L"范围: -", SS_LEFT, 18, 126, 294, 18, ID_LBL_EXPOSURE_RANGE);
    MakeCtl(L"STATIC", L"增益(dB)", SS_LEFT, 18, 152, 86, 20, 0);
    MakeCtl(L"EDIT", L"", ES_LEFT | ES_AUTOHSCROLL | WS_BORDER | WS_TABSTOP, 108, 150, 84, 24,
            ID_EDIT_GAIN);
    MakeCtl(L"BUTTON", L"应用", BS_PUSHBUTTON | WS_TABSTOP, 198, 149, 52, 26, ID_BTN_APPLY_GAIN);
    MakeCtl(L"STATIC", L"范围: -", SS_LEFT, 18, 178, 294, 18, ID_LBL_GAIN_RANGE);

    MakeCtl(L"BUTTON", L"像素格式与触发", BS_GROUPBOX, 8, 232, 314, 212, 0);
    MakeCtl(L"STATIC", L"像素格式", SS_LEFT, 18, 256, 84, 20, 0);
    MakeCtl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 108, 254, 120, 240,
            ID_COMBO_PIXFMT);
    MakeCtl(L"BUTTON", L"软触发采集一次", BS_PUSHBUTTON | WS_TABSTOP, 18, 288, 140, 28,
            ID_BTN_SINGLE);
    MakeCtl(L"STATIC", L"间隔(ms)", SS_LEFT, 18, 326, 84, 20, 0);
    MakeCtl(L"EDIT", L"100", ES_LEFT | ES_AUTOHSCROLL | ES_NUMBER | WS_BORDER | WS_TABSTOP, 108,
            322, 60, 24, ID_EDIT_INTERVAL);
    MakeCtl(L"BUTTON", L"开始采集", BS_PUSHBUTTON | WS_TABSTOP, 200, 320, 96, 28, ID_BTN_TIMED);
    MakeCtl(L"STATIC", L"触发源", SS_LEFT, 18, 362, 84, 20, 0);
    MakeCtl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 108, 358, 80, 150,
            ID_COMBO_TRIGSRC);
    MakeCtl(L"BUTTON", L"开始采集", BS_PUSHBUTTON | WS_TABSTOP, 200, 356, 96, 28, ID_BTN_EXT);
    MakeCtl(L"STATIC", L"触发延迟", SS_LEFT, 18, 392, 84, 20, 0);
    MakeCtl(L"EDIT", L"", ES_LEFT | ES_AUTOHSCROLL | WS_BORDER | WS_TABSTOP, 108, 390, 84, 24,
            ID_EDIT_DELAY);
    MakeCtl(L"BUTTON", L"应用", BS_PUSHBUTTON | WS_TABSTOP, 198, 389, 52, 26, ID_BTN_APPLY_DELAY);
    MakeCtl(L"STATIC", L"范围: -", SS_LEFT, 18, 420, 294, 18, ID_LBL_DELAY_RANGE);

    MakeCtl(L"BUTTON", L"图像保存", BS_GROUPBOX, 8, 452, 314, 80, 0);
    MakeCtl(L"BUTTON", L"选择保存文件夹…", BS_PUSHBUTTON | WS_TABSTOP, 18, 474, 120, 28,
            ID_BTN_CHOOSE_DIR);
    MakeCtl(L"BUTTON", L"停止保存", BS_PUSHBUTTON | WS_TABSTOP, 146, 474, 84, 28,
            ID_BTN_STOP_SAVE);
    MakeCtl(L"STATIC", L"未设置（不自动保存）", SS_LEFT | SS_PATHELLIPSIS, 18, 508, 294, 20,
            ID_LBL_SAVE_DIR);

    MakeCtl(L"BUTTON", L"状态", BS_GROUPBOX, 8, 540, 314, 104, 0);
    MakeCtl(L"STATIC", L"帧数: 0    FPS: 0.0", SS_LEFT, 18, 562, 294, 74, ID_LBL_STATS);

    MakeCtl(L"BUTTON", L"保存当前帧 BMP", BS_PUSHBUTTON | WS_TABSTOP, 10, 652, 150, 28,
            ID_BTN_SAVE);
    MakeCtl(L"STATIC", L"就绪", SS_LEFT, 10, 688, 310, 20, ID_LBL_STATUS);

    const wchar_t* formats[] = { L"Mono8", L"BayerRG8", L"BayerGR8", L"BayerGB8", L"BayerBG8",
                                 L"RGB8", L"BGR8" };
    HWND pix = GetDlgItem(g_hwnd, ID_COMBO_PIXFMT);
    for (const wchar_t* f : formats) {
        SendMessageW(pix, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(f));
    }
    SendMessageW(pix, CB_SETCURSEL, 1, 0); // 默认 BayerRG8（与 camera.cpp 当前设置一致）

    HWND src = GetDlgItem(g_hwnd, ID_COMBO_TRIGSRC);
    SendMessageW(src, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Line1"));
    SendMessageW(src, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Line2"));
    SendMessageW(src, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Line3"));
    SendMessageW(src, CB_SETCURSEL, 0, 0);

    SetDlgItemTextW(g_hwnd, ID_EDIT_EXPOSURE, L"2000");
    SetDlgItemTextW(g_hwnd, ID_EDIT_GAIN, L"0");
    SetDlgItemTextW(g_hwnd, ID_EDIT_DELAY, L"0");
}

void UpdatePreviewRects()
{
    RECT rc{};
    GetClientRect(g_hwnd, &rc);
    const int left = kPanelWidth + 6;
    const int top = 10;
    const int right = rc.right - 10;
    const int bottom = rc.bottom - 10;
    const int gap = 8;
    const int half = (right - left - gap) / 2;
    g_rawRect = RECT{ left, top, left + half, bottom };
    g_procRect = RECT{ left + half + gap, top, right, bottom };
}

// ---------------------------------------------------------------------------
// 预览绘制
// ---------------------------------------------------------------------------

void EnsureBackbuffer(HDC refDc, const RECT& rc)
{
    if (g_memDC && g_memW == rc.right && g_memH == rc.bottom) {
        return;
    }
    if (g_memDC) {
        DeleteDC(g_memDC);
        g_memDC = nullptr;
    }
    if (g_memBmp) {
        DeleteObject(g_memBmp);
        g_memBmp = nullptr;
    }
    g_memDC = CreateCompatibleDC(refDc);
    g_memBmp = CreateCompatibleBitmap(refDc, rc.right > 0 ? rc.right : 1,
                                      rc.bottom > 0 ? rc.bottom : 1);
    SelectObject(g_memDC, g_memBmp);
    g_memW = rc.right;
    g_memH = rc.bottom;
}

void PaintPanel(HDC dc, const RECT& area, const std::shared_ptr<Image>& img,
                const wchar_t* caption, const wchar_t* placeholder)
{
    if (area.right - area.left < 8 || area.bottom - area.top < 8) {
        return;
    }

    HBRUSH bg = CreateSolidBrush(RGB(32, 32, 32));
    FillRect(dc, &area, bg);
    DeleteObject(bg);

    HPEN pen = CreatePen(PS_SOLID, 1, RGB(100, 100, 100));
    HGDIOBJ oldPen = SelectObject(dc, pen);
    HGDIOBJ oldBrush = SelectObject(dc, GetStockObject(NULL_BRUSH));
    Rectangle(dc, area.left, area.top, area.right, area.bottom);
    SelectObject(dc, oldBrush);
    SelectObject(dc, oldPen);
    DeleteObject(pen);

    const int oldMode = SetBkMode(dc, TRANSPARENT);
    HGDIOBJ oldFont = SelectObject(dc, g_font);
    SetTextColor(dc, RGB(220, 220, 220));
    RECT cap = area;
    cap.left += 8;
    cap.top += 4;
    cap.bottom = cap.top + 22;
    DrawTextW(dc, caption, -1, &cap, DT_LEFT | DT_TOP | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);

    RECT ir = area;
    ir.left += 4;
    ir.top += 28;
    ir.right -= 4;
    ir.bottom -= 4;

    if (img && !img->empty() && ir.right > ir.left && ir.bottom > ir.top) {
        const int iw = img->width;
        const int ih = img->height;
        const int aw = ir.right - ir.left;
        const int ah = ir.bottom - ir.top;
        const double scale =
            std::min(static_cast<double>(aw) / iw, static_cast<double>(ah) / ih);
        int dw = static_cast<int>(iw * scale);
        int dh = static_cast<int>(ih * scale);
        if (dw < 1) {
            dw = 1;
        }
        if (dh < 1) {
            dh = 1;
        }
        const int dx = ir.left + (aw - dw) / 2;
        const int dy = ir.top + (ah - dh) / 2;

        BITMAPINFO bmi{};
        bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bmi.bmiHeader.biWidth = iw;
        bmi.bmiHeader.biHeight = -ih; // 自上而下
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 24;
        bmi.bmiHeader.biCompression = BI_RGB;

        SetStretchBltMode(dc, COLORONCOLOR);
        StretchDIBits(dc, dx, dy, dw, dh, 0, 0, iw, ih, img->data.data(), &bmi, DIB_RGB_COLORS,
                      SRCCOPY);
    } else if (ir.right > ir.left && ir.bottom > ir.top) {
        SetTextColor(dc, RGB(150, 150, 150));
        RECT tr = ir;
        DrawTextW(dc, placeholder, -1, &tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    }

    SelectObject(dc, oldFont);
    SetBkMode(dc, oldMode);
}

// ---------------------------------------------------------------------------
// 定时刷新
// ---------------------------------------------------------------------------

void OnTimer()
{
    if (!g_worker) {
        return;
    }
    std::shared_ptr<Image> raw;
    std::shared_ptr<Image> proc;
    uint64_t rs = 0;
    uint64_t ps = 0;
    AcquisitionStats stats;
    g_worker->Snapshot(raw, rs, proc, ps, stats);

    bool repaint = false;
    if (rs != g_rawSeq) {
        g_rawSeq = rs;
        g_viewRaw = raw;
        repaint = true;
    }
    if (ps != g_procSeq) {
        g_procSeq = ps;
        g_viewProc = proc;
        repaint = true;
    }
    if (repaint) {
        InvalidateRect(g_hwnd, &g_rawRect, FALSE);
        InvalidateRect(g_hwnd, &g_procRect, FALSE);
    }

    wchar_t buf[384]{};
    if (stats.totalFrames > 0) {
        swprintf(buf, 384, L"帧数: %llu    FPS: %.1f\n分辨率: %d x %d    平均亮度: %.1f",
                 static_cast<unsigned long long>(stats.totalFrames), stats.fps, stats.width,
                 stats.height, stats.meanBrightness);
        swprintf(buf + wcslen(buf), 384 - wcslen(buf), L"\n推理: %.1f ms  ", stats.inferMs);
        wcscat(buf, stats.inferGpu ? L"(GPU)" : L"(CPU)");
        if (stats.savedFrames > 0) {
            swprintf(buf + wcslen(buf), 384 - wcslen(buf), L"\n已保存: %llu 帧",
                     static_cast<unsigned long long>(stats.savedFrames));
        }
    } else {
        wcscpy(buf, L"帧数: 0    FPS: 0.0");
    }
    if (g_statsText != buf) {
        g_statsText = buf;
        SetDlgItemTextW(g_hwnd, ID_LBL_STATS, buf);
    }
}

// ---------------------------------------------------------------------------
// 按钮逻辑
// ---------------------------------------------------------------------------

void OnRefreshDevices()
{
    if (!g_worker) {
        return;
    }
    HCURSOR oldCursor = SetCursor(LoadCursorW(nullptr, IDC_WAIT));
    std::vector<CameraBrief> devices;
    std::string err;
    const bool ok = g_worker->Enumerate(devices, err);
    SetCursor(oldCursor);
    if (!ok) {
        ShowError(L"枚举相机失败：" + Utf8ToWide(err));
        return;
    }

    g_devices = std::move(devices);
    HWND combo = GetDlgItem(g_hwnd, ID_COMBO_DEV);
    SendMessageW(combo, CB_RESETCONTENT, 0, 0);
    for (const auto& d : g_devices) {
        std::wstring text = Utf8ToWide(d.model) + L"  SN=" + Utf8ToWide(d.serial);
        if (!d.ip.empty()) {
            text += L"  IP=" + Utf8ToWide(d.ip);
        }
        SendMessageW(combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(text.c_str()));
    }
    if (!g_devices.empty()) {
        SendMessageW(combo, CB_SETCURSEL, 0, 0);
        SetStatus(L"发现 " + std::to_wstring(g_devices.size()) + L" 台 GigE 相机");
    } else {
        SetStatus(L"未发现 GigE 相机");
        MessageBoxW(g_hwnd, L"未发现 GigE 相机。\n请检查相机供电、网线连接与网段配置后重试。",
                    L"提示", MB_OK | MB_ICONINFORMATION);
    }
}

void OnConnectToggle()
{
    if (!g_worker) {
        return;
    }
    if (g_connected) {
        std::string err;
        const bool ok = g_worker->Close(err);
        g_connected = false;
        g_runState = ACQ_IDLE;
        g_delayAvailable = false;
        SetDlgItemTextW(g_hwnd, ID_LBL_DELAY_RANGE, L"范围: -");
        UpdateControls();
        if (!ok) {
            ShowError(L"断开相机时出错：" + Utf8ToWide(err));
        } else {
            SetStatus(L"已断开");
        }
        return;
    }

    const int sel = static_cast<int>(SendDlgItemMessageW(g_hwnd, ID_COMBO_DEV, CB_GETCURSEL, 0, 0));
    if (sel < 0 || sel >= static_cast<int>(g_devices.size())) {
        ShowError(L"请先点击“刷新设备”并在下拉框中选择一台相机");
        return;
    }

    FeatureInfo exposureInfo;
    FeatureInfo gainInfo;
    FeatureInfo delayInfo;
    std::string err;
    if (!g_worker->Open(g_devices[sel].serial, exposureInfo, gainInfo, delayInfo, err)) {
        ShowError(L"打开相机失败：" + Utf8ToWide(err));
        return;
    }
    g_connected = true;
    g_runState = ACQ_IDLE;
    if (exposureInfo.max > exposureInfo.min) {
        SetDlgItemTextW(g_hwnd, ID_EDIT_EXPOSURE, FormatNumber(exposureInfo.cur).c_str());
        SetDlgItemTextW(g_hwnd, ID_LBL_EXPOSURE_RANGE, RangeText(exposureInfo).c_str());
    }
    if (gainInfo.max > gainInfo.min) {
        SetDlgItemTextW(g_hwnd, ID_EDIT_GAIN, FormatNumber(gainInfo.cur).c_str());
        SetDlgItemTextW(g_hwnd, ID_LBL_GAIN_RANGE, RangeText(gainInfo).c_str());
    }
    if (delayInfo.max > delayInfo.min) {
        g_delayAvailable = true;
        SetDlgItemTextW(g_hwnd, ID_EDIT_DELAY, FormatNumber(delayInfo.cur).c_str());
        SetDlgItemTextW(g_hwnd, ID_LBL_DELAY_RANGE, RangeText(delayInfo).c_str());
    } else {
        g_delayAvailable = false;
        SetDlgItemTextW(g_hwnd, ID_LBL_DELAY_RANGE, L"范围: -（该相机无 TriggerDelay 特征）");
    }
    SetStatus(L"已连接 SN=" + Utf8ToWide(g_devices[sel].serial));
    UpdateControls();
}

void OnChooseDir()
{
    if (!g_worker) {
        return;
    }
    std::wstring folder;
    if (!PickFolder(g_hwnd, folder)) {
        return; // 用户取消
    }
    std::string err;
    if (!g_worker->SetSaveDir(WideToAnsi(folder), err)) {
        ShowError(L"设置保存文件夹失败：" + Utf8ToWide(err));
        return;
    }
    g_saveDir = folder;
    UpdateSaveDirLabel();
    UpdateControls();
    SetStatus(L"自动保存已开启：" + folder);
}

void OnStopSave()
{
    if (!g_worker) {
        return;
    }
    std::string err;
    if (!g_worker->SetSaveDir("", err)) {
        ShowError(L"停止自动保存失败：" + Utf8ToWide(err));
        return;
    }
    g_saveDir.clear();
    UpdateSaveDirLabel();
    UpdateControls();
    SetStatus(L"已停止自动保存");
}

void OnApplyFloat(int editId, const char* feature, const wchar_t* label)
{
    if (!g_worker || !g_connected) {
        return;
    }
    double value = 0.0;
    if (!ReadEditDouble(editId, value)) {
        ShowError(std::wstring(label) + L"：请输入有效的数值");
        return;
    }
    double applied = 0.0;
    std::string err;
    if (!g_worker->SetFloat(feature, value, applied, err)) {
        ShowError(std::wstring(L"设置") + label + L"失败：" + Utf8ToWide(err));
        return;
    }
    const std::wstring text = FormatNumber(applied);
    SetDlgItemTextW(g_hwnd, editId, text.c_str());
    SetStatus(std::wstring(label) + L" 已设为 " + text);
}

void OnSingleTrigger()
{
    if (!g_worker || !g_connected) {
        return;
    }
    g_worker->SingleTrigger(GetComboTextA(ID_COMBO_PIXFMT));
    SetStatus(L"已发送软触发，等待图像…");
}

void StopAcquisition()
{
    if (!g_worker) {
        return;
    }
    std::string err;
    if (!g_worker->Stop(err)) {
        ShowError(L"停止采集失败：" + Utf8ToWide(err));
        return;
    }
    SetStatus(L"已停止采集");
}

void OnTimedToggle()
{
    if (!g_worker || !g_connected) {
        return;
    }
    if (g_runState == ACQ_TIMED) {
        StopAcquisition();
        return;
    }
    wchar_t buf[32]{};
    GetDlgItemTextW(g_hwnd, ID_EDIT_INTERVAL, buf, 32);
    wchar_t* end = nullptr;
    const long interval = wcstol(buf, &end, 10);
    while (*end == L' ' || *end == L'\t') {
        ++end;
    }
    if (end == buf || *end != L'\0' || interval < 1 || interval > 3600000) {
        ShowError(L"定时触发间隔：请输入 1 ~ 3600000 之间的整数（毫秒）");
        return;
    }
    std::string err;
    if (!g_worker->StartTimed(static_cast<int>(interval), GetComboTextA(ID_COMBO_PIXFMT), err)) {
        ShowError(L"启动定时连续采集失败：" + Utf8ToWide(err));
        return;
    }
    SetStatus(L"定时连续采集中…（间隔 " + std::to_wstring(interval) + L" ms）");
}

void OnExtToggle()
{
    if (!g_worker || !g_connected) {
        return;
    }
    if (g_runState == ACQ_EXTERNAL) {
        StopAcquisition();
        return;
    }
    const std::string source = GetComboTextA(ID_COMBO_TRIGSRC);
    std::string err;
    if (!g_worker->StartExternal(source, GetComboTextA(ID_COMBO_PIXFMT), err)) {
        ShowError(L"启动外触发连续采集失败：" + Utf8ToWide(err));
        return;
    }
    SetStatus(L"等待外部触发（" + Utf8ToWide(source) + L" 上升沿）…");
}

void OnSaveFrame()
{
    if (!g_worker) {
        return;
    }
    std::shared_ptr<Image> raw;
    std::shared_ptr<Image> proc;
    uint64_t rs = 0;
    uint64_t ps = 0;
    AcquisitionStats stats;
    g_worker->Snapshot(raw, rs, proc, ps, stats);
    if (!raw || raw->empty()) {
        ShowError(L"当前没有可保存的图像，请先采集一帧");
        return;
    }
    const std::string path = ExeDirectory() + "\\capture.bmp";
    try {
        SaveBmp(*raw, path);
        SetStatus(L"已保存: " + Utf8ToWide(path));
    } catch (const std::exception& e) {
        ShowError(L"保存 BMP 失败：" + Utf8ToWide(e.what()));
    }
}

// ---------------------------------------------------------------------------
// 窗口过程
// ---------------------------------------------------------------------------

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    switch (msg) {
        case WM_CREATE:
            g_hwnd = hwnd;
            CreateControls();
            UpdatePreviewRects();
            UpdateControls();
            return 0;

        case WM_SIZE:
            UpdatePreviewRects();
            // 同步重绘主窗口及全部子控件：只失效主窗口会导致缩放/移动后
            // 子控件区域残留旧画面（重影）。
            RedrawWindow(hwnd, nullptr, nullptr,
                         RDW_ERASE | RDW_INVALIDATE | RDW_ALLCHILDREN | RDW_UPDATENOW);
            return 0;

        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lParam);
            mmi->ptMinTrackSize.x = 1000;
            mmi->ptMinTrackSize.y = 760;
            return 0;
        }

        case WM_CTLCOLORSTATIC:
        case WM_CTLCOLORBTN:
            // 静态文本/分组框/按钮统一用窗口底色作背景，控件重绘时自行擦除背景。
            SetBkColor(reinterpret_cast<HDC>(wParam), GetSysColor(COLOR_BTNFACE));
            return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_BTNFACE));

        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC dc = BeginPaint(hwnd, &ps);
            RECT rc{};
            GetClientRect(hwnd, &rc);
            EnsureBackbuffer(dc, rc);
            if (g_memDC) {
                // 只绘制右侧两块预览区（区域内没有子控件），左侧背景由系统背景刷
                // 与子控件自行绘制，避免父窗口的绘制覆盖子控件造成重影。
                PaintPanel(g_memDC, g_rawRect, g_viewRaw, L"原始图像",
                           L"尚无图像：连接相机后点击“软触发采集一次”");
                PaintPanel(g_memDC, g_procRect, g_viewProc, L"处理后图像",
                           L"尚无处理结果：采集后在此显示检测框");
                const RECT panels[2] = { g_rawRect, g_procRect };
                for (const RECT& r : panels) {
                    const int w = r.right - r.left;
                    const int h = r.bottom - r.top;
                    if (w > 0 && h > 0) {
                        BitBlt(dc, r.left, r.top, w, h, g_memDC, r.left, r.top, SRCCOPY);
                    }
                }
            }
            EndPaint(hwnd, &ps);
            return 0;
        }

        case WM_TIMER:
            if (wParam == kTimerId) {
                OnTimer();
            }
            return 0;

        case WM_COMMAND: {
            const int id = LOWORD(wParam);
            const int notify = HIWORD(wParam);
            if (notify == BN_CLICKED) {
                switch (id) {
                    case ID_BTN_REFRESH:        OnRefreshDevices(); return 0;
                    case ID_BTN_CONNECT:        OnConnectToggle(); return 0;
                    case ID_BTN_APPLY_EXPOSURE: OnApplyFloat(ID_EDIT_EXPOSURE, "ExposureTime", L"曝光时间"); return 0;
                    case ID_BTN_APPLY_GAIN:     OnApplyFloat(ID_EDIT_GAIN, "Gain", L"增益"); return 0;
                    case ID_BTN_SINGLE:         OnSingleTrigger(); return 0;
                    case ID_BTN_TIMED:          OnTimedToggle(); return 0;
                    case ID_BTN_EXT:            OnExtToggle(); return 0;
                    case ID_BTN_APPLY_DELAY:    OnApplyFloat(ID_EDIT_DELAY, "TriggerDelay", L"触发延迟"); return 0;
                    case ID_BTN_CHOOSE_DIR:     OnChooseDir(); return 0;
                    case ID_BTN_STOP_SAVE:      OnStopSave(); return 0;
                    case ID_BTN_SAVE:           OnSaveFrame(); return 0;
                    default: break;
                }
            }
            return 0;
        }

        case WM_APP_WORKER_ERROR: {
            auto* text = reinterpret_cast<std::wstring*>(lParam);
            if (text) {
                const std::wstring message = *text;
                delete text;
                ShowError(message);
            }
            return 0;
        }

        case WM_APP_STATE_CHANGE:
            g_runState = static_cast<int>(wParam);
            UpdateControls();
            return 0;

        case WM_APP_SAVE_DIR: {
            auto* text = reinterpret_cast<std::wstring*>(lParam);
            if (text) {
                g_saveDir = *text;
                delete text;
                UpdateSaveDirLabel();
                UpdateControls();
            }
            return 0;
        }

        case WM_DESTROY:
            KillTimer(hwnd, kTimerId);
            if (g_memDC) {
                DeleteDC(g_memDC);
                g_memDC = nullptr;
            }
            if (g_memBmp) {
                DeleteObject(g_memBmp);
                g_memBmp = nullptr;
            }
            PostQuitMessage(0);
            return 0;

        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

// 便携分发自举：发布包 exe 旁带 GenTL\GxGVTL.cti 时，把 GenICam 环境变量指向包内，
// 再重启自身使变量生效。GxIAPI.dll 在进程加载期（早于本函数）就会读取
// GENICAM_GENTL64_PATH，因此只能在子进程启动前用环境块传入。
// 返回 true 表示已启动子进程，当前进程直接退出。
// 开发目录（无 GenTL 子目录）不触发，行为与之前完全一致。
bool PortableBootstrap()
{
    wchar_t exePath[MAX_PATH]{};
    if (GetModuleFileNameW(nullptr, exePath, MAX_PATH) == 0) {
        return false;
    }
    wchar_t* slash = wcsrchr(exePath, L'\\');
    if (!slash) {
        return false;
    }
    *slash = L'\0';
    const std::wstring dir(exePath);
    const std::wstring gentlDir = dir + L"\\GenTL";
    if (GetFileAttributesW((gentlDir + L"\\GxGVTL.cti").c_str()) == INVALID_FILE_ATTRIBUTES) {
        return false; // 非便携包布局
    }
    const std::wstring cacheDir = dir + L"\\xml_cache";
    auto envIs = [](const wchar_t* name, const std::wstring& value) {
        wchar_t buf[MAX_PATH * 4]{};
        const DWORD n = GetEnvironmentVariableW(name, buf, MAX_PATH * 4);
        return n == value.size() && _wcsicmp(buf, value.c_str()) == 0;
    };
    if (envIs(L"GENICAM_GENTL64_PATH", gentlDir) && envIs(L"GENICAM_CACHE_V3_0", cacheDir) &&
        envIs(L"GALAXY_GENICAM_CACHE", cacheDir)) {
        return false; // 环境已就绪（自举后的子进程）
    }
    SetEnvironmentVariableW(L"GENICAM_GENTL64_PATH", gentlDir.c_str());
    SetEnvironmentVariableW(L"GENICAM_CACHE_V3_0", cacheDir.c_str());
    SetEnvironmentVariableW(L"GALAXY_GENICAM_CACHE", cacheDir.c_str());
    CreateDirectoryW(cacheDir.c_str(), nullptr); // XML 缓存目录（忽略已存在）

    std::wstring cmd = GetCommandLineW();
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si,
                        &pi)) {
        return false; // 重启失败：继续用现有环境运行，不阻塞
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR, int nCmdShow)
{
    if (PortableBootstrap()) {
        return 0; // 已用便携环境重启自身，当前进程退出
    }
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED); // 文件夹选择对话框需要 COM

    g_font = CreateFontW(-13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                         OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                         DEFAULT_PITCH | FF_DONTCARE, L"Microsoft YaHei UI");

    WNDCLASSW wc{};
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = GetSysColorBrush(COLOR_BTNFACE);
    wc.lpszClassName = kWindowClass;
    RegisterClassW(&wc);

    // 注意：不要加 WS_CLIPCHILDREN。分组框(GroupBox)不绘制自己的内部背景，
    // 若父窗口裁剪掉子窗口区域，缩放/移动后分组框内部会残留旧画面（重影）。
    // 去掉该样式后父窗口背景擦除会覆盖整个客户区，RDW_ALLCHILDREN 再让子控件整体重绘。
    HWND hwnd = CreateWindowExW(0, kWindowClass, L"银河相机调试工具",
                                WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                1260, 830, nullptr, nullptr, hInstance, nullptr);
    if (!hwnd) {
        MessageBoxW(nullptr, L"创建主窗口失败", L"错误", MB_OK | MB_ICONERROR);
        return 1;
    }

    g_worker = new CameraWorker(hwnd);
    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);
    SetTimer(hwnd, kTimerId, kTimerIntervalMs, nullptr);

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    delete g_worker;
    g_worker = nullptr;
    if (g_font) {
        DeleteObject(g_font);
        g_font = nullptr;
    }
    CoUninitialize();
    return static_cast<int>(msg.wParam);
}
