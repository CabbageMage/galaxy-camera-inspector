// gui/util.h -- 字符串编码转换小工具（ANSI/UTF-8/UTF-16）。
// 约定：程序内部错误信息统一用 UTF-8 std::string；界面文本统一用 UTF-16 std::wstring；
// Galaxy SDK 返回的 char* 错误详情按系统 ANSI 代码页处理。
#pragma once

#include <windows.h>

#include <string>

// 系统 ANSI（GBK）-> UTF-8
inline std::string AnsiToUtf8(const char* text)
{
    if (!text || !*text) {
        return {};
    }
    const int wlen = MultiByteToWideChar(CP_ACP, 0, text, -1, nullptr, 0);
    if (wlen <= 0) {
        return {};
    }
    std::wstring wide(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_ACP, 0, text, -1, wide.data(), wlen);
    if (!wide.empty() && wide.back() == L'\0') {
        wide.pop_back();
    }

    const int ulen = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (ulen <= 0) {
        return {};
    }
    std::string utf8(static_cast<size_t>(ulen), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, utf8.data(), ulen, nullptr, nullptr);
    if (!utf8.empty() && utf8.back() == '\0') {
        utf8.pop_back();
    }
    return utf8;
}

// UTF-8 -> UTF-16
inline std::wstring Utf8ToWide(const std::string& utf8)
{
    if (utf8.empty()) {
        return {};
    }
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
    if (wlen <= 0) {
        return {};
    }
    std::wstring wide(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, wide.data(), wlen);
    if (!wide.empty() && wide.back() == L'\0') {
        wide.pop_back();
    }
    return wide;
}

// UTF-16 -> 系统 ANSI（GBK），用于把界面路径传给以 ANSI 窄字符访问文件的逻辑
inline std::string WideToAnsi(const std::wstring& wide)
{
    if (wide.empty()) {
        return {};
    }
    const int alen = WideCharToMultiByte(CP_ACP, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (alen <= 0) {
        return {};
    }
    std::string ansi(static_cast<size_t>(alen), '\0');
    WideCharToMultiByte(CP_ACP, 0, wide.c_str(), -1, ansi.data(), alen, nullptr, nullptr);
    if (!ansi.empty() && ansi.back() == '\0') {
        ansi.pop_back();
    }
    return ansi;
}

// UTF-16 -> UTF-8
inline std::string WideToUtf8(const std::wstring& wide)
{
    if (wide.empty()) {
        return {};
    }
    const int ulen = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (ulen <= 0) {
        return {};
    }
    std::string utf8(static_cast<size_t>(ulen), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, utf8.data(), ulen, nullptr, nullptr);
    if (!utf8.empty() && utf8.back() == '\0') {
        utf8.pop_back();
    }
    return utf8;
}
