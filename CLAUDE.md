# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Tools for a Daheng Galaxy (大恒) GigE industrial camera on Windows, built with MinGW g++ (not MSVC) against the Galaxy C API (`GxIAPI.h`). Two programs:

- `camera.cpp` -> `camera.exe`: minimal CLI, grabs one frame, saves `capture.bmp`.
- `gui/` -> `camera_gui.exe`: Win32 GUI debug tool for exposure / gain / pixel format / trigger modes (software single, timed software, external hardware trigger + `TriggerDelay`), live preview, auto-saving of every acquired frame to a chosen folder, and defect detection with ZipperInformer (`ZipperInformer.onnx` in the project root: input `rgb` uint8 [1,3,1200,1920] NCHW RGB, output `detections` [N,6] = x1,y1,x2,y2,score,class_id, classes 0=stain / 1=missing_teeth; the older YOLO11n models `best_512_320.onnx` / `best_640_640.onnx` remain in the root) overlaid on the processed-image preview. Inference runs on the GPU via **ONNX Runtime + DirectML** (`onnxruntime.dll` + `onnxruntime_providers_shared.dll` must sit next to the exe; DirectML falls back to ORT CPU when no GPU is usable); per-frame inference time and backend are shown in the stats box. Pure Win32 + GDI, no third-party GUI library; OpenCV (core/imgproc/imgcodecs/dnn, v4.13.0) is statically linked from `third_party/opencv`.

There is no test suite or lint step.

## Build & Run

VS Code tasks (`.vscode/tasks.json`, `Ctrl+Shift+B` runs the default = GUI task). Both tasks set `TMP`/`TEMP` to `<root>/.tmp` so all caches stay inside the project root.

GUI (default task `Build camera GUI (MinGW x64)`, static stripped release, ~17 MB with OpenCV+dnn inference linked):

```bash
E:/MinGW64/mingw64/bin/g++.exe -std=c++17 -Os -s -static -Wall -Wextra -municode -mwindows \
  -isystem "E:/GalaxySDK/Development/VC SDK/inc" \
  -isystem "E:/Code/C/third_party/opencv/include" \
  gui/main.cpp gui/device.cpp gui/frame.cpp gui/process.cpp \
  "E:/GalaxySDK/Development/VC SDK/lib/x64/GxIAPI.lib" \
  "E:/GalaxySDK/Development/VC SDK/lib/x64/DxImageProc.lib" \
  -L "E:/Code/C/third_party/opencv/x64/mingw/staticlib" \
  -lopencv_world4130 -llibprotobuf -llibjpeg-turbo -llibpng -llibopenjp2 -lzlib \
  -lpthread -lole32 -luuid \
  -o camera_gui.exe
```

(`-lole32` is required by OpenCV core's tempfile, `-luuid` by the folder picker's `CLSID_FileOpenDialog`/`IID_IFileOpenDialog`; the 3rdparty libs are the static-lib deps of opencv_world.)

(Drop `-s -static`, add `-g` when debugging with gdb.)

CLI (task `Build Galaxy camera (MinGW x64)`):

```bash
E:/MinGW64/mingw64/bin/g++.exe -std=c++17 -g -O0 -Wall -Wextra \
  -isystem "E:/GalaxySDK/Development/VC SDK/inc" \
  "E:/Code/C/camera.cpp" "E:/GalaxySDK/Development/VC SDK/lib/x64/GxIAPI.lib" \
  -o "E:/Code/C/camera.exe"
```

- Runtime needs Galaxy DLL dirs on `PATH`: `E:\GalaxySDK\APIDll\Win64` and `E:\GalaxySDK\GenICam\bin\Win64_x64` (the `launch.json` config for the CLI sets this). The GUI exe is static (`-static`) so it does not need MinGW runtime DLLs; a dev build without `-static` needs `E:/MinGW64/mingw64/bin` on `PATH` too.
- `camera.cpp` must be passed as an **absolute path** (the VS Code task does via `${workspaceFolder}/camera.cpp`): its output BMP path is derived from `std::filesystem::absolute(__FILE__).parent_path()`. The GUI resolves output relative to the exe (`ExeDirectory()` in `gui/frame.cpp`), which is the project root.
- Toolchain and SDK live at hard-coded absolute paths (`E:/MinGW64/mingw64/bin`, `E:/GalaxySDK`); there is no CMake/Makefile.
- Task `C/C++: g++.exe 生成活动文件` is VS Code's generic per-file compile with no SDK include paths - it fails on this project's sources; keep it non-default.
- All file writes/caches must stay inside the project root (user requirement). Ask before downloading/installing anything or writing outside the root.

## GUI architecture (`gui/`)

- `main.cpp`: Win32 window + controls. Left panel (camera combo, connect, exposure/gain edits with ranges, pixel format combo, three trigger rows, TriggerDelay edit, save-folder picker (COM `IFileOpenDialog`, `CoInitializeEx` in `wWinMain`), stats incl. saved-frame count, save BMP); right side two preview panels painted via `StretchDIBits` with a backbuffer: "原始图像" and "处理后图像". 33 ms timer polls `CameraWorker::Snapshot()`. Painting rules (do not regress - they fix resize ghosting): the main window must NOT use `WS_CLIPCHILDREN` (GroupBox paints no own background, so excluded child areas keep stale pixels after move/resize); `WM_PAINT` paints only the two preview rects (BitBlt from the backbuffer); the rest of the background comes from the class brush (`hbrBackground = COLOR_BTNFACE`) plus `WM_CTLCOLORSTATIC`/`WM_CTLCOLORBTN` returning the BTNFACE brush; `WM_SIZE` calls `RedrawWindow(hwnd, ..., RDW_ERASE | RDW_INVALIDATE | RDW_ALLCHILDREN | RDW_UPDATENOW)` so child controls repaint with the parent.
- `device.h/.cpp`: `CameraWorker` = command queue + one worker thread that owns the `GX_DEV_HANDLE`. UI commands go through `SubmitSync`/async queue (pimpl in device.cpp). Worker states: `ACQ_IDLE`, `ACQ_SINGLE_READY` (soft trigger, acquisition left running, each click = `TriggerSoftware` + `GXGetImage`), `ACQ_TIMED` (StepTimed: trigger every N ms), `ACQ_EXTERNAL` (StepExternal: `GXGetImage` poll with 200 ms timeout; timeout = no trigger pulse, normal). Errors are never fatal: worker posts `WM_APP_WORKER_ERROR` (heap `std::wstring*`, UI shows `MessageBoxW`), `WM_APP_STATE_CHANGE` (wParam = `AcqState`), and `WM_APP_SAVE_DIR` (heap `std::wstring*`, new/cleared save dir). Frames are published to `latestRaw`/`latestProcessed` shared slots (CRITICAL_SECTION) and copied to the UI by shared_ptr. Auto-save: `SetSaveDir` stores an ANSI dir in the worker; `PublishFrame` (hit by all three trigger modes) calls `SaveFrameToDisk` -> `SaveBmp` with a `YYYYMMDD_HHMMSS_%06u` filename and increments `stats.savedFrames`; a save failure posts an error, clears the dir, and notifies the UI via `WM_APP_SAVE_DIR`. `Open` also reads the `TriggerDelay` float feature (expert visibility, min 0 / max 3000000 on this camera); `SetFloat` special-cases `ExposureTime`/`Gain` (auto off) and `TriggerDelay` (selects `TriggerSelector=FrameStart` first).
- `frame.h/.cpp`: `Image` = BGR24 8-bit top-down, layout identical to OpenCV `CV_8UC3` (wrap with `cv::Mat(h, w, CV_8UC3, img.data.data(), img.step)` zero-copy). `ConvertToBgr` supports Mono8 / BayerRG8/GR8/GB8/BG8 (via SDK `DxRaw8toRGB24Ex` from DxImageProc.dll, `DX_ORDER_BGR`) / RGB8 / BGR8. `SaveBmp`, `MeanBrightness`, `ExeDirectory`.
- `process.h/.cpp`: **the image-processing stage** (defect detection, currently ZipperInformer). `ProcessResult ProcessFrame(const Image& rawBgr)` is called on the worker thread after each frame conversion; non-empty `image` shows in the right preview panel, empty shows placeholder; `inferMs` = processing time of this frame, `usedGpu` = backend used. Model: `ZipperInformer.onnx` (exe dir): input `rgb` uint8 [1,3,1200,1920] NCHW RGB raw pixels (no scaling/normalization; frames of other sizes are resized to 1920x1200 and boxes are rescaled back), output `detections` [N,6] = x1,y1,x2,y2,score,class_id (pixel coords in input space, NMS already done inside the model); conf filter 0.25 -> boxes/labels drawn in-place on a single copy of the frame (class 0 red = stain, class 1 blue = missing_teeth). Constants `kModelFile`, `kInputW=1920`, `kInputH=1200`, `kConfThreshold`, `kClassNames` live at the top of `process.cpp`; swapping to another model means changing those plus the input preprocessing and `Decode` layout (the old YOLO11n models `best_512_320.onnx` / `best_640_640.onnx` are still in the root). Perf: preprocessing uses `cv::mixChannels` (single pass BGR->CHW into a reused buffer); postprocessing copies the frame once into the result `Image` and draws on a `cv::Mat` header in place. Inference backend: **ONNX Runtime + DirectML** (GPU, DX12): `onnxruntime.dll` is loaded at runtime from the exe dir via `LoadLibraryW` (no import lib; `GetProcAddress` for `OrtGetApiBase` + `OrtSessionOptionsAppendExecutionProvider_DML`); a DML session failure falls back to an ORT CPU session, and a failed DML run recreates a CPU session and retries once; a missing/incompatible DLL or unreadable model raises a clear error (popup once per acquisition start). `kPreferGpu` (top of process.cpp, default true) forces ORT CPU when set false. Measured on this machine (RTX 3050 Laptop): ZipperInformer **~8-10 ms/frame steady** (first frame ~0.6-1.5 s session build; ~6 ms of that is the ORT/DML run including the 7 MB input upload; CPU is almost as fast ~7 ms for this tiny 87 KB model). `device.cpp` stores `inferMs`/`usedGpu` in `AcquisitionStats`; the UI stats box shows `推理: x ms (GPU/CPU)`. Exceptions (model missing, bad shape) are caught by device.cpp, popped once per acquisition start, and never stop acquisition. Note: inference is synchronous on the acquisition worker thread, so it adds latency to continuous modes.
- `util.h`: inline ANSI<->UTF-8<->UTF-16 conversion helpers. Convention: internal error strings are UTF-8 `std::string`, UI text is UTF-16 `std::wstring`, Galaxy `char*` error details are system ANSI.
- Feature conventions: exposure/gain use `GXGetFloatValue`/`GXSetFloatValue` with clamp to `[dMin, dMax]` and quantization by `dInc`, value read back after set. `TriggerSelector=FrameStart`, `TriggerMode=Off` while configuring, then `TriggerSource` (`Software` or `Line1/2/3`), `TriggerActivation=RisingEdge`, `TriggerMode=On`, `AcquisitionStart`. Pixel format is applied at each acquisition start (combo default `BayerRG8`). External trigger source choices are hard-coded Line1/Line2/Line3 (the C API cannot enumerate enum entries; unsupported lines fail with a clear SDK error popup).

## CLI architecture (`camera.cpp`)

Flow: `CameraSession` RAII (`GXInitLib`) -> `selectCamera()` enumerates only GigE (`GXUpdateAllDeviceListEx(GX_TL_TYPE_GEV, ...)`) -> open by SN with `GX_ACCESS_CONTROL` (exclusive: close Galaxy Viewer first) -> configure features -> `PayloadSize` buffer -> `AcquisitionStart` -> `TriggerSoftware` -> one `GXGetImage` -> `AcquisitionStop` -> `saveBmp()` -> exit. `check()` throws `std::runtime_error`; `setOptionalEnum()` skips absent/non-writable features; `setManualValue()` clamps + quantizes. Pixel format is set in code (currently `BayerRG8`); the `Gain` feature call is intentionally left out. `No GigE camera found.` with exit 1 is expected with no camera attached. Tunables are `constexpr` at the top of the file.

## ONNX Runtime (`third_party/onnxruntime`)

- Source: NuGet package `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4 (nuget.org / China mirror `nuget.azure.cn`), extracted here: C API headers in `build/native/include` (`onnxruntime_c_api.h`, `ORT_API_VERSION` 24), native DLLs in `runtimes/win-x64/native`.
- Runtime deployment: `onnxruntime.dll` + `onnxruntime_providers_shared.dll` live at the project root next to `camera_gui.exe` and are checked into git, so a fresh clone can run right after building without extra downloads. `DirectML.dll` comes from the OS (`C:\Windows\System32`, Win10 1903+) and the MSVC runtime (msvcp140/vcruntime140) is expected on the system - both present on the dev machine.
- No link-time dependency: `gui/process.cpp` loads `onnxruntime.dll` dynamically; if it is missing or older than `ORT_API_VERSION` inference raises a clear error (popup once per acquisition start). The DLLs are required at runtime next to the exe. The GUI build only needs `-isystem ${workspaceFolder}/third_party/onnxruntime/build/native/include` (see `tasks.json`).
- To upgrade ORT: extract a newer `microsoft.ml.onnxruntime.directml.<ver>.nupkg` into this folder, copy the two win-x64 DLLs to the root, rebuild (header API version must match the DLL).

## OpenCV (`third_party/opencv`)

- `third_party/opencv-src`: OpenCV 4.13.0 source (shallow clone of the Gitee mirror `https://gitee.com/mirrors/opencv.git`; GitHub is unreachable from this machine). Kept for rebuilds.
- `third_party/opencv`: install prefix. Headers in `include/opencv2`, static libs in `x64/mingw/staticlib`: `libopencv_world4130.a` (core + imgproc + imgcodecs + dnn combined) plus its 3rdparty deps `liblibprotobuf.a`, `liblibjpeg-turbo.a`, `liblibpng.a`, `liblibopenjp2.a`, `libzlib.a`. No extra DLLs needed at runtime.
- Rebuild (~3 min at `--parallel 16`): configure `third_party/opencv-src` -> `third_party/opencv-build` with `-G "MinGW Makefiles"`, `-DCMAKE_BUILD_TYPE=Release`, the MinGW gcc/g++/mingw32-make paths, `-DCMAKE_INSTALL_PREFIX=E:/Code/C/third_party/opencv`, `-DBUILD_LIST=core,imgproc,imgcodecs,dnn -DBUILD_opencv_world=ON -DBUILD_SHARED_LIBS=OFF -DBUILD_opencv_highgui=OFF`, `-DWITH_IPP=OFF`, `-DWITH_OPENCL=ON -DWITH_OPENCL_D3D11_NV=OFF` (the installed lib was built with OpenCL; app code no longer uses it since inference moved to ORT, so it could be turned off in a future rebuild), all other `WITH_*=OFF` (FFmpeg/Qt/Win32UI/CUDA/OpenGL/VTK/OpenEXR/TIFF/WebP/Jasper), `-DWITH_PROTOBUF=ON -DBUILD_PROTOBUF=ON`; then `cmake --build ... --parallel 16`, `cmake --install ...`, delete `opencv-build`. Set `TMP`/`TEMP` to `<root>/.tmp`.
- `BUILD_opencv_highgui=OFF` must be passed explicitly: in 4.13 letting it default ON while all GUI backends are off fails world configuration (`Unknown CMake command ocv_highgui_configure_target`).
- Configure must stay offline: `WITH_IPP=OFF` (otherwise it tries to download ippicv from GitHub); protobuf/flatbuffers/zlib/png/jpeg/openjpeg are built from bundled sources.
- Linking the static world needs `-lole32` (OpenCV core tempfile; found via `x64/mingw/staticlib/OpenCVModules.cmake` INTERFACE_LINK_LIBRARIES for the rest).

## Portable distribution (`dist/`)

- `python package.py` (run from the project root; kept local, not committed) assembles `dist/camera-inspector/` and `dist/camera-inspector.zip` (~31 MB): camera_gui.exe + `best_512_320.onnx` (NOTE: the script still packs the old YOLO model - update it to `ZipperInformer.onnx` before the next release) + onnxruntime*.dll + DirectML.dll (Microsoft.AI.DirectML 1.15.4, extracted to `third_party/directml/`) + Galaxy runtime (GxIAPI, DxImageProc, 6 GenICam `*_MD_VC120_v3_0` DLLs, `GenTL/GxGVTL.cti`) + VC runtimes (msvcp/msvcr 100 + 120 from the SDK dir, 140/140_1/vcruntime140_1/vcomp140 from System32) + `licenses/` + `README.txt`. `dist/` is git-ignored; Galaxy DLLs are only assembled locally, never committed/published to the repo.
- Key mechanism (`PortableBootstrap` at the top of `wWinMain` in `gui/main.cpp`): GxIAPI.dll reads `GENICAM_GENTL64_PATH` when the DLL is loaded (before `main`), so setting it in code is too late. When `<exe dir>\GenTL\GxGVTL.cti` exists and the env is not yet pointing at the bundle, the exe sets `GENICAM_GENTL64_PATH=<exe>\GenTL`, `GENICAM_CACHE_V3_0` + `GALAXY_GENICAM_CACHE=<exe>\xml_cache` (dir created), relaunches itself via `CreateProcessW` (child inherits the new environment) and exits. Dev tree has no `GenTL\` subdir, so the bootstrap is a no-op there.
- Verified in a clean environment (no Galaxy env vars, PATH = System32 only): after unzip, launching camera_gui.exe yields a single process, the main window opens with no error popup (GXInitLib succeeds via bundled DLLs), and `xml_cache/` is created. The exe needs only Windows 10 1903+ (D3D12/UCRT in-box).
- Untested risk: whether opening/streaming from a real GigE camera on a machine that never had the Galaxy SDK installed needs the SDK's network driver (`E:/GalaxySDK/Drivers`) - must be tried with a camera on a clean machine.
