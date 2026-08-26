# FastSim FSR Viewer

[English](README.md) | [简体中文](README.zh-CN.md)

FastSim FSR Viewer 是用于检查 `.fsr` 录制文件的独立应用。它可以验证录制文件、
浏览同步的相机与状态时间线，并在不启动 FastSim 或任何仿真器的情况下导出指定范围。

Viewer 与 Record 插件保持独立。Record 位于数据生产链路，只负责有界异步写入；Viewer
只在录制文件生成后运行。因此，安装 Viewer 不会向仿真进程增加任何 import、线程、队列
或渲染工作。

```mermaid
flowchart LR
    R[FastSim Record 插件] -->|追加写入| F[(run.fsr)]
    F --> V[FSR 完整性读取器]
    V --> I[索引时间线]
    I --> D[Replay 类型化解码器]
    D --> C[命令行]
    D --> S[本机回环服务]
    S --> W[独立 Web 应用]
    D --> E[有界导出]
```

## 安装

支持 Python 3.11 和 3.12。不需要安装 FastSim Runtime、UniRoboSim、Isaac Lab、
MuJoCo 或 PyBullet。

在相关包发布到软件源之前，先从 FastSim Plugins 仓库安装两个不依赖仿真 SDK 的包，
再安装 Viewer：

```bash
git clone https://github.com/FastSim-Benchmark/FastSim-Plugins.git
python -m pip install \
  ./FastSim-Plugins/packages/fastsim-recording-format \
  ./FastSim-Plugins/packages/fastsim-plugin-replay

git clone https://github.com/FastSim-Benchmark/FastSim-FSR-Viewer.git
python -m pip install ./FastSim-FSR-Viewer
```

Viewer `0.1.0a7` 精确依赖官方 Replay `0.2.10`；该版本与 FastSim Core
`0.1.0a12` 对齐。Viewer 只安装 Replay 不依赖 SDK 的离线读取部分，不会安装 FastSim Core
或任何仿真后端。Replay 0.2.10 支持精确 pin 的 FSR 0.2.0 离线读取合同。

源码开发环境：

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check .
python -m mypy src/fastsim_fsr_viewer
```

## 快速使用

用一条命令直接打开录制文件（直接传入 FSR 等价于 `serve`）：

```bash
fsr_viewer /absolute/path/to/run.fsr
```

该命令先完成全量完整性校验，再在空闲回环端口启动带会话令牌的本地服务，并自动打开 Web
界面。如果只想校验文件并输出完整性、结束状态、流、Gap 和 Manifest 摘要，而不打开浏览器：

```bash
fsr_viewer inspect ./records/run.fsr
fsr_viewer inspect ./records/run.fsr --json
```

对应的完整写法是：

```bash
fsr_viewer serve ./records/run.fsr
```

打开文件后默认选中完整时间线。直接拖动左右两个蓝色区间标记即可缩短范围，也可以拖动
红色播放线后点击 **Set In**（或按 `I`）和 **Set Out**（或按 `O`）。**Play range** 只播放
选定区间。播放及拖动红色播放线时，相机画面都会持续刷新；播放线位于末尾时再次播放会从
开头重新开始。点击数据轨道上的点只会打开记录详情，不会移动播放线或区间。右侧检查器
固定为上方 Scene、下方 State，选择实体后可以直接查看状态，不需要切换标签页。

要在 Linux 中启用双击打开，当前用户只需执行一次：

```bash
fsr_viewer desktop install
```

该命令会在当前用户的 XDG 目录中安装绝对 Python 启动命令、desktop 文件、图标和 MIME
定义，刷新用户级数据库，通过 `xdg-mime` 设置 `.fsr` 默认应用并查询验证结果。它不修改
系统级关联，也不依赖当前终端是否激活 Conda 环境。命令输出 `Verified` 后，在桌面文件
管理器中双击任意 `.fsr`，就会使用这个已安装的 Viewer 环境打开该录制文件。
`fsr-view` 和 `fastsim-fsr-view` 继续作为兼容命令别名保留。

## 可以查看的数据

界面按照同一套全局记录顺序对齐不同采样频率的数据流：

- RGB 相机帧及其实际引用的标定摘要；
- 动态内参，以及 `T_world_from_camera_optical_cv` 平移和 XYZW 四元数；
- Record 选择的机器人关节、物体状态等数值观测；
- 原始 ControlChunk、实际执行帧、控制结果和准入事件；
- Run 生命周期与插件事件；
- generation/reset 边界和明确记录的 Gap 范围。

标定面板不会假设流初始标定在整个录制期间始终不变。它先读取 RGB 记录引用的 digest，
再查找同一 generation 内匹配的 intrinsics 声明记录，读取该记录上的标定 profile，校验
profile 内部的 digest、图像尺寸、坐标约定以及它与 `K` 的一致性，最后要求两条位姿记录
都来自 RGB 帧完全相同的 committed tick。

## 导出

所有导出都受记录数和字节数上限约束，并采用原子发布。除非明确传入 `--force`，否则不会
替换已有文件。

```bash
# 类型化的可移植记录
fsr_viewer export run.fsr \
  --format jsonl --stream control.authored \
  --generation 1 --start-time 2.0 --end-time 6.0 \
  --output controls.jsonl

# 适合分析的长表数值 CSV
fsr_viewer export run.fsr \
  --format csv --stream observations.numeric \
  --generation 1 --output joints.csv

# 导出一帧场景相机画面
fsr_viewer export run.fsr \
  --format png --camera overview \
  --generation 1 --tick 120 --output frame-120.png

# 导出一段相机画面；MP4 需要 PATH 中存在 ffmpeg
fsr_viewer export run.fsr \
  --format mp4 --camera overview --fps 30 \
  --generation 1 --start-time 2.0 --end-time 8.0 \
  --limit 180 --timeout 120 --output clip.mp4
```

Web 应用也支持指定范围下载 JSONL 和 CSV。默认不会把相机像素塞进 JSON；PNG 和 MP4
是明确的图像导出路径。HTTP 范围导出逐条编码到有界 spool，超过 1 MiB 后转移到临时
文件，不会同时在内存中保留完整解码范围和多份编码结果。

## 本地服务 API

Web 前端和读取服务是两个独立层。所有数据接口都要求在 `X-FSR-Viewer-Token` 中携带
会话令牌；令牌位于浏览器 URL fragment 中，不会由浏览器自动发给服务端。

| 接口 | 用途 |
| --- | --- |
| `GET /api/v1/health` | 本地会话健康状态 |
| `GET /api/v1/inspect` | 完整性、Manifest、流和 Gap 摘要 |
| `GET /api/v1/streams` | 带计数信息的索引流描述 |
| `GET /api/v1/timeline` | 按流、类型、generation、tick 或时间筛选 |
| `GET /api/v1/timeline-overview` | 有界的完整录制概览，以及感知 generation 的时间/帧域 |
| `GET /api/v1/record` | 读取一条类型化非媒体记录 |
| `GET /api/v1/series` | 读取有界范围内的数值序列 |
| `GET /api/v1/cameras` | 相机别名与流角色 |
| `GET /api/v1/frame` | 按需解码一帧 PNG |
| `GET /api/v1/calibration` | digest 匹配的 K/T/Q 和标定 profile |
| `GET /api/v1/workspace`、`/entity-state`、`/current-values` | 基于 Manifest 的层级、有界实体状态和光标值 |
| `GET /api/v1/joint-comparison` | 已声明轴的 applied target、实测位置和有界 LOD error |
| `GET /api/v1/export` | 兼容的有界 JSONL/CSV 与同步 MP4 下载 |
| `POST /api/v1/export-jobs` | 创建有界 FSR 子集、多流 JSONL/CSV Bundle 或 MP4 作业 |
| `GET /api/v1/export-jobs/{id}`、`{id}/download` | 查询进度或只下载原子完成的产物 |
| `POST /api/v1/export-jobs/{id}/cancel` | 请求取消；半成品不可下载 |
| `POST /api/v1/shutdown` | 关闭文件和回环监听端口 |

服务拒绝非回环地址、异常 Host、无界请求体、跨域访问和通过 API 路径访问任意文件。

## 完整性、安全与资源使用

打开文件时，会先完成 FSR 结构与摘要验证，之后才会暴露任何记录。读取器使用
`fastsim-recording-format` 提供的文件、元数据、payload、索引、footer、帧数、流数、
schema 数、JSON 节点数和嵌套深度限制。

- 输入必须是使用 no-follow 方式打开的普通文件。
- 文件内文本只会以文本显示，不会被 import、求值、执行、解压为路径或作为 URI 请求。
- 前端不包含 CDN 脚本、远程字体、统计代码或外部链接。
- payload 只在需要时通过官方 Replay 离线 API 解码。
- 时间跳转使用已验证索引，并且只返回有界分页。
- 浏览器服务只监听回环地址，并要求随机会话令牌。
- 服务关闭时先拒绝新请求、排空已接收请求，再关闭两个固定文件句柄和监听端口。
- 即使指定 `--force`，也禁止通过原路径、软链接或硬链接把导出结果覆盖到输入 FSR。
- MP4 导出持续排空编码器诊断输出；编码超时会强制回收进程，并且不会发布半成品。

首次打开需要执行一次 O(文件大小) 的完整性验证，这是有意保留的安全边界；它不会把媒体
payload 全部载入内存。Viewer 常驻一个格式索引，官方 Replay 类型化读取器只在第一次读取
类型化数据时创建。Replay 0.2.10 没有共享已有已验证索引的公共构造接口，因此本版本明确
不访问 Replay 私有实现。未来 Replay 提供统一索引 facade 后，可以在不改变 Viewer API
或 FSR 格式的情况下去掉第二份验证索引。

## 当前发布状态

当前源码与合成安全/格式纵切已经覆盖 CLI inspect、索引时间线、Gap、类型化相机/数值/
控制/生命周期读取、动态标定、本地受保护服务、独立前端、Linux 文件关联和
JSONL/CSV/PNG/MP4 导出。打包后的 JavaScript 还会在真实 Chrome 中分别针对普通相机录制
和仅含 Gap 的录制执行纵切测试。

两份真实 FSR 证据必须区分。当前 FastSim Core a12 / Record 0.3.3 / Format 0.2.0 门禁使用
2,162,741,136 字节、SHA-256 `9957c862…` 的 FSR：18,932 条 data record、18,959 帧、13 条流、
773 帧 1280x720 RGB、25.75 秒仿真跨度。干净安装的 Wheel 已对该文件执行 CLI inspect，以及
已声明 joint-position/joint-velocity comparison gate。

另一份 2,162,418,429 字节、17,393 条记录的 a11 / Record 0.3.1 FSR 只作为 Workbench 浏览器
交互证据：相机、时间轴和导出作业截图均来自它；其旧性能数字不能归因于 a12。另一组小型
synthetic FSR fixture 用于 hostile input、Gap、多机器人/非 Panda 轴名和可预测取消清理，不能
当作性能证据。

Workbench 是本地桌面式工作区：基于 Manifest 的层级和任意实体已声明轴、带单位与点位悬浮
信息的 target/measured/error 关节曲线、多相机选择、可缩放的仿真时间或 Frame ID 时间轴、
可拖动播放线、In/Out 区间播放，以及后台 FSR 子集、Bundle、MP4 导出。数据通道复选框只控制
Timeline/Curves 中整条轨道的显示，不会删除 FSR 数据，也不会静默改变导出输入。

播放链路使用持久 Canvas、精确 RGB 时钟、latest-wins 上屏策略、有界并发请求、向前预取，
以及按字节限制的解码帧与 Blob 两级 LRU 缓存。帧响应带私有且不可变的缓存语义，因此页面缓存
淘汰后浏览器仍可复用。该边界允许未来替换为签名 URL/CDN 传输；本版不宣称已经实现共享
CDN、离线缓存或云端分片媒体服务。

导出作业有界、私有 `.part` 文件只在成功后原子发布、会过期，取消后拒绝下载。尚未支持
两份录制对比、浏览器拖放或可恢复/持久化作业。

以下项目仍是发布门禁，不能视为已完成：

- 三个后端 Replay 输出仍需使用含相机流的 FSR 验收（已有旧输出不含相机流）；
- 一段留存的短验收录像；
- macOS 与 Windows 原生文件关联包；
- 在已经打开的浏览器页面中拖入文件；
- 两份 FSR 的同步对比。
- 由仓库所有者确定项目许可证；在决策之前，包元数据保持 `LicenseRef-Pending`。

这些门禁不需要修改 FSR 格式。两份 FSR 对比会作为后续兼容版本实现。
