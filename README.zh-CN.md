# FastSim FSR Viewer

[English](README.md) | [简体中文](README.zh-CN.md)

FastSim FSR Viewer 是用于检查 `.fsr` 录制文件的独立应用。它可以验证录制文件、
浏览同步的相机与状态时间线，并在不启动 FastSim 或任何仿真器的情况下导出指定范围。

Viewer 在架构上就是无仿真器的。它只依赖 `fastsim-recording-format` 提供的 FSR 容器
与类型化解码接口，对 Replay 插件的依赖为零。Replay 是另一条更高层的工作流：它会启动
仿真器、重新施加轨迹并再次渲染；Viewer 只读取 FSR 中已经记录的像素和数据。

Viewer 与 Record 插件保持独立。Record 位于数据生产链路，只负责有界异步写入；Viewer
只在录制文件生成后运行。因此，安装 Viewer 不会向仿真进程增加任何 import、线程、队列
或渲染工作。

```mermaid
flowchart LR
    R[FastSim Record 插件] -->|追加写入| F[(run.fsr)]
    F --> V[FSR 校验与类型化解码]
    V --> P[预处理帧缓存]
    V --> I[索引时间线]
    P --> S[本机回环读取服务]
    I --> S
    V --> C[命令行]
    S --> W[独立 Web 应用]
    V --> E[有界导出]
```

## 安装

支持 Python 3.11 和 3.12。不需要安装 FastSim Runtime、Replay 插件、UniRoboSim、
Isaac Lab、MuJoCo 或 PyBullet。

在相关包发布到软件源之前，先从 FastSim Plugins 仓库安装无仿真 SDK 依赖的格式包，
再安装 Viewer：

```bash
git clone https://github.com/FastSim-Benchmark/FastSim-Plugins.git
python -m pip install './FastSim-Plugins/packages/fastsim-recording-format[images]'

git clone https://github.com/FastSim-Benchmark/FastSim-FSR-Viewer.git
python -m pip install ./FastSim-FSR-Viewer
```

Viewer `0.2.0a8` 精确依赖 `fastsim-recording-format[images]==0.3.6`。它可以读取当前的
binary 1.2 structural，以及此前的 binary 1.1 fast 和 binary 1.0 strong 文件。容器的分档校验、
索引读取和无仿真器类型化解码都由格式包提供。Viewer 把同一个公共 `FSRReader` 交给类型化
解码器，因此读取相机或状态时不会再构建和校验第二份索引。图像 extra 可以读取 Recorder
默认的 JPEG、可选 PNG，以及旧 FSR 的 raw RGB24。安装 Viewer 不会安装 FastSim Core、
控制插件或任何仿真后端。

只有显式录制几何信息后，3D 工作区才可用。几何录制默认关闭；需要时在 Record 插件中开启：

```yaml
plugins:
  record:
    use: plugin://fastsim/record
    config:
      streams:
        geometry:
          enabled: true
          rate_hz: 30
```

未开启该选项的 FSR 仍然是完整有效的录制文件。此时点击 **3D**，界面会直接显示需要开启的
配置路径，不会展示空白或伪造场景。开启后，网格与基础几何只保存一次，运行期仅按配置频率
记录动态和运动学几何的 Transform；3D 几何资产集不会重复保存材质或仿真器私有状态。
3D 工作区支持拖动旋转、右键或中键平移、滚轮缩放、WASD/QE 移动，以及按 `F`
重新将完整场景置于视野中。
左键单击渲染对象会高亮对应实体，并在 State 面板显示实体、link 和 geometry 标识、表示类型、
运动类型、缩放、局部位姿、初始位姿和当前播放位置的世界位姿。若文件还包含该实体的状态流，
状态流会继续显示在几何状态卡下面。

标准机器人训练数据导出是可选功能，并且不进入 Viewer 的播放热路径：

```bash
python -m pip install "fastsim-fsr-viewer[training]"
```

这个 extra 提供 PyArrow/Parquet、TFDS、HDF5 和 Zarr 写入能力，不会安装 TensorFlow、
PyTorch 或仿真器。LeRobot 视频导出还要求 `PATH` 中存在 `ffmpeg`。运行
`fsr_viewer training-formats` 可以查看每个导出器是否就绪。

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

工作台与 FastSim Server Web 使用一致的视觉语言，录制摘要、数据流、实体、相机卡片、
当前帧状态、曲线和停靠式时间线均采用结构化展示。该界面完全属于 Viewer，不会给
FastSim 或 Record 增加任何前端依赖。

该命令先按照录制文件声明的完整性档位完成校验，再预处理持久化相机帧缓存，然后在空闲
回环端口启动带会话令牌的本地服务，最后才自动打开 Web 界面。如果只想校验文件并输出
校验档位、结束状态、流、Gap 和 Manifest 摘要，而不打开浏览器：

```bash
fsr_viewer inspect ./records/run.fsr
fsr_viewer inspect ./records/run.fsr --json
```

对应的完整写法是：

```bash
fsr_viewer serve ./records/run.fsr
```

### 预处理帧缓存

`serve` 默认在界面打开前预处理全部已录制 RGB 帧。第一次打开时，它会把 raw RGB24、
JPEG 或 PNG 记录
解码为可复用的 PNG 条目并显示进度；再次打开同一文件时会直接复用已经完成的缓存命名空间，
交互式帧请求也会优先读取缓存。这样，大规模顺序解码发生在可见的启动阶段，而不是在拖动
时间线或播放时反复产生卡顿。

默认目录遵循 XDG 基础目录约定：

```text
${XDG_CACHE_HOME:-~/.cache}/fastsim-fsr-viewer/prepared-frames
```

缓存只保存派生数据。通过校验的 FSR 始终是唯一事实来源，导出仍从 FSR 读取；缓存条目
缺失、过期或损坏只会被视为未命中，不会被判定为录制文件损坏。缓存命名空间与源文件
摘要和编解码设置绑定，因此可以安全地删除或重建整个缓存。

`serve` 提供以下缓存选项：

| 选项 | 作用 |
| --- | --- |
| `--cache-dir PATH` | 指定预处理帧缓存根目录 |
| `--rebuild-cache` | 丢弃并重新生成当前录制的预处理帧 |
| `--no-prepare-cache` | 跳过启动预处理，改为访问时按需生成 |
| `--cache-workers N` | 设置有界 PNG 预处理并发数 |
| `--cache-max-bytes BYTES` | 限制本地缓存空间并清理较旧命名空间 |

示例：

```bash
fsr_viewer serve run.fsr --cache-workers 4
fsr_viewer serve run.fsr --cache-dir /mnt/fast-cache --rebuild-cache
```

打开文件后默认选中完整时间线。直接拖动左右两个蓝色区间标记即可缩短范围，也可以拖动
红色播放线后点击 **Set In**（或按 `I`）和 **Set Out**（或按 `O`）。**Play range** 只播放
选定区间。播放及拖动红色播放线时，相机画面都会持续刷新；播放线位于末尾时再次播放会从
开头重新开始。点击数据轨道上的点只会打开记录详情，不会移动播放线或区间。右侧检查器
固定为上方 Scene、下方 State，选择实体后可以直接查看状态，不需要切换标签页。
右键单击 Scene 实体会打开对象菜单，可以在 3D 视图中聚焦、隔离、隐藏或恢复对象；详细信息
窗口会展示当前帧的解码状态和完整 JSON 快照，并可复制实体 ID 或状态快照。这些显示操作都
不会修改源 FSR。

工作区支持 Camera、Curves 和 Both 三种模式；Both 模式通过可拖动分隔线同时显示相机与
数值曲线。相机和曲线使用带复选框的有界下拉菜单。每条可见时间线最多绘制 100 个自适应
采样点；缩放或平移后会针对当前窗口重新加载细节，并在可视范围约为 100 个仿真帧时停止
继续放大。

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

### 机器人学习训练集

Viewer 把同一份感知 generation/reset、完成时钟对齐的 episode 投影导出到四种训练生态：

| 格式 ID | 原生组织方式 | 兼容定义 |
| --- | --- | --- |
| `lerobot-v3` | Parquet + 分相机 MP4 + 关系型元数据 | LeRobotDataset v3 |
| `rlds-tfds` | TFRecord + TFDS 元数据，episode 内嵌 steps | RLDS / TFDS |
| `robomimic-hdf5` | HDF5 `data/demo_N` 轨迹 | robomimic 兼容配置文件 |
| `diffusion-policy-zarr` | Zarr v2 `data/*` + `meta/episode_ends` | Diffusion Policy 兼容配置文件 |

```bash
fsr_viewer export-training run.fsr \
  --format lerobot-v3 \
  --output droid-demo.zip \
  --camera acceptance \
  --task "Move the arm through four joint targets"

# output 不以 .zip 结尾时，直接写出目标格式的原生目录。
fsr_viewer export-training run.fsr \
  --format diffusion-policy-zarr \
  --output droid-diffusion-policy \
  --no-cameras
```

训练时钟来自实测 joint-position；相机使用不晚于当前状态 tick 的最近一帧。与
`observation[i]` 同行的 action 严格表示能够导致 `observation[i+1]` 的位置控制，最后一个
observation 没有后继 action。稀疏 applied control 用零阶保持展开；默认
`bootstrap-hold` 会保留带 validity 标记的中性保持值，严格模式可使用
`--invalid-action-policy reject`。reset 必定切开 episode；缺少明确 task-terminal 语义的
边界标为 truncated，选取范围内出现 FSR gap 时默认拒绝导出。每个产物都带
`fastsim_export_manifest.json`；录制中没有 task、reward、success 或 terminal 语义时，
导出器不会自行编造。

纯数值导出不会发现或扫描相机记录；只选一台相机时也不会为其他相机付出成本。导出结果
会区分源 observation 与实际输出样本：RLDS 保留 N 个 observation step，另外三种转移格式
写出 N−1 个 sample。HTTP 导出作业只在可取消的后台 worker 中投影一次；RLDS 在 TFDS
物化前默认执行 256 MiB 的单 episode 工作内存门禁。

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
| `GET /api/v1/export-formats` | 训练格式目录、依赖状态与兼容等级 |
| `POST /api/v1/training-preflight` | 检查对齐 step、相机、action 覆盖率和缺失语义 |
| `POST /api/v1/export-jobs` | 创建有界 FSR 子集、Bundle、MP4 或标准训练数据作业 |
| `GET /api/v1/export-jobs/{id}`、`{id}/download` | 查询进度或只下载原子完成的产物 |
| `POST /api/v1/export-jobs/{id}/cancel` | 请求取消；半成品不可下载 |
| `POST /api/v1/shutdown` | 关闭文件和回环监听端口 |

服务拒绝非回环地址、异常 Host、无界请求体、跨域访问和通过 API 路径访问任意文件。

## 完整性、安全与资源使用

打开文件时，会先按照 footer 中声明的档位验证 FSR，之后才会暴露任何记录。`inspect` 通过
`integrity.integrity_profile` 返回实际档位。读取器使用 `fastsim-recording-format` 提供的
文件、元数据、payload、索引、footer、帧数、流数、schema 数、JSON 节点数和嵌套深度限制。

- `structural-validation`（binary 1.2，Recorder 默认）验证帧结构、规范化元数据、offset、
  length、顺序、计数、index/footer 一致性、index SHA-256 和截断；它不会声称已经验证 payload
  或整文件防篡改。
- `fast-frame-sha256`（binary 1.1）保留 frame/file 摘要校验。
- `strong-sha256-inventory`（binary 1.0）保留元数据、payload、stream inventory 和完整内容
  摘要校验。

- 输入必须是使用 no-follow 方式打开的普通文件。
- 文件内文本只会以文本显示，不会被 import、求值、执行、解压为路径或作为 URI 请求。
- 前端不包含 CDN 脚本、远程字体、统计代码或外部链接。
- payload 由 `fastsim-recording-format` 中无仿真器的类型化 API 解码。
- 时间跳转使用已验证索引，并且只返回有界分页。
- 浏览器服务只监听回环地址，并要求随机会话令牌。
- 服务关闭时先拒绝新请求、排空已接收请求，再关闭固定输入句柄和监听端口。
- 即使指定 `--force`，也禁止通过原路径、软链接或硬链接把导出结果覆盖到输入 FSR。
- MP4 导出持续排空编码器诊断输出；编码超时会强制回收进程，并且不会发布半成品。

首次校验成本取决于录制档位。Structural 打开时会跳过 payload，只验证元数据和索引；fast
和 strong 会执行各自声明的摘要工作。标准 `serve` 流程随后会懒计算一次整文件 SHA-256，
用于命名持久化缓存命名空间；这个缓存标识不会被表述为 structural payload 完整性证明。
Viewer 会把已经按档位校验的公共 `FSRReader` 直接交给类型化解码器；索引读取和类型化读取
共用同一个读取器并串行访问，不读取私有字段，也不再构造第二份索引。预处理 PNG 是隔离、
可重建的派生数据，永远不能替代 FSR 校验。

## 当前发布状态

Viewer `0.2.0a8` 新增 Scene 实体右键菜单和当前帧详细信息窗口，并统一了 Scene 层级列表与
3D 画面的选择状态。从任一路径选择实体都会显示当前播放位置下相同的已录制几何状态，同时
保留 binary 1.0/1.1 读取。当前源码与合成安全/格式纵切已经覆盖 CLI inspect、索引时间线、Gap、类型化相机/数值/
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
淘汰后浏览器仍可复用。服务端预处理帧缓存可跨 Viewer 会话持久存在，并且是本地、摘要绑定、
可重建的。该边界允许未来替换为签名 URL/CDN 传输；本版不宣称已经实现共享 CDN 或云端
分片媒体服务。

导出作业有界、私有 `.part` 文件只在成功后原子发布、会过期，取消后拒绝下载。尚未支持
两份录制对比、浏览器拖放或可恢复/持久化作业。

以下项目仍是发布门禁，不能视为已完成：

- 三个仿真后端重新渲染得到的录制仍需使用含相机流的 FSR 验收（已有旧输出不含相机流）；
- 一段留存的短验收录像；
- macOS 与 Windows 原生文件关联包；
- 在已经打开的浏览器页面中拖入文件；
- 两份 FSR 的同步对比。


## License

Project owned and contributed code is licensed under the MIT License.
See the LICENSE file.
Third party content and dependencies remain subject to their respective licenses.
aaaaaaaaaaaa MIT aaa,aa aLICENSEaaLICENSEa.aaaaaaaaaaaaaaaa.
这些门禁不需要修改 FSR 格式。两份 FSR 对比会作为后续兼容版本实现。
