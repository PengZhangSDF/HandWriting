# 纸上 · 手写工作室

**[下载 Windows x64 完整安装程序 1.4.1](https://pan.baidu.com/s/1W7ECeU2PN0KUuKDxzPlz6A?pwd=pabw)**（约 2.13 GB，内置 Mini、数学公式、缺字扩展、OCR、运行环境和基础配置，安装后无需另下模型）　[1.4 版源码与便携包](https://github.com/ShiKaXi/HandWriting/releases/tag/v1.4.0) · Android 1.4 安装包内置模型，适用于 Android 15 及以上的 arm64-v8a 手机。

> [!IMPORTANT]
> **完整安装程序适合首次使用。** 便携版和源码版用户可下载 [R4 Mini 普通版、数学公式模型及字扩展](https://pan.baidu.com/s/1aQYfGOZKvEoDwHdgtKfYcg?pwd=pyiz)，提取码 `pyiz`。
>
> Windows 完整安装版已包含可直接试用的基础模型。已安装旧版 Mini 和公式模型的用户可[只补装字扩展](#mini-缺字推理)（约 21 MB），无需重训。
>
> [安装模型](#安装墨忆-r4) · [公式示例](MATHWRITING.md) · [用合成字试写](#第一次试写)
>
> R4 标准版（原版）不再推荐下载，已安装的用户可继续使用。[标准版下载与安装](#原版-r4)
>
> **R4、Mini 和公式模型均使用中国科学院自动化研究所的 CASIA-OLHWDB 和 CASIA-HWDB 训练。** 字扩展使用 CASIA-OLHWDB 训练。公式模型还使用 Google Research MathWriting 2024。请阅读[数据使用条件](#casia-官方下载授权与免责说明)和随包许可。仅供获授权的本机非商业研究使用，禁止第三方再发布受限模型。运行时无需下载原始数据库。

在 Windows 上采集自己的笔迹、训练本地模型，将文字排到 A4 纸或图片上。仓库提供源代码、开放字体和字形资源、通用采集题目及 [8 个合成单字示例](examples/README.md)。个人档案、手写原稿和训练结果由用户在本地保存。

## 程序性质与 AI 服务声明

> **笔迹训练和试写在本机完成，第三方 AI 为可选功能。** 使用平板录入时，浏览器会把笔迹传给运行工作室的电脑。首次启动只监听本机地址。
>
> 安装依赖和相应模型后，无需注册、提供 API Key 或连接外部 AI，即可在本机完成标准采集表处理、笔迹训练、试写、手动标注和导出。开发者不提供 AI 接口、代理或中转服务，不接收用户的请求、密钥、笔迹或生成结果。
>
> **使用可选的第三方 AI 功能时会发生数据传输。** 程序会按操作将相关内容从本机直接发送至用户配置的服务端点。若需要所有资料始终留在本机，请保持 AI 配置为空，使用本地功能。

## 能做什么

| 页面 | 用途 |
| --- | --- |
| 训练笔迹 | 切换 Mini 和标准版，按档案分别训练。校正采集表、复核浅墨与连笔、调整笔记切分，导出个人模型包 |
| 展示与测试 | 试写中英文、数字和公式，临时选用公式参考图，调整字号、粗细、字距、行距、起伏、墨色和纸张，导出 PNG 或 A4 PDF，手动标注图片 |
| 运用字体 | 可选的 AI 助手可读取获准的图片、PDF、文本或 DOCX，调用本地模型排版，复核草稿，导出 PNG、JPG、PDF 或 TXT |
| AI 设置 | 连接用户自选的视觉服务，验证读图能力，管理辅助开关、各档案的工作目录和文件权限 |

## 安装与启动

### Windows x64 完整安装版（推荐）

下载并运行 [`InkMemory-1.4.1-Windows-x64-Full-Setup.exe`](https://pan.baidu.com/s/1W7ECeU2PN0KUuKDxzPlz6A?pwd=pabw)（约 2.13 GB，提取码 `pabw`）。安装程序已包含 Mini 普通模型、数学公式模型、Mini 缺字扩展、本机 OCR 组件、CPU 运行环境及基础配置。安装完成后即可打开工作室试写汉字、公式和缺字，也可使用本机笔记识别，不需要另行下载模型或安装 Python。

可用 PowerShell 核对下载文件完整性：

```powershell
Get-FileHash .\InkMemory-1.4.1-Windows-x64-Full-Setup.exe -Algorithm SHA256
```

预期 SHA256 为 `7688f168d9ff9de1f00a0921777891fb6dda0fd6bb907d9fc66c84ea5e67cd6e`。安装包及随附模型只可在取得相应授权的范围内用于非商业研究，详见下方许可说明和安装包内的 NOTICE 文件。

### Windows 便携版

1. 从[发布页](https://github.com/ShiKaXi/HandWriting/releases/tag/v1.4.0)下载 `InkMemory-1.4-Windows-x64.zip`，把整个 ZIP 解压到可写的短路径。双击 `InkMemory.exe` 即可启动。保留 `runtime` 和其余子目录，无需另装 Python。
2. 下载上方 Mini 完整包，关闭工作室，将包内的 `shared_models` 文件夹放到 `InkMemory.exe` 旁边。已有完整包可直接沿用。需要识别普通笔记或拆分英文单词时，再按下方说明补装 OCR。
3. 在软件目录打开 PowerShell，执行 `.\runtime\python.exe tools\model_pack.py --variant mini` 校验模型。本文安装命令中的 `.\.venv\Scripts\python.exe` 在便携版中均换成 `.\runtime\python.exe`。

便携版使用 CPU，可训练 Mini 个人参考、试写和导出。完整英数模型训练、旧版神经网络训练及 CUDA 加速请使用源码版。更新时请先备份档案和个人笔迹。使用过的软件目录可能已有个人文件，请勿直接转发。

### 源码版

推荐 Windows 10 或 11、64 位 Python 3.13（含 Tkinter）和 Git。采集表使用系统字体微软雅黑与 Consolas。R4 默认用 CPU 推理。原版要求 AVX2 和 FMA，Mini 需要 x86-64-v3 处理器（含 AVX2、FMA 和 F16C）。可选 GPU 加速需要兼容的 NVIDIA 驱动。独立英数训练和旧版神经网络训练需要支持 PyTorch CUDA 12.8 的 NVIDIA 显卡和驱动。普通字体的手动标注可以在没有训练模型的情况下使用。

在 PowerShell 中运行以下命令。已经下载源码时，先进入仓库根目录，从创建虚拟环境开始。

```powershell
git clone https://github.com/ShiKaXi/HandWriting.git
cd HandWriting
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\start.bat
```

首次使用可以先打开工作室，生成空白采集表或使用普通字体。以后可以直接双击 `start.bat`。若英数训练时提示找不到 CUDA，可运行 `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` 检查环境。需要手动标注时，也可执行 `.\.venv\Scripts\python.exe main.py --classic`。

## 安装墨忆 R4

### Mini 普通版和数学公式模型

推荐安装 R4 Mini 普通版。它覆盖 6,763 个汉字，支持静态照片和动态笔迹。可直接沿用原版 R4 的个人参考，无需下载标准版。压缩会影响部分字的分笔和墨迹。两个版本的生成结果可能不同。

**[百度网盘下载 R4 Mini 普通版、数学公式模型及字扩展](https://pan.baidu.com/s/1aQYfGOZKvEoDwHdgtKfYcg?pwd=pyiz)**　提取码 `pyiz`。请确认已获使用授权。

1. 下载完整的 `R4-Mini及数学公式模型-含字扩展` 文件夹，放在项目文件夹旁。阅读 `安装与使用范围.txt` 及三个模型目录中的 `NOTICE.md`。安装时请另留至少 2.3 GB 可用空间。
2. 关闭工作室，在项目根目录执行下面两条命令。若下载到了其他位置，请把第一条命令中的路径换成实际的 `shared_models` 目录。

```powershell
.\.venv\Scripts\python.exe tools\model_pack.py --install "..\R4-Mini及数学公式模型-含字扩展\shared_models" --variant mini
.\.venv\Scripts\python.exe tools\model_pack.py --variant mini
```

完整安装会校验 **450 个文件**，已包含字扩展。Mini 可与原版 R4 共存，安装工具不会覆盖已有的同版模型。只需公式功能时，见[只安装公式](MATHWRITING.md#只安装公式)。

| 启动方式 | 使用的汉字模型 |
| --- | --- |
| `start.bat` 或 `start_gpu.bat` | 恢复当前档案的版本选择。首次使用优先选择 Mini，仅安装原版时使用原版 |
| `start_ink_r4_mini.bat` 或 `start_ink_r4_mini_gpu.bat` | 指定 Mini 普通版，后者使用 GPU 加速 |
| `start_ink_r4.bat` | 指定已安装的原版 R4 |

### Mini 缺字推理

普通版 Mini 的基础字表包含 6,763 个汉字。装好字扩展后，工作室遇到表外汉字时，会结合本机字体的字形和当前档案的其他参考字，在本地生成墨迹。无需重训。标准版和独立模型命令行保持原有处理方式。

**旧版升级**　已安装 Mini 和公式基础包（447 个文件）的用户，请先更新工作室代码。模型只需从上方分享下载 `shared_models/ink-extension/` 整个目录（约 21 MB），保留目录层级。关闭工作室，在项目根目录执行以下命令。若下载到了其他位置，请将 `--install` 的路径换成实际的 `shared_models` 目录。升级后应校验通过 450 个文件。

```powershell
.\.venv\Scripts\python.exe tools\model_pack.py --install "..\R4-Mini及数学公式模型-含字扩展\shared_models" --variant extension
.\.venv\Scripts\python.exe tools\model_pack.py --variant mini
```

重新启动工作室，选择有个人参考的 Mini 档案，试写「山瞭喆」。预览下方会列出实际使用缺字推理或字体回退的字。没有安装扩展也可继续使用基础包。若本机字体也缺字，请先安装含该字的字体。推理结果不会写入个人样本。

### 本机笔记识别与单词拆字

从[发布页的网盘](https://github.com/ShiKaXi/HandWriting/releases/tag/v1.4.0)单独下载 `Windows-本机笔记识别`。把下载的文件夹放在软件目录旁，关闭工作室后，在软件目录运行以下命令。源码版请用虚拟环境中的 Python，并更新 `requirements-model.txt` 依赖。

```powershell
.\runtime\python.exe tools\model_pack.py --install "..\Windows-本机笔记识别\shared_models" --variant ocr
.\runtime\python.exe tools\model_pack.py --variant ocr
```

安装工具会校验 11 个文件，包括检测、行识别、手写字复核模型、字表和许可说明。该组件使用 PP-OCRv5、RapidOCR、基于 CASIA-HWDB1.1 的 Handwritten 复核模型与 ONNX Runtime。请保留随附许可。原有 Mini、公式和字扩展均无需替换。

- **整页笔记**　保持 AI 辅助关闭，在「训练笔迹」导入照片。核对页可筛选「只看英数」。英数默认不选，核对后再勾选保存。未安装识别组件时可手动框选。
- **单词拆字**　点「AI 单词拆字」，框住一个单词，核对拼写和重复字母，点「按此拆字」。此入口在本机处理，照片不会发送至云端。
- **少样本试写**　安装公式模型并确认至少一个清晰的英文字母后，即可在「展示与测试」试写全部 52 个大小写字母。预览区区分实写与推断，推断字形不会写入样本库。

### 数学公式试写

安装公式模型后，在「展示与测试」点「公式」，或输入 `$x²+y²=z²$`，再点「生成本地预览」。无需个人档案样本即可试写纯公式。混排时，中文正文使用当前档案的汉字模型。点「公式参考图」可让公式临时采用另一张本地手稿的风格。详见[语法、示例与命令行用法](MATHWRITING.md)。

### 原版 R4

**R4 标准版（原版）不再推荐下载。** 已安装的用户可继续使用。标准版不含 Mini 和数学公式模型。

[下载 R4 标准版模型权重及说明](https://pan.baidu.com/s/16Kr0x6XsHzCQeci9FsLrHA?pwd=hmnq)　提取码 `hmnq`。标准版需单独安装，请另留至少 13 GB 可用空间。

```powershell
.\.venv\Scripts\python.exe tools\model_pack.py --install "..\R4模型权重及说明\shared_models" --variant original
.\.venv\Scripts\python.exe tools\model_pack.py --variant original
```

没有模型也可以打开工作室、采集并复核字样、使用普通字体或独立训练英数。

**从墨忆 24、27 或 SDT 升级时**，在原档案里用已确认的样本重新点「开始训练」。R4 保存成对的 `inkr4-photo.npz` 和 `inkr4-photo.json` 或 `inkr4-ipad.npz` 和 `inkr4-ipad.json`。这些文件包含个人字形或轨迹，备份时请成对保存，切勿公开。

## CASIA 官方下载、授权与免责说明

- [CASIA 手写数据库官网](https://nlpr.ia.ac.cn/databases/handwriting/Home.html) · [官方数据下载](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) · [官方使用条件及商业授权申请联系方式](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)
- 中科院自动化所保留数据库样本的版权。按官网说明，学术研究下载自 2020 年起免填申请表，仍须遵守研究用途、使用范围及引用要求。商业使用须另行联系权利方取得相应许可。请以官网最新条款和你的书面许可为准。
- 以上入口提供 CASIA 原始数据库及授权信息。模型包与原始数据库分开管理。Git 仓库和网盘模型包均不提供 CASIA 原始数据库、原始笔迹副本或私人档案。
- 项目的代码许可和外部链接均不授予数据库或第三方模型的使用、商用或再分发权。使用者应自行核实来源、取得授权并遵守条款。项目方不保证第三方资源的可用性、适用性或授权范围，在适用法律允许范围内不对未经授权的下载、使用或传播承担责任。

## 第一次试写

尚未安装汉字模型时，请先[安装 R4 Mini 普通版](#安装墨忆-r4)。已安装原版 R4 的用户可直接按以下步骤试写。

1. 双击 `InkMemory.exe`（源码版用 `start.bat`）。在左下角新建练习档案，在「训练笔迹 → 模型多选」选择 R4 Mini，先只勾选「R4 Mini · 静态」，取消动态和英数项。已安装标准版的用户也可选择对应的静态项。
2. 勾选「另选汉字照片目录或平板单字清单」，点「开始训练」，选择 [examples/photo](examples/photo/) 目录。试动态版时只勾选所选版本的「动态」，选择 [examples/ipad/manifest.json](examples/ipad/manifest.json)。
3. 在「展示与测试」输入「山水」，点「生成本地预览」。可调整字号、字距和纸张，保存图片或导出 A4 PDF。未训练英数模型时，正文请先只输入汉字。公式内的英数可由公式模型生成。
4. 若要尝试 GPU 加速，关闭工作室后双击 `start_gpu.bat`，两种入口共用档案和个人参考。底栏显示实际推理设备，GPU 不可用时可回退到 CPU。鼠标悬停可查看原因。

**切换模型**　在常规入口左下角的「汉字模型」切换版本和输入类型。Mini 可沿用旧档案里的同类参考。新训练的 Mini 参考单独写入 `models/r4-mini/`，标准版参考保留在 `models/`。备份时请保留两处成对的 NPZ 和 JSON 文件。专用启动脚本固定使用指定版本。

**作者行模式** 会从当前档案前 40 句里已复核的平板记录学习字距、相对大小和起伏。没有可用整句时沿用默认排版。跨字连笔数来自实际标注，目前不生成跨字笔画。

## 采集自己的笔迹

| 方式 | 操作 |
| --- | --- |
| 纸笔 | 在「训练笔迹」点击「汉字表」或「英数表」，程序会在本机生成空白 PDF。按实际大小打印，填写后拍全四角，拖入照片，逐页核对并保存。英数连写和补写纸可按需生成。 |
| 平板 | 在「平板录入」下拉框选择可信局域网的网卡，用同一 Wi-Fi 下的平板扫码。同机录入可选本机。可选 40 句连写、汉字单字或英数符号。写完点保存，确认出现「电脑已存」。连写需在电脑上完成「复核整句」。 |
| 自选数据 | 勾选自选输入，静态选择以单字命名的 PNG 目录，动态选择单字 JSON 清单。格式见[示例说明](examples/README.md)。 |

**换设备先试笔**　扫码后在实际书写的设备上打开「试笔与支持列表」，从轻到重画线再抬笔。试笔不写入档案。可按设备或笔型筛选厂商配对资料，网页压感还取决于系统和浏览器。Apple Pencil (USB-C) 没有压力感应，手指、鼠标和只返回固定压力的设备不能用于动态采集。旧版平板笔迹仍可读取。

R4 动态、静态各需至少 4 个不同的有效汉字。建议继续补充样本。英数静态训练需集齐 100 种英文、数字和符号。可同时勾选多项，完成后从「汉字模型」切换试写。旧版「全部训练」会更新该档案的 `writer.pt`。更多说明见[模型说明](模型说明.md)。

**录入隐私**　首次启动只监听 127.0.0.1。局域网 HTTP 传输未加密，仅在可信网络使用。HTTPS 穿透需自备可信域名、证书和客户端，转发到本机 127.0.0.1 的指定端口。可在界面填写地址或设置 `PENCIL_PUBLIC_ORIGIN`。请勿分享二维码和链接，结束时点「停止」。换档案或关闭工作室也会关闭当前会话。

## 可选的第三方 AI

在「AI 设置」填写用户自行取得的 HTTPS 服务端点、API Key、视觉模型 ID 和上下文窗口。接口需兼容 OpenAI Chat Completions 并支持图片输入。点击「验证视觉并保存」会向该端点发送一张随机数字测试图。模型可用性、计费、数据保留和内容规则以用户所选服务商为准。

| 主动使用的功能 | 可能发送给服务商的数据 | 用途 |
| --- | --- | --- |
| 开启辅助后导入图片，或主动点「本次用 Flash 切字」 | 整页图片、笔记局部图、单字图和采集表标签 | 检查错格、识别笔记并定位文字 |
| 开启辅助后训练或导出 | 样本统计、缺字和训练指标 | 建议参数、解释结果、编写模型说明。训练和权重打包在本机完成 |
| 主动点「让 Flash 盲读」 | 单独裁出的手写答案图 | 对照预期文字，帮助复核误写。打开本地复核窗口不会发送图片 |
| 确认 AI 评估 | 当前试写图 | 检查基线、字距和重叠 |
| 使用手写助手 | 请求、所选提示、近期对话、目录条目、文件名、读取的内容和草稿 | 理解需求、调用本地工具、检查排版并导出 |

**可选的 DeepSeek Flash**　在「AI 设置」点「使用 DeepSeek 官方」可填入官方地址和模型 ID。可手动填写密钥，或留空使用进程环境变量 `DEEPSEEK_API`。环境变量仅用于官方端点的 `deepseek-flash`，不会写入配置文件或转给自定义服务。验证通过后，「本次用 Flash 切字」仅处理这次选中的图片。关闭 AI 辅助后，常规导入、训练和模型导出在本地进行，单次切字、盲读、试写评估和助手对话仍可单独发起。

**普通笔记识别**　开启 AI 辅助后可选「快速识别」或「精细识别」。官方 Flash 默认选用精细识别，会发送整页、分行、局部放大和切分图，每页最多发起 48 次识别请求，可能增加耗时和费用。复核时可调整切分、更正「□」后再导入。请先遮挡隐私信息。

示例请求可以写成「把附件里的短诗排到横线纸上。字高取行距的 70%，跟随纸张倾角，保留纸张明暗。先检查有没有压线，再导出 PNG。」有印刷正文时，可以指定「字高约为同一行正文的 90%」。发送前请确认所选附件与书写偏好。

## 本地数据与权限

- 默认档案的样本和模型保存在 `practice/`、`my_writing/` 和 `models/`，其他档案位于 `profiles/` 下的独立目录。默认工作目录为各档案下的 `output/工作室/`。请自行备份这些目录，避免将含有个人数据的目录提交到版本库。
- 默认档案的平板录入和复核数据位于 **pencil/recordings/** 和 **pencil/annotations/**，其他档案分别保存在各自目录。**tmp/** 下可能缓存个人特征，导出包、运行日志和临时文件也应保密。
- AI 配置位于 `%LOCALAPPDATA%\PaperInkStudio\handwriting-ai.json`。密钥用 Windows DPAPI 按当前账户加密，各笔迹档案共享连接配置。切换端点需要重新输入密钥。切勿把密钥写进代码、聊天、截图或问题报告。
- 默认使用**工作区内权限**。AI 可列出和读取当前模型目录及所选工作目录下的文件。区外列目录、读文件和分析图片分别请求许可。授权只对当前任务、路径和操作有效。拒绝会停止任务。已发给第三方的数据无法撤回。
- 「AI 设置」底部可更改工作目录。请只选择含有本次任务资料的文件夹。**完全访问权限**允许 AI 免确认浏览和读取当前 Windows 账户有权访问的本地文件，可能导致私人内容外发。只在当前窗口生效，切换档案、工作目录或连接配置后恢复默认权限。
- 权限检查位于应用工具层，不提供操作系统级进程隔离。AI 工具不能读取程序密钥配置目录、执行命令、删除文件或覆盖原件，只能在工作目录新建输出。请勿向助手提供来源不明的文件或未经授权的个人资料。

## 免责声明

- 请仅使用本人笔迹或已取得明确授权的样本、图片和文档。不得冒充他人、伪造签名或凭证、实施欺诈、违反学术诚信要求或侵犯他人隐私及知识产权。需要披露合成内容或 AI 使用情况时，请按适用规定如实标注。
- 笔迹拟合、字符识别、内容生成和定位均可能出错。请逐项核对文字、数字、公式和版面。生成结果不能用作身份认证、真实签名或原始书写事实的证明。
- 用户自行选择第三方服务并决定发送哪些资料。使用前请了解其隐私政策、数据处理方式、费用和服务条款。开发者不代理第三方服务，不审阅其输出，也无法控制或删除服务商已接收的数据。
- 本程序按现状提供。在适用法律允许的范围内，开发者不对准确性、适用性、第三方服务可用性或使用结果作保证。用户应对资料授权、输出核验及实际使用承担相应责任。本声明不排除法律规定不得免除的责任。

## 离线自检

安装依赖后可在项目目录执行以下检查。无需真实 API Key。录入测试使用本机回环地址，部分绘制测试需要 CUDA。

```powershell
.\.venv\Scripts\python.exe -m unittest discover
.\.venv\Scripts\python.exe -m tests.verify_install
.\.venv\Scripts\python.exe -m tests.verify_access
.\.venv\Scripts\python.exe -m tests.verify_profiles
.\.venv\Scripts\python.exe -m tests.verify_studio
```

安装 Mini 或原版 R4 后可在临时档案中用合成样本检查静态和动态试写。Mini 还会验证公式混排。第二条命令要求实际启用 GPU。最后一条单独验证英数训练，需要 PyTorch CUDA，可以在没有 R4 时运行。

```powershell
.\.venv\Scripts\python.exe -m tests.verify_models
.\.venv\Scripts\python.exe -m tests.verify_models --gpu
.\.venv\Scripts\python.exe -m tests.verify_models --mode latin
```

安装公式模型后，运行 `python -m tests.verify_mathwriting_studio` 可检查公式按钮、临时参考图和 PNG、PDF 导出。请使用项目虚拟环境。

可选的平板网页测试说明见[发布与校验](tools/README.md)。测试使用模拟笔事件，实际压感请在目标设备上试写。

## 源码目录

日常使用双击 `start.bat`，R4 加速预览用 `start_gpu.bat`。从命令行启动时，在项目根目录运行 `.\.venv\Scripts\python.exe main.py`，加 `--classic` 打开经典编辑器，加 `--notes` 打开手动框选。档案、模型和输出目录保持原位置。

| 位置 | 内容 |
| --- | --- |
| [handwriting/ui](handwriting/ui/) | 工作室、经典编辑器、平板面板和通用控件 |
| [handwriting/capture](handwriting/capture/) | 采集表、平板录入、笔记切分和识别 |
| [handwriting/training](handwriting/training/) | 样本核对、训练任务、英数模型和模型导出 |
| [handwriting/pen](handwriting/pen/) | 字形结构、笔画、笔压和运笔建模 |
| [handwriting/render](handwriting/render/) | 模型切换、笔迹生成、排版和 GPU 加速 |
| [handwriting/ink_extension](handwriting/ink_extension/) | Mini 表外汉字的字形提取、风格推理与缓存 |
| [handwriting/formula](handwriting/formula/) | 数学符号推理、公式解析与排版、整页参考图风格估计 |
| [handwriting/assistant](handwriting/assistant/) | AI 接口、文件访问权限和文档处理 |
| [handwriting/profiles.py](handwriting/profiles.py) | 本地档案管理与切换 |
| [inkmotion](inkmotion/) | 平板轨迹、字界对齐、绘制和字号换算 |
| [r4_cuda](r4_cuda/README.md) | 可选的 R4 GPU 计算代码与校验工具 |
| [pencil](pencil/) | 平板网页、采集服务和整句复核 |
| [tests](tests/) 和 [tools](tools/README.md) | 自动化测试、离线自检、独立模型安装和校验 |

## 代码与模型来源

- 公式模型使用 [Google Research MathWriting 2024](https://github.com/google-research/google-research/tree/master/mathwriting)。手写数据及其衍生内容适用 CC BY-NC-SA 4.0，源自维基百科的表达式适用 CC BY-SA 4.0。详见[来源与许可](MATHWRITING.md#来源与许可)。
- R4 训练数据来源为中科院自动化所 [CASIA 手写数据库](https://nlpr.ia.ac.cn/databases/handwriting/Home.html)。参见[数据库使用条件](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)及 Liu 等的 *CASIA online and offline Chinese handwriting databases*，ICDAR 2011。代码许可证不授予外部模型或数据的使用、商用或再分发权。

## 许可证

本项目原创代码按 [GNU Affero General Public License v3.0](LICENSE)（`AGPL-3.0-only`）授权。分发和修改时请遵守许可证要求。若修改本程序并通过网络向用户提供交互功能，请注意第 13 条关于向远程用户提供对应源代码的要求。

随附的开放字体与汉字笔画数据分别遵循其原始许可证。来源、修改说明和许可文本见 [assets/README.md](assets/README.md)。第三方依赖仍受各自许可证约束。
