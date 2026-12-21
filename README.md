# 纸上 · 手写工作室

> [!IMPORTANT]
> **[百度网盘下载模型权重及说明](https://pan.baidu.com/s/14MTZrI0SZPIju1YLZBpzcg?pwd=x1ak)**　提取码 `x1ak`　·　[查看安装步骤](#安装网盘模型包)
>
> 模型包不含 CASIA 数据库。安装后即可使用 SDT，纸上 · 墨忆（Ink Memory）24、27 还需单独导入已获授权的 CASIA 训练库。

在 Windows 上采集自己的笔迹、训练本地模型，将文字排到 A4 纸或图片上。仓库提供源代码、开放字体和字形资源、通用采集题目及 [8 个合成单字示例](examples/README.md)。个人档案、手写原稿和训练结果由用户在本地保存。

## 程序性质与 AI 服务声明

> **笔迹训练和试写在本机完成，第三方 AI 为可选功能。** 使用平板录入时，浏览器会把笔迹传给运行工作室的电脑。首次启动只监听本机地址。
>
> 安装依赖后，无需注册、提供 API Key 或连接外部 AI，即可在本机完成标准采集表处理、笔迹训练、试写、手动标注和导出。开发者不提供 AI 接口、代理或中转服务，不接收用户的请求、密钥、笔迹或生成结果。
>
> **使用可选的第三方 AI 功能时会发生数据传输。** 程序会按操作将相关内容从本机直接发送至用户配置的服务端点。若需要所有资料始终留在本机，请保持 AI 配置为空，使用本地功能。

## 能做什么

| 页面 | 用途 |
| --- | --- |
| 训练笔迹 | 按昵称管理独立档案，校正采集表的透视，切分并核对字样，复核平板连写字界，分项训练汉字和英数模型，导出个人模型包 |
| 展示与测试 | 试写中英文、数字和符号，调整字号、粗细、字距、行距、起伏、墨色和纸张，导出 PNG 或 A4 PDF，手动标注图片 |
| 运用字体 | 可选的 AI 助手可读取获准的图片、PDF、文本或 DOCX，调用本地模型排版，复核草稿，导出 PNG、JPG、PDF 或 TXT |
| AI 设置 | 连接用户自选的视觉服务，验证读图能力，管理辅助开关、各档案的工作目录和文件权限 |

## 安装与启动

推荐 Windows 10 或 11、64 位 Python 3.13（含 Tkinter）和 Git。采集表使用系统字体微软雅黑与 Consolas。当前神经网络训练及个人模型推理需要 NVIDIA 显卡和兼容 PyTorch CUDA 12.8 的驱动。普通字体的手动标注可以在没有训练模型的情况下使用。

在 PowerShell 中运行以下命令。已经下载源码时，先进入仓库根目录，从创建虚拟环境开始。

```powershell
git clone https://github.com/PengZhangSDF/HandWriting.git
cd HandWriting
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\start.bat
```

首次使用可以先打开工作室，生成空白采集表或使用普通字体。以后可以直接双击 `start.bat`。若训练时提示找不到 CUDA，可运行 `.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` 检查环境。需要手动标注时，也可执行 `.\.venv\Scripts\python.exe main.py --classic`。

## 安装网盘模型包

从[百度网盘「模型权重及说明」](https://pan.baidu.com/s/14MTZrI0SZPIju1YLZBpzcg?pwd=x1ak)（提取码 `x1ak`）下载 **HandWriting-r27-weights-only.zip**，压缩约 729 MB，解压约 834 MB。包内是共享权重、训练统计、版本记录、分组信息和 SDT 标准字图。**Git 仓库和网盘包均不提供 CASIA 原始笔迹、轨迹数据库、记录索引或样本缓存。** 请先确认你有权使用相应模型。

| 本机已有内容 | 可以使用的功能 |
| --- | --- |
| 源码和依赖 | 采集、复核、普通字体排版、独立英数训练 |
| 再安装共享模型包 | SDT 静态和动态训练、试写，无需另装 CASIA |
| 再导入获授权的 CASIA 训练库 | 纸上 · 墨忆 24、27 的静态和动态训练、试写 |

关闭工作室，把 ZIP 放到项目文件夹旁，在项目根目录执行以下命令。

```powershell
.\.venv\Scripts\python.exe tools\model_pack.py --install ..\HandWriting-r27-weights-only.zip
.\.venv\Scripts\python.exe tools\model_pack.py
```

安装工具按[文件清单](tools/shared_models.sha256)核对 32 个文件的名称和 SHA-256，全部通过后生成 `shared_models/`。已安装旧版时，请先备份本机资料。若当前目录通过上述第二条校验命令，无需重复安装。不要上传整个安装目录或工作室导出的个人模型包。

## CASIA 官方下载、授权与免责说明

- [CASIA 手写数据库官网](https://nlpr.ia.ac.cn/databases/handwriting/Home.html) · [官方数据下载](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) · [官方使用条件及商业授权申请联系方式](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)
- 中科院自动化所保留数据库样本的版权。按官网说明，学术研究下载自 2020 年起免填申请表，仍须遵守研究用途、使用范围及引用要求。商业使用须另行联系权利方取得相应许可。请以官网最新条款和你的书面许可为准。
- 本项目提供代码和本地导入工具。项目的代码许可、网盘包和外部链接均不授予数据库或第三方模型的使用、商用或再分发权。使用者应自行核实来源、取得授权并遵守条款。项目方不保证第三方资源的可用性、适用性或授权范围，在适用法律允许范围内不对未经授权的下载、使用或传播承担责任。

### 仅在使用墨忆 24、27 时导入

两个版本在训练和试写时都需要在线手写轨迹。这里的“在线”指记录笔尖运动过程，运行时读取本机文件。**官网原始 POT、特征包和离线字图不能直接导入。** 本版匹配 [SDT 项目数据准备说明](https://github.com/dailenson/SDT#readme) 中的中文训练集格式。请在授权范围内自行取得匹配的 `CASIA_CHINESE.zip`，或使用其中的 `train/data.mdb`。没有相应许可或匹配文件时，请使用 SDT 模式。

关闭工作室，另留至少 8 GB 空间。将已获授权的文件放在项目文件夹旁，运行以下命令。若已有解压的训练库，把第一条命令的 ZIP 路径换成对应的 `data.mdb` 路径。

```powershell
.\.venv\Scripts\python.exe -m tools.casia --install ..\CASIA_CHINESE.zip
.\.venv\Scripts\python.exe -m tools.casia
```

导入工具只复制训练库，校验后在本机生成索引。若已有完整数据库和索引，只需运行第二条命令。通过后重启工作室。禁止把 `shared_models/ink24/casia/`、`tmp/` 中的样本缓存或原始数据随项目分发。

## 第一次试写

1. 在左下角新建一个练习档案，进入「训练笔迹」。在「模型多选」只勾选「SDT · 静态」，取消默认勾选的动态和英数项。已另行导入轨迹库时，也可选「纸上 · 墨忆 27（静态）」。
2. 勾选「另选汉字照片目录或平板单字清单」，点「开始训练」，选择 [examples/photo](examples/photo/) 目录。要试动态版，改选相应模型的动态版并选择 [examples/ipad/manifest.json](examples/ipad/manifest.json)。
3. 完成后打开「展示与测试」，输入「山水」，点击「生成本地预览」。可调整字号、字距和纸张，保存图片或导出 A4 PDF。没有训练英数模型时，请先只输入汉字。
4. 第 27 代还可双击 `start_gpu.bat` 试用 CUDA 加速预览，两个入口共用档案和模型。GPU 计算可能使少量边缘像素不同。

## 采集自己的笔迹

| 方式 | 操作 |
| --- | --- |
| 纸笔 | 在「训练笔迹」点击「汉字表」或「英数表」，程序会在本机生成空白 PDF。按实际大小打印，填写后拍全四角，拖入照片，逐页核对并保存。英数连写和补写纸可按需生成。 |
| 平板 | 在「平板录入」下拉框选择可信局域网的网卡，用同一 Wi-Fi 下的平板扫码。同机录入可选本机。可选 40 句连写、汉字单字或英数符号。写完点保存，确认出现「电脑已存」。连写需在电脑上完成「复核整句」。 |
| 自选数据 | 勾选自选输入，静态选择以单字命名的 PNG 目录，动态选择单字 JSON 清单。格式见[示例说明](examples/README.md)。 |

**换设备先试笔**　扫码后在实际书写的设备上打开「试笔与支持列表」，从轻到重画线再抬笔。试笔不写入档案。可按设备或笔型筛选厂商配对资料，网页压感还取决于系统和浏览器。Apple Pencil (USB-C) 没有压力感应，手指、鼠标和只返回固定压力的设备不能用于动态采集。旧版平板笔迹仍可读取。

第 24 和 27 代各需至少 4 个不同的有效汉字，SDT 至少 2 个，建议继续补充更多样本。英数静态训练需集齐 100 种英文、数字和符号。可同时勾选多项，完成后从「汉字模型」切换试写。旧版「全部训练」会更新该档案的 `writer.pt`。更多说明见[模型说明](模型说明.md)。

**录入隐私**　首次启动只监听 127.0.0.1。局域网 HTTP 传输未加密，仅在可信网络使用。HTTPS 穿透需自备可信域名、证书和客户端，转发到本机 127.0.0.1 的指定端口。可在界面填写地址或设置 `PENCIL_PUBLIC_ORIGIN`。请勿分享二维码和链接，结束时点「停止」。换档案或关闭工作室也会关闭当前会话。

## 可选的第三方 AI

在「AI 设置」填写用户自行取得的 HTTPS 服务端点、API Key、视觉模型 ID 和上下文窗口。接口需兼容 OpenAI Chat Completions 并支持图片输入。点击「验证视觉并保存」会向该端点发送一张随机数字测试图。模型可用性、计费、数据保留和内容规则以用户所选服务商为准。

| 主动使用的功能 | 可能发送给服务商的数据 | 用途 |
| --- | --- | --- |
| 开启辅助后导入图片 | 整页图片、笔记局部图、单字图和采集表标签 | 检查错格、识别笔记并定位文字 |
| 开启辅助后训练或导出 | 样本统计、缺字和训练指标 | 建议参数、解释结果、编写模型说明。训练和权重打包在本机完成 |
| 确认 AI 评估 | 当前试写图 | 检查基线、字距和重叠 |
| 使用手写助手 | 请求、所选提示、近期对话、目录条目、文件名、读取的内容和草稿 | 理解需求、调用本地工具、检查排版并导出 |

**普通笔记识别**　开启 AI 辅助后，默认使用「快速识别」。选择「精细识别」会额外发送局部原图、放大图和切分图，分区查漏并复查字界，每页最多发起 48 次请求，可能增加耗时和费用。标准采集表的处理方式不变。复核时可选「只看未识别」，右键更正「□」后才能导入。请先遮挡隐私信息。

关闭训练页的 AI 辅助并保存后，导入、训练和模型导出恢复本地处理。视觉验证、试写评估和助手对话仍可单独发起。界面的蓝色说明标明 AI 用途，绿色说明标明本地处理。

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

安装共享模型包后可单独验证 SDT。完整的六种汉字模式及第 27 代加速预览另需已导入的 CASIA 训练库。以下检查会在临时档案中生成合成输入、训练并重新加载个人配置。

```powershell
.\.venv\Scripts\python.exe -m tests.verify_models --mode sdt-photo --mode sdt-ipad
.\.venv\Scripts\python.exe -m tests.verify_models
.\.venv\Scripts\python.exe -m tests.verify_models --gpu --mode ink27-ipad --mode ink27-photo
.\.venv\Scripts\python.exe -m tests.verify_models --mode latin
```

可选的平板网页测试说明见[发布与校验](tools/README.md)。测试使用模拟笔事件，实际压感请在目标设备上试写。

## 源码目录

日常使用双击 `start.bat`，第 27 代加速预览用 `start_gpu.bat`。从命令行启动时，在项目根目录运行 `.\.venv\Scripts\python.exe main.py`，加 `--classic` 打开经典编辑器，加 `--notes` 打开手动框选。档案、模型和输出目录保持原位置。

| 位置 | 内容 |
| --- | --- |
| [handwriting/ui](handwriting/ui/) | 工作室、经典编辑器、平板面板和通用控件 |
| [handwriting/capture](handwriting/capture/) | 采集表、平板录入、笔记切分和识别 |
| [handwriting/training](handwriting/training/) | 样本核对、训练任务、英数模型和模型导出 |
| [handwriting/pen](handwriting/pen/) | 字形结构、笔画、笔压和运笔建模 |
| [handwriting/render](handwriting/render/) | 模型切换、笔迹生成、排版和 GPU 加速 |
| [handwriting/assistant](handwriting/assistant/) | AI 接口、文件访问权限和文档处理 |
| [handwriting/profiles.py](handwriting/profiles.py) | 本地档案管理与切换 |
| [inkmotion](inkmotion/) | 墨忆 24、27 和 SDT 的训练与推理引擎 |
| [pencil](pencil/) | 平板网页、采集服务和整句复核 |
| [tests](tests/) 和 [tools](tools/README.md) | 自动化测试、离线自检、模型打包、数据导入和校验 |

## 代码与模型来源

- SDT 代码及相关 Transformer 声明见[第三方说明](inkmotion/sdt_vendor/NOTICE.md)。外部预训练权重与字图的使用和再分发以各自授权为准。
- 轨迹数据来源为中科院自动化所 [CASIA 手写数据库](https://nlpr.ia.ac.cn/databases/handwriting/Home.html)。参见[数据库使用条件](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)及 Liu 等的 *CASIA online and offline Chinese handwriting databases*，ICDAR 2011。代码许可证不授予外部模型或数据的使用、商用或再分发权。

## 许可证

本项目原创代码按 [GNU Affero General Public License v3.0](LICENSE)（`AGPL-3.0-only`）授权。分发和修改时请遵守许可证要求。若修改本程序并通过网络向用户提供交互功能，请注意第 13 条关于向远程用户提供对应源代码的要求。

随附的开放字体与汉字笔画数据分别遵循其原始许可证。来源、修改说明和许可文本见 [assets/README.md](assets/README.md)。第三方依赖仍受各自许可证约束。
