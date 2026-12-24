# 发布与校验

## 安装与校验

**[百度网盘下载 R4 Mini 普通版、数学公式模型及字扩展](https://pan.baidu.com/s/1aQYfGOZKvEoDwHdgtKfYcg?pwd=pyiz)**　提取码 `pyiz`

完整包约 2.13 GB，安装后应校验通过 450 个文件。请先阅读[模型安装说明](../README.md#安装墨忆-r4)和随包 `NOTICE.md`。使用 Python 3.13 在项目根目录运行。安装工具仅依赖标准库。

```powershell
python tools/model_pack.py --install "..\R4-Mini及数学公式模型-含字扩展\shared_models" --variant mini
python tools/model_pack.py --variant mini
python tools/model_pack.py --variant extension
python tools/model_pack.py --variant math
```

| 选项 | 校验范围 |
| --- | --- |
| `--variant mini` | Mini 普通版清单内 437 个文件，加清单本身、启用配置、布局和 7 个公式文件，共 447 个。有 `ink-extension/` 时同时校验其中 3 个文件，共 450 个 |
| `--variant extension` | 只安装或校验 Mini 字扩展的 `model.json`、`weights.pt` 与 `NOTICE.md` |
| `--variant math` | 公式推理的 6 个参数文件与 `NOTICE.md`，可单独安装 |
| `--variant ocr` | 仅处理本机笔记识别的 3 个 ONNX 文件、2 份字表及 6 份许可与说明，共 11 项 |
| `--variant original` | 原版 R4 的 14,063 个文件，独立安装和校验 |

已安装旧版 Mini 和公式基础包（447 个文件）的用户可[仅补装字扩展](../README.md#mini-缺字推理)，无需重装基础包。请将 `--install` 指向包含 `ink-extension/` 的 `shared_models` 目录。

不指定版本时，安装工具检查来源目录，校验工具检查本机安装。两版都存在时优先检查 Mini。程序根据[固定版本与摘要](../handwriting/model_catalog.py)验证清单，再逐项复制和计算 SHA-256。不会复制清单外的模型、数据库、个人笔迹或缓存。

全新安装在临时目录核实后生效。已有其他版本时，只添加缺少的组件，复用校验一致的布局、公式和字扩展目录。同版存在时请先执行校验。修复前关闭工作室，备份并移走出错的模型目录和对应启用配置。请勿删除自己的笔迹档案。

- R4 标准版（原版）不再推荐下载，仍保留[下载链接和安装说明](../README.md#原版-r4)。
- [公式使用和许可](../MATHWRITING.md) · [CASIA 官方下载及授权](../README.md#casia-官方下载授权与免责说明) · [离线自检](../README.md#离线自检) · [GPU 校验](../r4_cuda/README.md)
- 提交前检查 `git diff --cached --stat` 和 `git diff --cached --check`，禁止将本地模型、原始数据或个人导出包提交到 Git。

## 构建 Windows x64 便携版

在干净的 Windows 10 或 11 x64 环境中安装官方 Python 3.13（含 Tcl/Tk）和 .NET Framework 4.x。按项目说明建立 `.venv`，安装 `requirements-model.txt`，并使用独立目录存放 CPU 版 PyTorch。构建脚本从 Git 跟踪文件中选取运行代码和公开样例，使用当前虚拟环境的依赖、基础 Python 运行时及 CPU 版 PyTorch。请勿在含私人修改的环境中制作发行包。

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu --target tmp\cpu torch==2.9.1+cpu
.\.venv\Scripts\python.exe tools\windows\build.py --cpu tmp\cpu
```

将 `dist` 中的 ZIP 解压到空目录。运行 `.\runtime\python.exe -m tools.windows.check` 可诊断运行环境，`.\InkMemory.exe --check` 用于检查 EXE 入口。发布前核对归档文件名和内容、检查 SHA-256，并在解压目录单独安装模型验证推理。请只发布原始 ZIP，切勿将验证后的档案和权重重新打包。

## 可选的平板网页测试

使用 Node.js 和 Playwright Chromium。只测试网页时可以在项目目录运行以下命令。首次安装测试工具需要联网。测试脚本仅在本机启动服务，在临时目录使用模拟笔迹。

```powershell
.\.venv\Scripts\Activate.ps1
npm install --no-save --no-package-lock playwright-core
npx playwright-core install chromium
node pencil/verify.cjs
node pencil/verify_studio.cjs
```

已有 Chromium 时可将环境变量 `CHROME_BIN` 设为浏览器可执行文件路径。模拟测试不能确认具体笔型和浏览器组合是否支持压感。
