# 发布与校验

## 在本机安装 R4

**[百度网盘下载 R4 模型权重及说明](https://pan.baidu.com/s/16Kr0x6XsHzCQeci9FsLrHA?pwd=hmnq)**　提取码 `hmnq`　·　[完整安装步骤](../README.md#安装墨忆-r4)

将 `R4模型权重及说明` 文件夹完整下载到项目文件夹旁，先阅读 `安装与使用范围.txt` 和 `shared_models/IM-S1-R4/NOTICE.md`。在项目根目录使用 Python 3.13 执行以下命令，安装工具只用标准库。请勿转发模型、个人档案或导出包。

```powershell
python tools/model_pack.py --install "..\R4模型权重及说明\shared_models"
python tools/model_pack.py
```

- 如果下载到其他位置，请把路径换成 `shared_models` 目录的实际路径。工具先核对 `IM-S1-R4/files.json` 的固定 SHA-256 和版本，再逐个复制并核对清单内 14,060 个文件以及清单本身、启用配置和布局配置。其他文件不参与复制。
- 全部校验通过后才会将临时文件夹改名为 `shared_models`。目标已存在时不会覆盖。升级前请关闭工作室，备份并移走旧目录。
- 不带参数时只校验本地安装的所需文件。检查失败时，请从可信来源恢复相应版本。安装工具不会下载文件、导入原始数据或上传资料。
- R4 使用中国科学院自动化研究所的 CASIA-OLHWDB 和 CASIA-HWDB 训练，推理时无需原始数据库。[官方下载与授权入口](../README.md#casia-官方下载授权与免责说明)。
- 提交前运行 `git diff --cached --stat` 和 `git diff --cached --check`，逐项核对新增路径、样例和许可文本。参阅[离线自检](../README.md#离线自检)与 [GPU 校验](../r4_cuda/README.md)。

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
