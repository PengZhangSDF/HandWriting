# 发布与校验

在仓库根目录使用 Python 3.13 运行以下命令。共享模型打包与安装脚本只用标准库。

```powershell
python tools/model_pack.py --source ..\shared_models --pack ..\HandWriting-r27-weights-only.zip
Get-FileHash ..\HandWriting-r27-weights-only.zip -Algorithm SHA256
python tools/model_pack.py --install ..\HandWriting-r27-weights-only.zip
python tools/model_pack.py
```

- **打包**只读取 [shared_models.sha256](shared_models.sha256) 列出的文件，逐个计算 SHA-256。输出 ZIP 必须放在仓库外。默认从本机 `shared_models/` 读取，用 `--source` 可指定另一份已授权的共享目录。个人档案和工作室的「导出模型」产物不能用于这里。
- **安装**核对 ZIP 内完整的文件名列表和每个文件的摘要，全部通过后才写入正式目录。已存在的 `shared_models/` 不会被覆盖。安装后重新启动程序。
- **检查**不带参数时逐文件校验本机安装。更换共享模型版本时，先独立核实来源、许可范围和内容，再更新对应摘要和版本信息。不要通过修改摘要来接受下载损坏的文件。
- **渲染代码**使用 [renderer.sha256](renderer.sha256) 独立记录公开版本的源码摘要。第 27 代加载时还会核对原始两代模型记录、参数、笔画数据和分组文件。修改渲染代码后，审阅改动，再运行 `python tools/renderer_manifest.py` 更新源码清单，并运行 `python -m tests.verify_models` 及相关单元测试。换行符按 LF 统一计算。
- **提交前**运行 `git diff --cached --stat` 和 `git diff --cached --check`，核对新增路径、样例和许可文本。模型包和校验旁文件单独保管。

## CASIA 独立导入

网盘 ZIP 只允许 32 个已审核的模型运行文件。打包器同时核对路径白名单和文件摘要，拒绝混入数据库、索引、逐样本缓存和个人档案。即使本机已安装 CASIA，也只能分享打包器生成的 ZIP 及对应说明和校验文件。旧版 34 文件的打包流程已停用，请勿分发旧包。

请先阅读 [CASIA 官方下载说明](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)、[授权条款与申请方式](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)和[本项目导入说明](../README.md)。项目许可证不授予数据或权重的再分发权。

安装 `requirements-model.txt` 后，从项目根目录用虚拟环境执行以下命令。只使用有权在本地使用的 SDT 中文训练集。原始 POT、特征包和离线图片不兼容。

```powershell
.\.venv\Scripts\python.exe -m tools.casia --install ..\CASIA_CHINESE.zip
.\.venv\Scripts\python.exe -m tools.casia
```

第一条命令也接受单独的 `train/data.mdb` 文件。导入器先校验固定版本训练库，再在临时目录按字符稳定排序生成索引。数据库与索引都通过 SHA-256 校验后，才安装到 `shared_models/ink24/casia/`。已安装时直接用第二条命令校验，工具不会覆盖已有目录。SDT 静态和动态不需要此步骤。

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
