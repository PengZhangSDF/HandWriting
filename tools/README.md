# 发布与校验

在仓库根目录使用 Python 3.13 运行以下命令。打包与安装脚本只用标准库。

```powershell
python tools/model_pack.py --source ..\shared_models --pack ..\HandWriting-shared-r27.zip
Get-FileHash ..\HandWriting-shared-r27.zip -Algorithm SHA256
python tools/model_pack.py --install ..\HandWriting-shared-r27.zip
python tools/model_pack.py
```

- **打包**只读取 [shared_models.sha256](shared_models.sha256) 列出的文件，逐个计算 SHA-256。输出 ZIP 必须放在仓库外。默认从本机 `shared_models/` 读取，用 `--source` 可指定另一份已授权的共享目录。个人档案和工作室的「导出模型」产物不能用于这里。
- **安装**核对 ZIP 内完整的文件名列表和每个文件的摘要，全部通过后才写入正式目录。已存在的 `shared_models/` 不会被覆盖。安装后重新启动程序。
- **检查**不带参数时逐文件校验本机安装。更换共享模型版本时，先独立核实来源、许可范围和内容，再更新对应摘要和版本信息。不要通过修改摘要来接受下载损坏的文件。
- **渲染代码**使用 [renderer.sha256](renderer.sha256) 独立记录公开版本的源码摘要。第 27 代加载时还会核对原始两代模型记录、参数、笔画数据和分组文件。修改渲染代码后，审阅改动，再运行 `python tools/renderer_manifest.py` 更新源码清单，并运行 `python verify_models.py` 及相关单元测试。换行符按 LF 统一计算。
- **提交前**运行 `git diff --cached --stat` 和 `git diff --cached --check`，核对新增路径、样例和许可文本。模型包和校验旁文件单独保管。
