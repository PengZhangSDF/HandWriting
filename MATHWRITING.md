# 数学公式手写推理

工作室把行内或独立公式排成手写笔迹，支持 229 类数学符号、常见 Unicode 写法和部分 LaTeX 命令。输入的是公式文本。模型不会解题、判定等式是否成立或从参考图识别题目。

## 第一次试写

[安装 Mini 普通版和公式模型](README.md#安装墨忆-r4)后，打开「展示与测试」，点「公式」载入示例，再点「生成本地预览」。纯公式可直接使用共享字形，无需录入个人笔迹。试试把下面几行粘贴到工作室。

```text
$x²+y²=z²$
$\frac{1}{2}+\sqrt{x}$
$\sum_{k=1}^{n}k=\frac{n(n+1)}{2}$
$\int_0^1 x^2 dx=\frac{1}{3}$
$A=\begin{pmatrix}2&1\\-1&0\end{pmatrix}$
```

默认开启「自动识别公式」。直接粘贴 `x^2+y^2=z^2` 或常用 LaTeX 算式，先核对浅绿色高亮和公式数量。若普通文字被误判，可关闭自动识别，手动用 `$…$` 指定行内公式，用 `$$…$$` 或 `\[…\]` 指定独立公式。独立公式可以跨行输入，例如下面的矩阵。

```text
$$
A=\begin{pmatrix}1&2\\3&4\end{pmatrix}
$$
```

有汉字参考时可输入 `求和$\sum_{k=1}^{n}k$`。正文使用当前档案，中文放在美元符号外。多字符上下标用花括号。超长公式请拆开。程序使用内置排版器，遇到不支持的命令会提示修改。

## 选择参考笔迹

- **当前档案**　公式可以参考汉字、英数或两者。只有汉字参考时，公式内的英数与运算符由共享模型生成。正文英文字母可用已核对字母和公式模型推断，完整英数训练仍需 100 种字符。
- **公式参考图**　选择一张有几行清晰笔迹的图片，程序在本机估计风格，至少需要 5 个可用笔迹区域。选图不会修改档案或保存原图。临时风格只影响本次工作室预览中的公式。
- **恢复档案**　点「清除参考图」或切换档案。更换参考后请重新生成预览，再导出 PNG 或 PDF。保存和导出始终使用当前显示的预览。
- **可选 AI 功能**　公式预览可完全离线运行。主动使用 AI 评估预览或向助手发送资料时，相关内容会发至所选服务商，详见[隐私说明](README.md#可选的第三方-ai)。

## 只安装公式

**[百度网盘下载 R4 Mini 普通版、数学公式模型及字扩展](https://pan.baidu.com/s/1aQYfGOZKvEoDwHdgtKfYcg?pwd=pyiz)**　提取码 `pyiz`

已安装 Mini 完整包的用户可以直接试写。原版 R4 包不含公式模型。只需公式时，从上述分享下载完整的 `shared_models/mathwriting/` 目录，保留目录层级并阅读其中的 `NOTICE.md`。

在项目根目录执行以下命令。`--install` 指向 `shared_models`，`--variant math` 只安装和校验其中的公式文件。

```powershell
.\.venv\Scripts\python.exe tools\model_pack.py --install "..\R4-Mini及数学公式模型-含字扩展\shared_models" --variant math
.\.venv\Scripts\python.exe tools\model_pack.py --variant math
```

`shared_models/mathwriting/` 下包含轨迹 `trajectory.npz`、基础排版 `layout.json`、风格迁移 `transfer.json`、字距 `rhythm.json`、复合结构 `structure.json`、整页特征 `page.npz` 和许可说明 `NOTICE.md`。公式参数由档案共用，导出个人模型时不会附带。

## 命令行生成 PNG

在项目根目录执行，公式无需美元符号。下面第一条使用公共字形，第二条使用仓库的合成字参考。输出文件必须是新文件。

```powershell
.\.venv\Scripts\python.exe -m tools.write_math 'x²+y²=z²' --out output\formula.png
.\.venv\Scripts\python.exe -m tools.write_math '\frac{1}{2}+\sqrt{x}' --refs examples\photo --out output\formula-ref.png
```

将 `--refs examples\photo` 换成 `--page "手稿.png"` 可改用整页手稿。两者只选一个。命令行生成不需要汉字权重、工作室档案或 CUDA。独立调用示例见 [tools/write_math.py](tools/write_math.py)。

## 来源与许可

**公式模型使用中国科学院自动化研究所的 CASIA-HWDB 和 CASIA-OLHWDB 训练。** [官方下载](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) · [使用条件及授权申请](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)。参考 C.-L. Liu 等，*CASIA online and offline Chinese handwriting databases*，ICDAR 2011。

轨迹和布局来源包括 Google Research 的 [MathWriting 2024](https://github.com/google-research/google-research/tree/master/mathwriting) 真人手写符号与公式，经过轨迹重采样、聚合和排版拟合。手写数据及其衍生内容依照 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 使用。源自维基百科的表达式归功于其贡献者，适用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。请保留署名并遵守各自的相同方式共享要求。

工作室推理无需原始训练库。请以随包 `NOTICE.md` 与实际授权为准。组合模型限获授权的本机非商业研究，代码许可不授予第三方数据或模型的商用及再分发权。
