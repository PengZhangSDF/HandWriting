# SDT 代码来源

本目录包含 [dailenson/SDT](https://github.com/dailenson/SDT) 的部分实现。Copyright (c) 2023 Gang Dai。许可全文见 [MIT License](LICENSE)。

本项目改用包内相对导入，调整索引处理和编码器初始化，加载已有权重时不下载额外的 ResNet 权重。`loss.py` 仅保留轨迹与落笔状态的损失函数。工作室的图像适配、动态轨迹监督和本地档案管理在本目录之外实现。

`transformer.py` 基于 PyTorch Transformer 的修改实现，包含与 [DETR](https://github.com/facebookresearch/detr/blob/main/models/transformer.py) 相同的代码。Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved. 参见 [PyTorch BSD 声明](PyTorch-BSD.txt) 和 [Apache License 2.0](Apache-2.0.txt)。

相关论文为 Dai 等的 [Disentangling Writer and Character Styles for Handwriting Generation](https://openaccess.thecvf.com/content/CVPR2023/html/Dai_Disentangling_Writer_and_Character_Styles_for_Handwriting_Generation_CVPR_2023_paper.html)，CVPR 2023。

上述许可针对代码。网盘模型包中的 SDT 预训练权重和标准字图适用相应授权条件。CASIA 数据库须另行取得，见[官方下载](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)与[使用条款](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)。
