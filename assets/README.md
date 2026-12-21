# 汉字笔画与开放字体来源

## 逐笔模型

汉字结构数据取自 [hanzi-writer-data 2.0.1](https://registry.npmjs.org/hanzi-writer-data/-/hanzi-writer-data-2.0.1.tgz)，上游为 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)。下载包 SHA-1 为 `09ce12eb1c47d86aeb33313e622f17ba5cbac1ad`。2026-12-14 将 9,574 个汉字的笔画中心线单独提取为 `medians.json.gz` 中的 `paths`，未保留字形轮廓或释义。

Copyright (C) 1999 Arphic Technology Co., Ltd. 数据及上述修改按 [Arphic Public License](ARPHICPL.TXT) 提供。原始许可全文与文件内的修改声明一并保留。

## 第四版部件数据

`decomposition.json.gz` 来自 [Make Me a Hanzi 的 dictionary.txt](https://github.com/skishore/makemeahanzi/blob/master/dictionary.txt)。2026-12-15 只保留与本目录笔画库匹配的 9,574 个字及其结构描述序列和逐笔归属，按字符索引，未保留读音和释义。部件归属不明确时保留空值，由模型按整字处理。

原始字典 SHA-256 为 `744bb05d5b0742e9ee35c37791f94d56a173349b3367569e7ca11e510364d203`。修改后的数据 SHA-256 为 `926990c11940e29f3901aa2a73410dbdb57c602bb54270bb6ccd02ab57a00e36`。依照 LGPL-3.0-or-later 分发，见[上游声明](Decomposition-COPYING.txt)、[Unicode 声明与 LGPLv3](Decomposition-LGPL.txt) 和 [GPLv3 全文](GPL-3.0.txt)。笔画中心线沿用上述 Arphic 许可。

## 图像变形模型

用于本地字形渲染。各字体版权信息及 SIL Open Font License 1.1 全文见本目录对应的 OFL.txt。

- long-cang.ttf 由 @fontsource/long-cang 5.3.1 的 chinese-simplified-400-normal.woff 解压得到。https://github.com/googlefonts/longcang
- ma-shan-zheng.ttf 由 @fontsource/ma-shan-zheng 5.3.2 的同名简体中文子集解压得到。https://github.com/google/fonts/tree/main/ofl/mashanzheng
- zhi-mang-xing.ttf 由 @fontsource/zhi-mang-xing 5.3.1 的同名简体中文子集解压得到。https://github.com/google/fonts/tree/main/ofl/zhimangxing
- patrick-hand.ttf 从 Google Fonts 下载，https://fonts.gstatic.com/s/patrickhand/v25/LDI1apSQOAYtSuYWp8ZhfYe8XsLO.ttf

旧模型用 Long Cang 提供汉字轮廓，Patrick Hand 提供英文和数字轮廓。其余两款中文字体用于训练风格变化。仅当主字体没有某个字符时才使用本机 Noto Sans SC 的轮廓，仍经过神经网络。没有随程序分发系统字体。
