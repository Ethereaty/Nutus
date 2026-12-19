# Nutus 0.2.2rc2 快速上手

适合固定俯拍、每皿一只动物的录像。先用合成示例确认环境，再在自己的录像上检查皿边、标尺、分割和漏检。请将论文配套的 0.2.1 归档独立保存。

## 跑通示例

在解压目录中使用 Python 3.12。macOS 或 Linux 可以运行以下命令。Windows 可将首行的 python3.12 换成 py -3.12，后续解释器换成 .venv\Scripts\python.exe。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip check
.venv/bin/python verify.py
.venv/bin/python nutus.py run --config project.example.yaml
```

打开 `example-results/report.html`。参考环境下，每皿 181 帧，177 帧通过。逐帧读数在 `example-results/DSC_demo/measurements.csv`。空白表示缺测，不填零。重新运行要另设输出目录。

## 处理新录像

1. 按 [英文说明](docs/guide.md) 标定并确认每个皿。用同一成像平面的已知距离，记录毫米每像素。不要套用示例标尺或背景。
2. 优先使用对齐的湿空皿背景。长期静止或贴壁会使录像估计的背景吸收虫体。先抽查原片再决定能否使用。
3. 运行 track 和 report_track.py，按皿核查低覆盖、连续短轮廓和贴边情况。length_mm 表示惯性椭圆长轴。补救位置不产生轮廓。快速模式只用于探索。
4. 运行 window 时按原记录填写 culture_group。只有确知来自研究培养群才填 study_culture。同属不能证明培养来源。混养来源的双皿需按皿分别运行窗口命令。
5. 原始影像、确认页、质检报告、运行日志和自有配置都可能包含本地标识或研究内容，请与代码分开存放。

## 解释边界

默认窗口长 2.97 秒，采 15 个不同时间点。完整路径要求中间帧连续合格，净位移要求首尾合格。局部运动默认净移上限为 0.25 mm。侧立候选仅对声明为 Dugesia 或 Girardia 的样本开放，缺少同虫基线或匹配的光学壁带时仍不可判。分数不能替代新设备和新培养群上的人工验证。详见 [版本变化](CHANGELOG.md) 和 [行为清单](行为清单.md)。
