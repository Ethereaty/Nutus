<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo-light.svg" width="136" alt="Nutus, a smiling amber flatworm with a motion trail">
  </picture>
</p>

<h1 align="center">Nutus</h1>
<p align="center"><strong>从俯拍录像测量淡水扁形动物的运动与姿态</strong></p>
<p align="center"><a href="#nutus-studio">可视化工作台</a> · <a href="#跑通示例">跑通示例</a> · <a href="能力与使用边界.md">测量边界</a> · <a href="README.md">English</a></p>

涡虫在原地弯曲、伸直，身体中心却可能几乎没动。Nutus 逐帧追踪每个培养皿中的一只动物，记录它的位置、轮廓和中线。

![合成示例中，涡虫在原地弯曲，蓝点标出形心，曲线显示弦弧比。](docs/bending.gif)

看蓝点和下方的曲线。在这段[合成录像](docs/figure-notes.md)的第 46 至 134 帧，形心起点和终点只相距 0.031 毫米，弦弧比却在 0.918 至 0.999 之间变化。

## 速度曲线会漏掉什么

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/measures-dark.svg">
    <img src="docs/assets/measures-light.svg" width="900" alt="A centroid path, the difference between two outlines, and the chord and arc of a curved midline">
  </picture>
</p>

形心轨迹告诉我们涡虫去了哪里。对比相邻帧的轮廓，可以看到身体局部的动作。等它蜷住不动，轮廓的变化也小了，这时还能从中线看出它弯曲的程度。

把中线两端的直线距离除以沿中线量出的长度，就得到动图里的弦弧比。中线笔直时，这个值为 1。身体弯曲时，它会变小。

### 在动物录像里，加入形状信息有助于识别蜷曲吗？

在[探索性分析](CAPABILITIES.md)中，34 只动物共提供了 88 个判读一致的时间窗。在运动和图像变化特征的基础上加入形状信息后，蜷曲识别的 ROC AUC 从 **0.825 提高到 0.936**。换用[更强的基线模型](能力与使用边界.md)后，AUC 增量的区间包含零。下方合成示例用来演示测量过程，无法复现动物研究。

## 跑通示例

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg">
    <img src="docs/assets/workflow-light.svg" width="900" alt="Calibrate the scale, confirm the wells, track each animal and inspect the report">
  </picture>
</p>

公开候选版 0.2.2rc2 附带合成双皿录像，已配好标尺和皿边。这个示例用于检查软件运行情况。研究使用的是 0.2.1 及独立归档，合成示例无法复现动物实验结果。

在解压目录中使用 Python 3.12。macOS 或 Linux 可以运行以下命令。Windows 可将首行的 python3.12 换成 py -3.12，后续解释器换成 .venv\Scripts\python.exe。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip check
.venv/bin/python verify.py
.venv/bin/python nutus.py run --config project.example.yaml
```

打开 `example-results/report.html`。参考环境下，每皿 181 帧，177 帧通过。逐帧读数在 `example-results/DSC_demo/measurements.csv`。空白表示缺测，不填零。重新运行要另设输出目录。

## Nutus Studio

安装依赖后，在 Nutus 目录运行下面的命令。浏览器会打开英文工作台，录像和结果都保存在本机。使用期间请保持终端开启。

```sh
.venv/bin/python nutus.py studio
```

Windows 用户把 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。

1. 点 **Open video** 选择录像。先设好标尺，再给每只动物画一个独立区域，填写或测量体长。
2. 点 **Preview** 检查前 60 帧。确认轮廓和标尺后，点 **Analyze full video**。预览和全片的标注分别保存，建议在全片上正式标注。
3. 在结果页选择区域，点 **Edit midline & tips**。拖动金色中线调整弯曲，按 Enter 保存关键帧。**Neighbors** 显示前后帧。**Check H/T** 提示方向可能不一致，需要对照录像判断。
4. **Tips CSV** 记录每一帧的标注状态，**Edited midlines CSV** 包含修正和建议的中线坐标。只需要人工确认的帧时，筛选后者的 `tip_status` 为 `manual`。原始 **Frame CSV** 和 **SQLite** 保持不变。

[用附带的合成录像试用工作台](docs/studio.md#try-the-bundled-recording) · [操作和快捷键](docs/studio.md#review-neighboring-frames)

## 处理新录像

同一段录像可以拍一只、两只或更多只。每只需要一个独立、不重叠的活动区域。区域应覆盖它能到达的范围。同一区域内多只动物相遇时，软件无法区分个体。

```sh
python nutus.py confirm --video animal.mov --manual --out confirm.html
```

用浏览器打开 `confirm.html`，按需反复添加区域。圆形和椭圆可拖动中心和边缘。矩形（New rectangle）点两个对角即可。沿不规则边界依次点选顶点后按 Finish polygon，允许内凹，边不能交叉。矩形保存为四边形。去掉 `--manual` 可从自动建议开始。

填写标尺，逐区确认典型体长，勾选最终确认并下载 `arenas.json`，放到工作目录后运行下方命令。无需预填数量。多边形不提供圆皿贴壁比例。

```sh
python nutus.py track --video animal.mov --arenas arenas.json --out clips/animal
```


1. 按 [英文说明](docs/guide.md) 标定并确认每个皿。用同一成像平面的已知距离，记录毫米每像素。不要套用示例标尺或背景。
2. 优先使用对齐的湿空皿背景。长期静止或贴壁会使录像估计的背景吸收虫体。先抽查原片再决定能否使用。
3. 运行 track 和 report_track.py，按皿核查低覆盖、连续短轮廓和贴边情况。length_mm 表示惯性椭圆长轴。补救位置不产生轮廓。快速模式只用于探索。
4. 运行 window 时按原记录填写 culture_group。只有确知来自研究培养群才填 study_culture。同属不能证明培养来源。混养来源的双皿需按皿分别运行窗口命令。
5. 原始影像、确认页、质检报告、运行日志和自有配置都可能包含本地标识或研究内容，请与代码分开存放。

## 离线复用

运行 `python nutus.py export --clip-dir example-results/DSC_demo --out demo.sqlite`，可按区域和原始帧号一起读取位置、掩膜、外轮廓和中线。详见[数据字典与相对凹陷深度示例](docs/reuse.zh.md)。

## 解释边界

默认窗口长 2.97 秒，采 15 个不同时间点。完整路径要求中间帧连续合格，净位移要求首尾合格。局部运动默认净移上限为 0.25 mm。侧立候选仅对声明为 Dugesia 或 Girardia 的样本开放，缺少同虫基线或匹配的光学壁带时仍不可判。分数不能替代新设备和新培养群上的人工验证。详见 [版本变化](CHANGELOG.md) 和 [行为清单](行为清单.md)。
