# Nutus 离线数据复用

## 先试一个自定义指标

在 Nutus 根目录中，选取一段已经用 `track` 或 `run` 处理完的录像目录。保留其中的 `tracker/`、`geometry/`。若使用项目自带的合成示例，先按[快速入门](../QUICKSTART.zh.md)生成 example-results。

```sh
python nutus.py export --clip-dir example-results/DSC_demo --out demo.sqlite
python examples/read_reuse.py demo.sqlite > relative_depth.csv
```

第一条命令生成单个数据库，已有同名文件会被拒绝。第二条命令只需数据库、读取脚本、Python、NumPy 和 OpenCV，重定向时请使用新的 CSV 文件名。没有追踪目录时，单靠 measurements.csv 无法还原形态。

相对凹陷深度沿用 `src/extract_c20.py` 中逐帧 `defect_depth` 的定义。取面积最大的外轮廓，以 OpenCV 返回的最深凸包缺陷值除以 256 得到像素深度，再除以该帧的惯性椭圆长轴 `major_px`。结果无量纲。有效轮廓未检测到凹陷时记 0。缺轮廓、分母无效或计算出错时该值留空，原因见 `depth_status`。这项示例只重算逐帧形态量，不复现行为分类或整窗汇总。

## 对齐个体、时间与位置

每个数据库对应一段录像，`samples` 中用 `(arena, source_frame)` 唯一定位一条记录。每区一只。若已知跨录像的个体身份，可用 `--animals animals.json` 指定映射，例如 `{"arena_01":"worm-17","arena_02":"worm-23"}`。同一录像内编号不能重复，未指定的为 NULL。跨录像合并时核对实验台账、原始文件指纹和个体编号。不同录像中同名区域可能对应不同个体。

默认保留所有区域、所有已追踪的时点，包括检测失败的时点。可重复传入 `--arena 区域名` 选择部分区域。大录像可加 `--every 10` 保留每区第 0、10、20… 条追踪记录。快速模式原本已跳帧，再抽取时仍以记录序号计数。实际间隔请读取 `time_s` 和 `source_frame`。被跳过的时点没有行，已采样但不可测的时点保留行和缺失原因。

在 Nutus 根目录用 Python 取一个时点，示例用合成录像的第 46 号源帧。

```python
from examples.read_reuse import open_data, metadata, decode

with open_data("demo.sqlite") as db:
    info = metadata(db)
    row = db.execute(
        "SELECT * FROM samples WHERE arena=? AND source_frame=?",
        ("arena_01", 46),
    ).fetchone()
    if row is not None:
        mask, contours, axis = decode(row)
        print(info["mm_per_px"], row["time_s"], row["position_source"])
        print(row["mask_status"], row["contour_status"], row["centerline_status"])
        if mask is not None:
            print(row["x0"], row["y0"], mask.shape, int(mask.sum()))
```

## 数据字典

`metadata` 表的 `json` 列保存录像级信息，`arenas` 表保存区域，`samples` 视图把个体信息与 `observations` 表按区域连接。按 `ORDER BY arena, source_frame` 读取。NULL 表示缺测或未记录。

| 字段 | 解释 |
|---|---|
| metadata 中的 schema、recording_id、input_sha256 | 格式 nutus.reuse.v1、录像标签、可获得的来源指纹。标签可能重名。 |
| native_width、native_height、mm_per_px | 原图宽高和毫米每像素。像素距离乘标尺，像素面积乘标尺平方。标尺为空时只使用像素。 |
| time_base、fps、quick_mode、sample_fps、every | 每个 PTS 刻度的秒数、名义帧率、是否快速模式、请求的快速采样率、导出步长。 |
| nutus_version、processing_version、segmentation_profile、position_rescue、opencv、centerline、arena_ids | 追踪版本、处理版本、分割设置、定位补救设置、导出时使用的 OpenCV 版本、中线算法和所选区域。 |
| arenas 中的 arena、animal_id、geometry_json | 区域名、用户填写的个体编号、原图坐标下的区域边界。多边形使用 vertices。旧数据可能只有椭圆参数或缺少几何信息。 |
| samples 中的 arena、animal_id、source_frame、time_s、pts | 区域、个体、从 0 开始的原始解码帧号、相对首帧的秒数和原始时间戳刻度。图像序列的 pts 是图像序号。 |
| mode、quality_flag、reason | 该时点的追踪模式、原始质量标志、原因或处理路径。 |
| x_px、y_px、position_source、position_status | 最终位置及来源。tracker 来自追踪，image 来自图像补救，unknown 为缺失。可用性为 ok 或 missing。 |
| break_before | 原始定位补救序列在本行前是否断开，1 断开，0 未断开，未记录为 NULL。抽样可能跳过断点，不应跨缺测或跳帧直接累加路径。 |
| mask_centroid_x_px、mask_centroid_y_px | 仅掩膜合格时提供的质心。只有补救位置时这两列为空。 |
| x0、y0、w、h、area_px、major_px | 掩膜裁剪左上角、宽高、前景像素数、惯性椭圆长轴像素数。长轴不能直接解释为解剖体长。 |
| mask_status、contour_status、centerline_status | 分别判断掩膜、外轮廓和中线。仅 ok 可用。常见状态包括 tracking_quality、quick_mode、low_resolution、detection_failed、no_mask、no_contour、not_requested、invalid_tracking、no_recent_prior、quality_rejected，以及多连通域、轮廓有孔、无可用主骨架、中线越出掩膜。 |
| mask、contours、centerline | 用 decode 解出二维 0/1 裁剪掩膜、多个 N×2 外轮廓、50×2 中线，缺失时返回 None。孔洞保留在掩膜中。 |
| axis_method、axis_quality | direct 为独立提取，prior 或 graph 为时序恢复。分数是算法内部的覆盖度或恢复评分，不代表已校准的正确概率。 |

坐标向右为 x 正方向，向下为 y 正方向。掩膜的 `mask[r,c]` 对应原图索引 `(x0+c,y0+r)`。轮廓和中线已经是原图索引坐标，无需再加偏移。掩膜质心按像素中心计，直接比较点与掩膜质心时需给索引坐标的两轴各加 0.5。其他定位记录保留原算法坐标。中线两端没有头尾标签。底层字节布局见[英文格式说明](reuse.md#coordinates-and-binary-layout)。

默认 `--centerline direct` 逐帧从掩膜计算独立中线，对应 axes 的 old 数组。`--centerline v2` 对每个区域重跑完整时序中线算法后才抽样，内存随单区记录数增长。`--centerline none` 可跳过中线。direct 和 none 逐条处理，无需把整段录像装进内存。压缩掩膜和轮廓仍会占用额外磁盘空间。

## 原数据与复用边界

原版已有追踪表、时间戳、定位来源、质量信息、压缩掩膜及单独的中线输出。本次把这些信息按帧对齐，新增可选个体映射、显式外轮廓、分项状态、离线读取和重算示例。导出从追踪文件重建中线，不直接引用已有 NPZ。原始追踪目录仍应保留，以备更换算法、查看被拒绝的候选和追溯质控。

重新分割、查看原片、提取颜色或纹理、重新进行图像定位补救、补测跳过的时点及运行需要视频的 window 命令，仍需原视频或原图序列。快速模式和低分辨率定位不会凭空生成轮廓。合成数据只能验证软件读写和计算一致性。
