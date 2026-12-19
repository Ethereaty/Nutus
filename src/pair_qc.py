import math
def available(value):
    return value not in (None, "") and math.isfinite(float(value))


def score_pair(row, support, models, scorer):
    """返回同窗的两个预测及判定，技术未测时只返回缺测原因。"""
    if not row.get("J1") or not support or support.get("J1") != row["J1"]:
        return {"缺测": "同帧记录未对齐"}
    pairs = support.get("pairs", "").split(";") if support.get("pairs") else []
    if len(pairs) != len(set(pairs)) or len(pairs) != int(support.get("steps") or 0):
        raise ValueError("相邻步清单与计数不一致")
    if len(pairs) < 5 or not support.get("gray_sha256"):
        return {"缺测": "合格相邻步或原灰度记录不足"}
    planned = [int(s) for s in support["planned"].split(";")]
    adjacent = {f"{a}:{b}" for a, b in zip(planned, planned[1:])}
    if len(planned) != 15 or planned != sorted(set(planned)) or not set(pairs) <= adjacent:
        raise ValueError("相邻步无法对应计划的15个时点")
    if (planned[0], planned[-1]) != (int(row["first_frame"]), int(row["last_frame"])):
        raise ValueError("窗首尾与技术记录不一致")
    for name, block in models["ABCD"]["blocks"].items():
        if not all(key in row for key in block["fields"]):
            raise ValueError(f"特征表缺少 {name} 块的列")
        if not any(available(row[key]) for key in block["fields"]):
            return {"缺测": f"{name} 整块未测"}
    if not available(support.get("B")) or not math.isclose(float(row["B"]), float(support["B"]), rel_tol=1e-12):
        raise ValueError("帧差与同帧来源不一致")
    return {name: scorer(row, models[name]) for name in ("ABC", "ABCD")}
