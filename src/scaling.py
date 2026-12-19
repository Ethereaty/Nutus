"""Parameter units for the original segmentation kernel."""
import json
from pathlib import Path

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
# Geometric values are listed explicitly. Contrast, probabilities, sample counts,
# topology and statistical cutoffs keep their original units.
LENGTH_INT = """
arc_span arc_bin arc_unresolved_span arc_unresolved_width tip_face_pixels tip_corner_width
tip_wall_context_px rescue_extension wall_support_radius wall_spur_min_length
wall_spur_max_width wall_core_radius wall_core_reach scale pool_padding sample_stride
local_win local_win_min local_margin min_effective_width wall_guard_px recovery_sample
recovery_min_radius recovery_group_native recovery_min_width tip_refine_halo
tip_refine_max_reach tip_raw_probe long_exterior_strip
long_signal_radius tip_registration_limit
""".split()
LENGTH_FLOAT = """
min_len max_len max_width blur_sigma prior_sigma reacquire_radius wall_min_radius
tip_registration_increment tip_registration_disagreement
tip_registration_uncertainty
""".split()
LENGTH_LIST = "tip_probe_offsets rescue_windows recovery_windows tip_support_bg_radii long_rect_min_padding".split()
ODD = """
grad_kernel coarse_close local_close wall_core_open_kernel coarse_bg_erosion coarse_seed_open
coarse_seed_dilate recovery_bg_erosion recovery_open
""".split()
AREA = "min_area_native max_area_native min_speck recovery_min_core_area tip_refine_min_add long_exterior_min_count".split()
# Counts expressed in samples adjust for the scaled stride, not just image area.
COARSE_AREA = "coarse_min_area coarse_max_area coarse_min_seed coarse_min_valid".split()


def scaled_kernel(factor):
    original = CONFIG["kernel"]
    if factor == 1:
        return original.copy()
    values = original.copy()
    for field in LENGTH_INT:
        values[field] = max(1, round(original[field] * factor))
    for field in LENGTH_FLOAT:
        values[field] = original[field] * factor
    for field in LENGTH_LIST:
        values[field] = [max(1, round(value * factor)) for value in original[field]]
    for field in ODD:
        values[field] = max(1, 2 * round((original[field] * factor - 1) / 2) + 1)
    for field in AREA:
        if isinstance(original[field], int):
            values[field] = max(1, round(original[field] * factor**2))
        else:
            values[field] = max(1., original[field] * factor**2)
    grid_factor = factor * original["scale"] / values["scale"]
    for field in COARSE_AREA:
        values[field] = max(1, round(original[field] * grid_factor**2))
    values["local_ok_sum"] *= factor**2
    values["area_weight"] = original["area_weight"] / max(grid_factor**2, .01)
    return values
