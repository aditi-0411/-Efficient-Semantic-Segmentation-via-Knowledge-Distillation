"""
efficiency.py — FLOPs/parameter counting and the Dice-per-GFLOP efficiency
score used to compare the teacher and student models.
"""

from ptflops import get_model_complexity_info


def compute_flops(model, input_size=(3, 300, 300)):
    macs, params = get_model_complexity_info(
        model, input_size, as_strings=False, print_per_layer_stat=False
    )
    gflops = macs / 1e9
    return gflops, params


def efficiency_score(dice, gflops):
    """Simple efficiency metric: Dice achieved per GFLOP of compute.
    Higher is better — rewards models that get more accuracy per unit of
    inference cost, which is the point of the distillation exercise."""
    return round(dice / gflops, 4)
