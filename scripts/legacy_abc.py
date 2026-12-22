"""2026-12-23 换规则之前的标准 A / B / C。旧研究脚本（abc_env、abc_pick、abc_mix、abc_optimize、landmine）用它复现当时的结果。"""
_X = {"atr_mult": 3.0, "death_cross": True, "weekly_rsi_overbought": 70, "time_stop_days": 10, "time_stop_atr": 1.0}
OLD = {
    "A": {"name": "趋势回调", "touch_ma": 20, "touch_tol": 0.01, "rsi_low": 35, "rsi_high": 55, "shrink_ratio": 0.8, "vol_ratio": 1.2, "exit": _X},
    "B": {"name": "超跌反弹", "ma_long": 250, "oversold": 30, "exit": {"atr_mult": 1.5, "take_profit_atr": 2.0, "rsi_exit": 60, "max_hold": 5, "death_cross": False}},
    "C": {"name": "放量突破", "box_days": 20, "box_max_range": 0.15, "vol_ratio": 1.5, "rsi_min": 50, "rsi_max": 70, "exit": _X},
}


def legacy(cfg: dict) -> dict:
    cfg["strategies"].update({k: dict(v) for k, v in OLD.items()})
    return cfg
