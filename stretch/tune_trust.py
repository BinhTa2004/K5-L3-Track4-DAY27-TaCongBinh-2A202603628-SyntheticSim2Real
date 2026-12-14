"""ST1 · Hiệu chỉnh ngưỡng lọc Label Trust (min_iou, min_score) từ tập kiểm tay 60 mẫu."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parent.parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib.io import load_pack, write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04


def run_cp3_to_cp5(pack, min_iou: float, min_score: float) -> dict:
    """Chạy chuỗi CP2–CP5 từ cặp ngưỡng (min_iou, min_score) và trả về các chỉ số tổng hợp."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep_mask, trust_report = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score)
    audit_q = label_trust.audit_filter_quality(keep_mask, G["audit_mask"], G["audit_is_clean"])
    gen_keep, dedup_stats = curation.dedup_and_decontaminate(G["emb"], keep_mask, X_va)

    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([G["label"][gen_keep], csy])

    sweep = []
    heads = {}
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        heads[a] = mh
        probs_va = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs_va, sl_va)
        sweep.append({
            "alpha": float(a),
            "night_rain_recall": float(sm["per_slice"]["night_rain"]["recall"]),
            "day_clear_recall": float(sm["per_slice"]["day_clear"]["recall"]),
            "day_clear_f1": float(sm["per_slice"]["day_clear"]["f1"]),
            "macro_recall": float(sm["macro_recall"]),
            "ece": float(mixing.expected_calibration_error(y_va, probs_va)),
        })

    choice = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    best_a = float(choice["selected_alpha"])
    best_probs = heads[best_a].predict_proba(X_va)
    cal_th = mixing.calibrate_decision_threshold(y_va, best_probs, sl_va, max_day_fpr=0.05)
    cal_sm = audit.slice_metrics(y_va, best_probs, sl_va, threshold=cal_th["threshold"])
    best_row = next(row for row in sweep if row["alpha"] == best_a)

    return {
        "min_iou": float(min_iou),
        "min_score": float(min_score),
        "trust_report": trust_report,
        "audit_quality": audit_q,
        "dedup_stats": dedup_stats,
        "total_curated_pool": int(len(cur_y)),
        "selected_alpha": best_a,
        "selection": choice,
        "at_selected_alpha_default_th": best_row,
        "calibrated_threshold": cal_th,
        "calibrated_night_rain_recall": float(cal_sm["per_slice"]["night_rain"]["recall"]),
        "calibrated_day_clear_f1": float(cal_sm["per_slice"]["day_clear"]["f1"]),
        "sweep": sweep,
    }


def main() -> int:
    pack = load_pack(LAB / "data" / "my_data")
    G = pack.gen
    iou_grid = [round(float(x), 2) for x in np.arange(0.30, 0.851, 0.05)]
    score_grid = [round(float(x), 2) for x in np.arange(0.30, 0.851, 0.05)]

    feasible = []
    all_grid = []
    for miou in iou_grid:
        for mscore in score_grid:
            km, rep = label_trust.filter_label_trust(G, min_iou=miou, min_score=mscore)
            aq = label_trust.audit_filter_quality(km, G["audit_mask"], G["audit_is_clean"])
            entry = {
                "min_iou": miou,
                "min_score": mscore,
                "kept_in_audit": int(aq["kept_in_audit"]),
                "kept_total": int(rep["kept"]),
                "clean_precision_kept": float(aq["clean_precision_kept"]),
                "dirty_rejection_recall": float(aq["dirty_rejection_recall"]),
            }
            all_grid.append(entry)
            if aq["clean_precision_kept"] >= 0.98 and aq["kept_in_audit"] > 0:
                feasible.append(entry)

    if not feasible:
        raise RuntimeError("Không có cặp ngưỡng nào đạt clean_precision_kept >= 0.98 trên tập kiểm tay.")

    best_entry = max(
        feasible,
        key=lambda e: (
            e["kept_in_audit"],
            e["kept_total"],
            e["clean_precision_kept"],
            e["dirty_rejection_recall"],
            round(e["min_iou"] + e["min_score"], 6),
        ),
    )

    default_res = run_cp3_to_cp5(pack, min_iou=0.60, min_score=0.55)
    tuned_res = run_cp3_to_cp5(pack, min_iou=best_entry["min_iou"], min_score=best_entry["min_score"])

    delta_default_th = (
        tuned_res["at_selected_alpha_default_th"]["night_rain_recall"]
        - default_res["at_selected_alpha_default_th"]["night_rain_recall"]
    )
    delta_cal_th = tuned_res["calibrated_night_rain_recall"] - default_res["calibrated_night_rain_recall"]

    payload = {
        "mshv": pack.meta.get("mshv"),
        "grid_size": len(all_grid),
        "feasible_count": len(feasible),
        "best_grid_entry": best_entry,
        "default": default_res,
        "tuned": tuned_res,
        "delta": {
            "kept_after_trust": tuned_res["trust_report"]["kept"] - default_res["trust_report"]["kept"],
            "kept_after_dedup": tuned_res["dedup_stats"]["kept_final"] - default_res["dedup_stats"]["kept_final"],
            "night_rain_recall_at_alpha_star_default_th": float(delta_default_th),
            "night_rain_recall_calibrated_th": float(delta_cal_th),
        },
    }

    out_path = LAB / "stretch" / "st1_tune_trust.json"
    write_json(out_path, payload)

    print(f"ST1 hoàn tất · MSHV={payload['mshv']}")
    print(f"Grid: {len(all_grid)} cặp, khả thi (clean_precision >= 0.98): {len(feasible)}")
    print(
        f"Mặc định (0.60, 0.55): audit_kept={default_res['audit_quality']['kept_in_audit']}, "
        f"kept={default_res['trust_report']['kept']}, dedup={default_res['dedup_stats']['kept_final']}, "
        f"alpha*={default_res['selected_alpha']}, "
        f"NR_recall(0.5)={default_res['at_selected_alpha_default_th']['night_rain_recall']:.6f}, "
        f"NR_recall(cal={default_res['calibrated_threshold']['threshold']:.2f})={default_res['calibrated_night_rain_recall']:.6f}"
    )
    print(
        f"Hiệu chỉnh ({best_entry['min_iou']:.2f}, {best_entry['min_score']:.2f}): "
        f"audit_kept={tuned_res['audit_quality']['kept_in_audit']}, "
        f"kept={tuned_res['trust_report']['kept']}, dedup={tuned_res['dedup_stats']['kept_final']}, "
        f"alpha*={tuned_res['selected_alpha']}, "
        f"NR_recall(0.5)={tuned_res['at_selected_alpha_default_th']['night_rain_recall']:.6f}, "
        f"NR_recall(cal={tuned_res['calibrated_threshold']['threshold']:.2f})={tuned_res['calibrated_night_rain_recall']:.6f}"
    )
    print(f"Chênh lệch NR_recall: default_th={delta_default_th:+.6f}, calibrated_th={delta_cal_th:+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
