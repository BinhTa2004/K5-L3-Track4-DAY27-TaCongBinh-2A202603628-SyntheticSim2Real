"""ST2 · Tuyển chọn 50 % mẫu khó (Hard-Example Curation) bằng độ bất định của det-v1."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB = Path(__file__).resolve().parent.parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib.io import load_pack, write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04


def evaluate_subset_curve(X_tr, y_tr, X_va, y_va, sl_va, sub_X, sub_y) -> tuple[list[dict], dict]:
    """Quét đường cong trộn alpha ở cùng ngân sách cho một tập con dữ liệu tổng hợp."""
    sweep = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, sub_X, sub_y, a)
        mh = train_detector_head(Xm, ym, wm)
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
    selection = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    return sweep, selection


def aggregate_random_curves(per_seed_sweeps: list[list[dict]]) -> list[dict]:
    """Tính trung bình và độ lệch chuẩn qua các seed ngẫu nhiên tại mỗi giá trị alpha."""
    out = []
    for i, a in enumerate(ALPHAS):
        nr = [s[i]["night_rain_recall"] for s in per_seed_sweeps]
        dcf1 = [s[i]["day_clear_f1"] for s in per_seed_sweeps]
        dcrec = [s[i]["day_clear_recall"] for s in per_seed_sweeps]
        mrec = [s[i]["macro_recall"] for s in per_seed_sweeps]
        ece = [s[i]["ece"] for s in per_seed_sweeps]
        out.append({
            "alpha": float(a),
            "night_rain_recall_mean": float(np.mean(nr)),
            "night_rain_recall_std": float(np.std(nr)),
            "day_clear_f1_mean": float(np.mean(dcf1)),
            "day_clear_f1_std": float(np.std(dcf1)),
            "day_clear_recall_mean": float(np.mean(dcrec)),
            "macro_recall_mean": float(np.mean(mrec)),
            "ece_mean": float(np.mean(ece)),
        })
    return out


def plot_st2(hm_sweep: list[dict], rand_agg: list[dict], full_sweep: list[dict], out_path: Path) -> None:
    """Vẽ đồ thị so sánh đường cong trộn alpha giữa hard-mining 50 %, random 50 % và full 100 %."""
    alphas = [r["alpha"] for r in hm_sweep]
    hm_nr = [r["night_rain_recall"] for r in hm_sweep]
    hm_dc = [r["day_clear_f1"] for r in hm_sweep]
    full_nr = [r["night_rain_recall"] for r in full_sweep]
    full_dc = [r["day_clear_f1"] for r in full_sweep]
    rnd_nr = np.array([r["night_rain_recall_mean"] for r in rand_agg])
    rnd_nr_s = np.array([r["night_rain_recall_std"] for r in rand_agg])
    rnd_dc = np.array([r["day_clear_f1_mean"] for r in rand_agg])
    rnd_dc_s = np.array([r["day_clear_f1_std"] for r in rand_agg])
    dc_floor = full_dc[0] - MAX_DAY_DROP

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    ax.plot(alphas, hm_nr, marker="o", linewidth=2.2, color="#1f77b4", label="Hard-mining 50%")
    ax.plot(alphas, rnd_nr, marker="s", linewidth=2.0, color="#ff7f0e", label="Random 50% (mean 10 seeds)")
    ax.fill_between(alphas, rnd_nr - rnd_nr_s, rnd_nr + rnd_nr_s, color="#ff7f0e", alpha=0.18)
    ax.plot(alphas, full_nr, marker="^", linestyle="--", linewidth=1.6, color="#2ca02c", label="Full clean pool 100%")
    ax.set_title("Recall đêm mưa theo tỷ lệ trộn α")
    ax.set_xlabel("Tỷ lệ dữ liệu tổng hợp α")
    ax.set_ylabel("night_rain recall")
    ax.set_ylim(0.55, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.plot(alphas, hm_dc, marker="o", linewidth=2.2, color="#1f77b4", label="Hard-mining 50%")
    ax.plot(alphas, rnd_dc, marker="s", linewidth=2.0, color="#ff7f0e", label="Random 50% (mean 10 seeds)")
    ax.fill_between(alphas, rnd_dc - rnd_dc_s, rnd_dc + rnd_dc_s, color="#ff7f0e", alpha=0.18)
    ax.plot(alphas, full_dc, marker="^", linestyle="--", linewidth=1.6, color="#2ca02c", label="Full clean pool 100%")
    ax.axhline(dc_floor, color="#d62728", linestyle=":", linewidth=1.5, label=f"Sàn bảo vệ ({dc_floor:.3f})")
    ax.set_title("F1 ban ngày theo tỷ lệ trộn α")
    ax.set_xlabel("Tỷ lệ dữ liệu tổng hợp α")
    ax.set_ylabel("day_clear F1")
    ax.set_ylim(0.70, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    pack = load_pack(LAB / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    # Kho dữ liệu tổng hợp sạch đúng như CP5 của run.py
    tk, _ = label_trust.filter_label_trust(G)
    gen_keep, _ = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([G["label"][gen_keep], csy])

    # Chấm điểm bất định bằng det-v1
    det_v1 = train_detector_head(X_tr, y_tr)
    probs_v1 = det_v1.predict_proba(cur_X)
    margin = np.abs(probs_v1 - 0.5)

    n_total = int(len(cur_y))
    k_half = n_total // 2
    hm_idx = np.argsort(margin, kind="stable")[:k_half]

    hm_sweep, hm_sel = evaluate_subset_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X[hm_idx], cur_y[hm_idx])
    full_sweep, full_sel = evaluate_subset_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y)

    seeds = list(range(10))
    rand_sweeps = []
    rand_sels = []
    rand_pos_ratios = []
    rand_margins = []
    for s in seeds:
        r_idx = np.random.default_rng(s).choice(n_total, size=k_half, replace=False)
        rand_pos_ratios.append(float(np.mean(cur_y[r_idx] == 1)))
        rand_margins.append(float(np.mean(margin[r_idx])))
        sw, sel = evaluate_subset_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X[r_idx], cur_y[r_idx])
        rand_sweeps.append(sw)
        rand_sels.append(sel)

    rand_agg = aggregate_random_curves(rand_sweeps)
    rand_mean_sel = mixing.select_mix_ratio(
        [
            {
                "alpha": r["alpha"],
                "night_rain_recall": r["night_rain_recall_mean"],
                "day_clear_f1": r["day_clear_f1_mean"],
                "day_clear_recall": r["day_clear_recall_mean"],
            }
            for r in rand_agg
        ],
        max_day_drop=MAX_DAY_DROP,
    )

    fig_path = LAB / "stretch" / "fig_st2_hard_mining.png"
    plot_st2(hm_sweep, rand_agg, full_sweep, fig_path)

    payload = {
        "mshv": pack.meta.get("mshv"),
        "pool_stats": {
            "n_total": n_total,
            "n_selected_50pct": k_half,
            "full_pos_ratio": float(np.mean(cur_y == 1)),
            "full_mean_margin": float(np.mean(margin)),
            "hard_mining_pos_ratio": float(np.mean(cur_y[hm_idx] == 1)),
            "hard_mining_mean_margin": float(np.mean(margin[hm_idx])),
            "random_10seeds_mean_pos_ratio": float(np.mean(rand_pos_ratios)),
            "random_10seeds_mean_margin": float(np.mean(rand_margins)),
        },
        "hard_mining_50": {"sweep": hm_sweep, "selection": hm_sel},
        "random_50_seed0": {"sweep": rand_sweeps[0], "selection": rand_sels[0]},
        "random_50_10seeds_summary": {"sweep": rand_agg, "selection_on_mean": rand_mean_sel},
        "full_100": {"sweep": full_sweep, "selection": full_sel},
    }

    write_json(LAB / "stretch" / "st2_hard_mining.json", payload)

    print(f"ST2 hoàn tất · MSHV={payload['mshv']} (k={k_half}/{n_total})")
    print(
        f"Margin |p-0.5| TB: hard={payload['pool_stats']['hard_mining_mean_margin']:.4f}, "
        f"random={payload['pool_stats']['random_10seeds_mean_margin']:.4f}, "
        f"full={payload['pool_stats']['full_mean_margin']:.4f}"
    )
    print("alpha | HM NR_rec | Rand(mean) NR_rec | HM DC_F1 | Rand(mean) DC_F1 | Full NR_rec")
    for h, r, f in zip(hm_sweep, rand_agg, full_sweep):
        print(
            f"{h['alpha']:5.2f} |  {h['night_rain_recall']:.6f} |       {r['night_rain_recall_mean']:.6f}   | "
            f"{h['day_clear_f1']:.6f} |     {r['day_clear_f1_mean']:.6f}   |  {f['night_rain_recall']:.6f}"
        )
    print(
        f"alpha* chọn được: hard={hm_sel['selected_alpha']}, "
        f"random_mean={rand_mean_sel['selected_alpha']}, "
        f"random_seed0={rand_sels[0]['selected_alpha']}, "
        f"full={full_sel['selected_alpha']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
