"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha must be in [0.0, 0.95], got {alpha}")
    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y)
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y)
    n_real = len(ry)
    n_synth = len(sy)
    if alpha <= 0.0 or n_synth == 0:
        return rX.copy(), ry.copy(), np.ones(n_real, dtype=float)
    budget = float(n_real)
    w_real = np.full(n_real, (1.0 - alpha) * budget / n_real, dtype=float)
    w_synth = np.full(n_synth, alpha * budget / n_synth, dtype=float)
    return np.vstack([rX, sX]), np.concatenate([ry, sy]), np.concatenate([w_real, w_synth])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def _guard(r: dict) -> float:
        return float(r.get("day_clear_f1", r["day_clear_recall"]))

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_allowed_guard = base_guard - max_day_drop
    min_allowed_rec = base_rec - max_day_drop

    eligible: list[dict] = []
    rejected: list[dict] = []
    for r in sweep_rows:
        g = _guard(r)
        rec = float(r["day_clear_recall"])
        if (g + 1e-12 >= min_allowed_guard) and (rec + 1e-12 >= min_allowed_rec):
            eligible.append(r)
        else:
            rejected.append(r)

    pool = eligible if eligible else [base]
    max_nr = max(float(r["night_rain_recall"]) for r in pool)
    tied = [r for r in pool if max_nr - float(r["night_rain_recall"]) <= 1e-9]
    chosen = min(tied, key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(chosen["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(min_allowed_guard),
        "selected_night_rain_recall": float(chosen["night_rain_recall"]),
        "selected_day_clear_f1": float(_guard(chosen)),
        "selected_day_clear_recall": float(chosen["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids, dtype=int).ravel()
    dc_neg = (sl == 0) & (y == 0)
    n_dc_neg = int(np.sum(dc_neg))
    nr_mask = sl == 3
    y_nr = y[nr_mask]
    p_nr = p[nr_mask]

    thresholds = [round(0.15 + 0.05 * i, 2) for i in range(15)]
    cands: list[dict] = []
    for th in thresholds:
        pred_dc_neg = p[dc_neg] >= th
        fpr = float(np.sum(pred_dc_neg) / n_dc_neg) if n_dc_neg > 0 else 0.0
        pred_nr = (p_nr >= th).astype(int)
        tp = int(np.sum((y_nr == 1) & (pred_nr == 1)))
        fp = int(np.sum((y_nr == 0) & (pred_nr == 1)))
        fn = int(np.sum((y_nr == 1) & (pred_nr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        cands.append({
            "threshold": float(th),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(fpr),
        })

    feasible = [c for c in cands if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        best_f1 = max(c["night_rain_f1"] for c in feasible)
        tied = [c for c in feasible if best_f1 - c["night_rain_f1"] <= 1e-9]
        chosen = min(tied, key=lambda c: (abs(c["threshold"] - 0.50), c["threshold"]))
    else:
        min_fpr = min(c["day_clear_fpr"] for c in cands)
        tied = [c for c in cands if c["day_clear_fpr"] - min_fpr <= 1e-9]
        chosen = min(tied, key=lambda c: (-c["night_rain_f1"], abs(c["threshold"] - 0.50), c["threshold"]))
    return chosen


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head
    from starter import curation, label_trust, sim_adapt

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y, dtype=int).ravel()
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y, dtype=int).ravel()
    sl_va = np.asarray(real_val_slices, dtype=int).ravel()

    def _f1_at(yt: np.ndarray, yp: np.ndarray, th: float) -> float:
        pred = (yp >= th).astype(int)
        tp = int(np.sum((yt == 1) & (pred == 1)))
        fp = int(np.sum((yt == 0) & (pred == 1)))
        fn = int(np.sum((yt == 1) & (pred == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # 1. Baseline reference on real_val
    m_base = train_detector_head(X_tr, y_tr)
    p_base_va = m_base.predict_proba(X_va)
    dc_m = sl_va == 0
    nr_m = sl_va == 3
    base_dc_f1 = _f1_at(y_va[dc_m], p_base_va[dc_m], 0.5) if int(np.sum(dc_m)) > 0 else 1.0

    # 2. Adaptive Label Trust on gen_pack using human audit subset when available
    gen_X_clean = np.empty((0, X_tr.shape[1]), dtype=float)
    gen_y_clean = np.empty(0, dtype=int)
    if isinstance(gen_pack, dict) and "emb" in gen_pack and len(gen_pack["emb"]) > 0:
        has_audit = ("audit_mask" in gen_pack) and ("audit_is_clean" in gen_pack) and int(np.sum(gen_pack["audit_mask"])) > 0
        best_trust_cfg = (0.60, 0.55)
        if has_audit:
            am = np.asarray(gen_pack["audit_mask"], dtype=bool)
            ac = np.asarray(gen_pack["audit_is_clean"], dtype=int)
            candidates_cfg = []
            for mi in (0.55, 0.60, 0.65, 0.70, 0.75):
                for ms in (0.50, 0.55, 0.60, 0.65, 0.70):
                    km_try, rep_try = label_trust.filter_label_trust(gen_pack, min_iou=mi, min_score=ms, max_ghosts=0)
                    aq = label_trust.audit_filter_quality(km_try, am, ac)
                    candidates_cfg.append((aq["clean_precision_kept"], rep_try["kept"], mi, ms))
            high_prec = [c for c in candidates_cfg if c[0] >= 0.98 and c[1] > 0]
            if high_prec:
                best_c = max(high_prec, key=lambda c: (c[1], c[0]))
            else:
                valid_c = [c for c in candidates_cfg if c[1] > 0]
                best_c = max(valid_c, key=lambda c: (c[0], c[1])) if valid_c else (0.0, 0, 0.60, 0.55)
            best_trust_cfg = (best_c[2], best_c[3])

        keep1, _ = label_trust.filter_label_trust(gen_pack, min_iou=best_trust_cfg[0], min_score=best_trust_cfg[1], max_ghosts=0)
        g_emb = np.asarray(gen_pack["emb"], dtype=float)
        g_lab = np.asarray(gen_pack["label"], dtype=int).ravel()
        finite_g = np.all(np.isfinite(g_emb), axis=1) & (np.max(np.abs(g_emb), axis=1) <= 25.0)
        keep1 = keep1 & finite_g
        keep2, _ = curation.dedup_and_decontaminate(g_emb, keep1, X_va, dup_thresh=0.95, leak_thresh=0.95)
        if int(np.sum(keep2)) > 0:
            gen_X_clean = g_emb[keep2]
            gen_y_clean = g_lab[keep2]

    # 3. Robust Sim sanitization + multi-seed Targeted DR
    sim_X_dr = np.empty((0, X_tr.shape[1]), dtype=float)
    sim_y_dr = np.empty(0, dtype=int)
    if sim_embs is not None and len(sim_embs) > 0:
        clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
        nr_u = np.asarray(real_unlabeled_nr, dtype=float)
        if len(nr_u) > 0:
            nr_u = nr_u[np.all(np.isfinite(nr_u), axis=1)]
        if len(clean_sim_X) > 0 and len(nr_u) > 0:
            gs = sim_adapt.estimate_real_gap(clean_sim_X, nr_u)
            dr_parts = [sim_adapt.apply_targeted_dr(clean_sim_X, gs, seed=s, jitter_range=0.15) for s in (11, 23, 37)]
            sim_X_dr = np.vstack(dr_parts)
            sim_y_dr = np.concatenate([clean_sim_y] * len(dr_parts))

    # Build candidate synthetic pools (combined gen+sim, and sim-only fallback)
    synth_pools: list[tuple[np.ndarray, np.ndarray]] = []
    if len(gen_y_clean) > 0 and len(sim_y_dr) > 0:
        synth_pools.append((np.vstack([gen_X_clean, sim_X_dr]), np.concatenate([gen_y_clean, sim_y_dr])))
    if len(sim_y_dr) > 0:
        synth_pools.append((sim_X_dr, sim_y_dr))
    if len(gen_y_clean) > 0 and not synth_pools:
        synth_pools.append((gen_X_clean, gen_y_clean))
    if not synth_pools:
        synth_pools.append((np.empty((0, X_tr.shape[1]), dtype=float), np.empty(0, dtype=int)))

    def _balance_weights(y_syn: np.ndarray, total_w: float) -> np.ndarray:
        n_s = len(y_syn)
        if n_s == 0:
            return np.empty(0, dtype=float)
        n_pos = int(np.sum(y_syn == 1))
        n_neg = int(np.sum(y_syn == 0))
        if n_pos == 0 or n_neg == 0:
            return np.full(n_s, total_w / n_s, dtype=float)
        w_s = np.empty(n_s, dtype=float)
        w_s[y_syn == 1] = (0.5 * total_w) / n_pos
        w_s[y_syn == 0] = (0.5 * total_w) / n_neg
        return w_s

    def _fit_temperature(logits: np.ndarray, yt: np.ndarray) -> float:
        best_t = 1.0
        best_nll = float("inf")
        for t in np.linspace(0.5, 2.5, 41):
            z = np.clip(logits / t, -35.0, 35.0)
            pr = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-9, 1.0 - 1e-9)
            nll = -float(np.mean(yt * np.log(pr) + (1.0 - yt) * np.log(1.0 - pr)))
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
        return best_t

    # 4. Search (pool, balanced_flag, alpha, l2_reg) + temperature calibration on real_val
    best_obj = -1e9
    best_result = {"w": m_base.w.copy(), "b": float(m_base.b), "threshold": 0.5}
    budget = float(len(y_tr))
    th_grid = [round(0.20 + 0.025 * i, 4) for i in range(25)]

    for sX, sy in synth_pools:
        alphas = (0.0,) if len(sy) == 0 else (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
        bal_opts = (False,) if len(sy) == 0 else (True, False)
        for balanced in bal_opts:
            for alpha in alphas:
                if alpha <= 0.0 or len(sy) == 0:
                    Xm, ym, wm = X_tr, y_tr, np.ones(len(y_tr), dtype=float)
                elif balanced:
                    w_real = np.full(len(y_tr), (1.0 - alpha) * budget / len(y_tr), dtype=float)
                    w_syn = _balance_weights(sy, alpha * budget)
                    Xm = np.vstack([X_tr, sX])
                    ym = np.concatenate([y_tr, sy])
                    wm = np.concatenate([w_real, w_syn])
                else:
                    Xm, ym, wm = make_same_budget_mix(X_tr, y_tr, sX, sy, alpha)

                for l2_reg in (1.5, 3.5, 7.0):
                    head = train_detector_head(Xm, ym, wm, l2_reg=l2_reg)
                    raw_logits = X_va @ head.w + head.b
                    temp = _fit_temperature(raw_logits, y_va)
                    w_cal = head.w / temp
                    b_cal = head.b / temp
                    p_va = DetectorHead(w=w_cal, b=b_cal).predict_proba(X_va)
                    ece = expected_calibration_error(y_va, p_va, n_bins=10)

                    for th in th_grid:
                        dc_f1 = _f1_at(y_va[dc_m], p_va[dc_m], th) if int(np.sum(dc_m)) > 0 else 1.0
                        nr_f1 = _f1_at(y_va[nr_m], p_va[nr_m], th) if int(np.sum(nr_m)) > 0 else 0.0
                        nr_score = float(np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0))
                        dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 14.0
                        ece_pen = max(0.0, ece - 0.05) * 6.0
                        obj = nr_score + 0.05 * nr_f1 - dc_pen - ece_pen - 0.005 * abs(th - 0.50)
                        if obj > best_obj:
                            best_obj = obj
                            best_result = {"w": w_cal.copy(), "b": float(b_cal), "threshold": float(th)}

    return best_result
