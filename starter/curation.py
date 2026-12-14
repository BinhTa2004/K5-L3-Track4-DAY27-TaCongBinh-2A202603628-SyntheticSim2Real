"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math
import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim == 1:
        A = A[None, :]
    if B.ndim == 1:
        B = B[None, :]
    na = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    nb = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return (A / na) @ (B / nb).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    X = np.asarray(embs, dtype=float)
    cand = np.asarray(candidate_mask, dtype=bool).ravel()
    V = np.asarray(val_embs, dtype=float)
    cand_idx = np.where(cand)[0]
    candidates_in = int(len(cand_idx))
    final_keep = np.zeros(len(X), dtype=bool)
    dropped_val_leak = 0
    dropped_duplicate = 0

    if candidates_in > 0:
        if len(V) > 0:
            sim_val = cosine_sim_matrix(X[cand_idx], V)
            leak_flags = np.max(sim_val, axis=1) >= leak_thresh
        else:
            leak_flags = np.zeros(candidates_in, dtype=bool)
        dropped_val_leak = int(np.sum(leak_flags))
        rem_idx = cand_idx[~leak_flags]

        if len(rem_idx) > 0:
            sim_self = cosine_sim_matrix(X[rem_idx], X[rem_idx])
            kept_local: list[int] = []
            for pos in range(len(rem_idx)):
                if kept_local and float(np.max(sim_self[pos, kept_local])) >= dup_thresh:
                    dropped_duplicate += 1
                else:
                    kept_local.append(pos)
                    final_keep[rem_idx[pos]] = True

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(np.sum(final_keep)),
    }
    return final_keep, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if len(w) == 0:
        return 0.0
    s = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s <= 0.0 or s2 <= 0.0:
        return 0.0
    return float((s * s) / s2)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    y = np.asarray(labels, dtype=int).ravel()
    p = np.asarray(v1_probs, dtype=float).ravel()
    km = np.asarray(keep_mask, dtype=bool).ravel()
    cand = np.where(km)[0]
    sel = np.zeros(len(y), dtype=bool)
    if budget_k <= 0 or len(cand) == 0:
        return sel
    if len(cand) <= budget_k:
        sel[cand] = True
        return sel

    u = 1.0 - np.abs(2.0 * p - 1.0)
    pos = sorted([int(i) for i in cand if y[i] == 1], key=lambda i: (-float(u[i]), i))
    neg = sorted([int(i) for i in cand if y[i] == 0], key=lambda i: (-float(u[i]), i))
    q = int(math.floor(budget_k * min_class_ratio))
    chosen = set(pos[:q]) | set(neg[:q])
    rem_budget = budget_k - len(chosen)
    if rem_budget > 0:
        rest = sorted([int(i) for i in cand if i not in chosen], key=lambda i: (-float(u[i]), i))
        chosen.update(rest[:rem_budget])
    if chosen:
        sel[list(chosen)] = True
    return sel
