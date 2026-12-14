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
    if A.shape[0] == 0 or B.shape[0] == 0:
        return np.zeros((A.shape[0], B.shape[0]), dtype=float)
    norm_a = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return (A / norm_a) @ (B / norm_b).T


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
    embs = np.asarray(embs, dtype=float)
    cand_indices = np.flatnonzero(np.asarray(candidate_mask, dtype=bool))
    val_embs = np.asarray(val_embs, dtype=float)
    candidates_in = int(len(cand_indices))
    final_keep = np.zeros(len(embs), dtype=bool)

    if candidates_in == 0:
        return final_keep, {
            "candidates_in": 0,
            "dropped_val_leak": 0,
            "dropped_duplicate": 0,
            "kept_final": 0,
        }

    if len(val_embs) > 0:
        max_val_sim = np.max(cosine_sim_matrix(embs[cand_indices], val_embs), axis=1)
        non_leaked = cand_indices[max_val_sim < leak_thresh]
        dropped_val_leak = int(candidates_in - len(non_leaked))
    else:
        non_leaked = cand_indices
        dropped_val_leak = 0

    norms = np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
    unit_embs = embs / norms
    kept_indices: list[int] = []
    dropped_duplicate = 0
    for idx in non_leaked:
        i = int(idx)
        if kept_indices and float(np.max(unit_embs[kept_indices] @ unit_embs[i])) >= dup_thresh:
            dropped_duplicate += 1
        else:
            kept_indices.append(i)
            final_keep[i] = True

    return final_keep, {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": len(kept_indices),
    }


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if len(w) == 0:
        return 0.0
    total_w = float(np.sum(w))
    if total_w <= 0.0:
        return 0.0
    sum_sq = float(np.sum(w * w))
    return float((total_w * total_w) / sum_sq) if sum_sq > 0.0 else 0.0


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
    labels_arr = np.asarray(labels)
    probs_arr = np.asarray(v1_probs, dtype=float)
    cand_idx = np.flatnonzero(np.asarray(keep_mask, dtype=bool))
    selected = np.zeros(len(labels_arr), dtype=bool)
    if budget_k <= 0 or len(cand_idx) == 0:
        return selected
    if len(cand_idx) <= budget_k:
        selected[cand_idx] = True
        return selected

    u = 1.0 - np.abs(2.0 * probs_arr - 1.0)
    pos = sorted((int(i) for i in cand_idx if labels_arr[i] == 1), key=lambda i: (-float(u[i]), i))
    neg = sorted((int(i) for i in cand_idx if labels_arr[i] == 0), key=lambda i: (-float(u[i]), i))

    q = int(math.floor(budget_k * min_class_ratio))
    chosen: list[int] = pos[:q] + neg[:q]
    chosen_set = set(chosen)

    rem = budget_k - len(chosen)
    if rem > 0:
        leftover = sorted((int(i) for i in cand_idx if int(i) not in chosen_set), key=lambda i: (-float(u[i]), i))
        chosen.extend(leftover[:rem])

    selected[chosen[:budget_k]] = True
    return selected
