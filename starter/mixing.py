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
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")
    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y)
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y)
    budget = float(len(ry))
    if alpha <= 0.0 or len(sy) == 0:
        return rX.copy(), ry.copy(), np.ones(len(ry), dtype=float)

    w_real = np.full(len(ry), (1.0 - alpha) * budget / len(ry), dtype=float)
    w_synth = np.full(len(sy), alpha * budget / len(sy), dtype=float)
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
    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))
    base = rows[0]
    base_f1 = float(base.get("day_clear_f1", base["day_clear_recall"]))
    base_rec = float(base["day_clear_recall"])
    min_allowed_f1 = base_f1 - max_day_drop
    min_allowed_rec = base_rec - max_day_drop

    eligible: list[dict] = []
    rejected_alphas: list[float] = []
    for row in rows:
        f1 = float(row.get("day_clear_f1", row["day_clear_recall"]))
        rec = float(row["day_clear_recall"])
        if (f1 + 1e-12 >= min_allowed_f1) and (rec + 1e-12 >= min_allowed_rec):
            eligible.append(row)
        else:
            rejected_alphas.append(float(row["alpha"]))

    pool = eligible if eligible else [base]
    best = pool[0]
    for row in pool[1:]:
        nr_row = float(row["night_rain_recall"])
        nr_best = float(best["night_rain_recall"])
        if nr_row > nr_best + 1e-9 or (
            abs(nr_row - nr_best) <= 1e-9 and float(row["alpha"]) < float(best["alpha"])
        ):
            best = row

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_f1,
        "min_allowed_day_clear_f1": float(min_allowed_f1),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(best.get("day_clear_f1", best["day_clear_recall"])),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": rejected_alphas,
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
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    sl = np.asarray(slice_ids)
    dc_neg = (sl == 0) & (y == 0)
    nr_mask = sl == 3
    nr_y = y[nr_mask]
    thresholds = [round(0.15 + 0.05 * i, 2) for i in range(15)]

    candidates: list[tuple[float, float, float, float]] = []
    for th in thresholds:
        pred = (p >= th).astype(int)
        day_fpr = float(np.mean(pred[dc_neg] == 1)) if np.any(dc_neg) else 0.0
        nr_pred = pred[nr_mask]
        tp = int(np.sum((nr_y == 1) & (nr_pred == 1)))
        fp = int(np.sum((nr_y == 0) & (nr_pred == 1)))
        fn = int(np.sum((nr_y == 1) & (nr_pred == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        candidates.append((th, float(f1), float(rec), day_fpr))

    valid = [c for c in candidates if c[3] <= max_day_fpr + 1e-12]
    if valid:
        best = max(valid, key=lambda c: (round(c[1], 9), -abs(c[0] - 0.50), -c[0]))
    else:
        best = min(candidates, key=lambda c: (round(c[3], 9), -round(c[1], 9), abs(c[0] - 0.50)))

    return {
        "threshold": float(best[0]),
        "night_rain_f1": float(best[1]),
        "night_rain_recall": float(best[2]),
        "day_clear_fpr": float(best[3]),
    }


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
    from lib.model import train_detector_head
    from starter.curation import dedup_and_decontaminate, select_informative_budget
    from starter.label_trust import filter_label_trust
    from starter.sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool

    def _f1_at(yt: np.ndarray, yp: np.ndarray, th: float) -> float:
        pred = yp >= th
        tp = int(np.sum((yt == 1) & pred))
        fp = int(np.sum((yt == 0) & pred))
        fn = int(np.sum((yt == 1) & (~pred)))
        p_ = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_ = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return float(2.0 * p_ * r_ / (p_ + r_)) if (p_ + r_) > 0 else 0.0

    m_base = train_detector_head(real_train_X, real_train_y)
    p_base_va = m_base.predict_proba(real_val_X)
    dc_va = real_val_slices == 0
    nr_va = real_val_slices == 3
    base_dc_f1 = _f1_at(real_val_y[dc_va], p_base_va[dc_va], 0.5) if np.any(dc_va) else 1.0

    # 1. Lọc và khử rò rỉ dữ liệu AI sinh
    trust_mask, _ = filter_label_trust(gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0)
    clean_gen_mask, _ = dedup_and_decontaminate(
        gen_pack["emb"], trust_mask, real_val_X, dup_thresh=0.95, leak_thresh=0.95
    )
    gen_X = np.empty((0, real_train_X.shape[1]), dtype=float)
    gen_y = np.empty((0,), dtype=real_train_y.dtype)
    if np.any(clean_gen_mask):
        v1_gen_probs = m_base.predict_proba(gen_pack["emb"])
        sel_mask = select_informative_budget(
            gen_pack["label"],
            v1_gen_probs,
            clean_gen_mask,
            budget_k=min(180, int(np.sum(clean_gen_mask))),
            min_class_ratio=0.40,
        )
        gen_X = np.asarray(gen_pack["emb"][sel_mask], dtype=float)
        gen_y = np.asarray(gen_pack["label"][sel_mask])

    # 2. Làm sạch và thích nghi miền dữ liệu 3D Simulator
    sim_cX, sim_cy, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    synth_sources: list[tuple[str, np.ndarray, np.ndarray]] = []
    if len(sim_cX) > 0:
        gap_stats = estimate_real_gap(sim_cX, real_unlabeled_nr)
        sim_dr_1 = apply_targeted_dr(sim_cX, gap_stats, seed=11, jitter_range=0.15)
        sim_dr_2 = apply_targeted_dr(sim_cX, gap_stats, seed=29, jitter_range=0.15)
        sim_dr_X = np.vstack([sim_dr_1, sim_dr_2])
        sim_dr_y = np.concatenate([sim_cy, sim_cy])
        synth_sources.append(("sim_dr", sim_dr_X, sim_dr_y))
        if len(gen_X) > 0:
            synth_sources.append(("both", np.vstack([gen_X, sim_dr_X]), np.concatenate([gen_y, sim_dr_y])))
    if len(gen_X) > 0:
        synth_sources.append(("gen", gen_X, gen_y))
    if not synth_sources:
        synth_sources.append(("none", np.empty((0, real_train_X.shape[1]), dtype=float), np.empty((0,), dtype=real_train_y.dtype)))

    # 3. Quét cấu hình trộn cùng ngân sách + chuẩn hoá L2 + ngưỡng quyết định tối ưu trên val thật
    best_obj = -1e9
    best_out = {"w": m_base.w.copy(), "b": float(m_base.b), "threshold": 0.5}
    th_grid = [round(0.20 + 0.05 * i, 2) for i in range(13)]
    alphas = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]

    for src_name, sX, sy in synth_sources:
        src_alphas = [0.0] if len(sy) == 0 else alphas
        for alpha in src_alphas:
            X_mix, y_mix, w_mix = make_same_budget_mix(real_train_X, real_train_y, sX, sy, alpha)
            for l2_reg in (2.0, 3.5, 6.0):
                head = train_detector_head(X_mix, y_mix, w_mix, l2_reg=l2_reg)
                p_va = head.predict_proba(real_val_X)
                ece = expected_calibration_error(real_val_y, p_va)
                ece_pen = max(0.0, ece - 0.055) * 5.0
                for th in th_grid:
                    dc_f1 = _f1_at(real_val_y[dc_va], p_va[dc_va], th) if np.any(dc_va) else 1.0
                    nr_f1 = _f1_at(real_val_y[nr_va], p_va[nr_va], th) if np.any(nr_va) else 0.0
                    dc_pen = max(0.0, (base_dc_f1 - 0.020) - dc_f1) * 12.0
                    obj = nr_f1 - dc_pen - ece_pen - 0.005 * alpha - 0.005 * abs(th - 0.50)
                    if obj > best_obj:
                        best_obj = obj
                        best_out = {"w": head.w.copy(), "b": float(head.b), "threshold": float(th)}

    return best_out
