"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k must be ints")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Invalid bounds for n, c, k")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, and families must share a non-empty set of IDs")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters must be a positive int")
    if type(seed) is not int:
        raise ValueError("seed must be an int")

    by_family: dict[str, list[tuple[str, float]]] = {}
    for item_id in a:
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("IDs must be non-empty strs")
        va = a[item_id]
        vb = b[item_id]
        fam = families[item_id]
        if not _is_finite_number(va) or not _is_finite_number(vb):
            raise ValueError("a and b values must be finite numbers")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Family names must be non-empty strs")
        by_family.setdefault(fam, []).append((item_id, float(va) - float(vb)))

    sorted_families = sorted(by_family.keys())
    fam_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted_families:
        pairs = sorted(by_family[fam], key=lambda item: item[0])
        deltas = [delta for _, delta in pairs]
        fam_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point_estimate = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in fam_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_estimate, boot_means[lo_idx], boot_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence of positive ints")
    for k in k_list:
        if type(k) is not int or k < 1:
            raise ValueError("k_list must contain positive ints")
    if len(set(k_list)) != len(k_list):
        raise ValueError("k_list must have unique values")

    if not rows:
        return {}

    grouped: dict[str, dict[str, list[dict]]] = {}
    seen_sample_idx: dict[tuple[str, str], set[int]] = {}
    pair_family: dict[tuple[str, str], str] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("Invalid checkpoint")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Invalid family")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("Invalid id")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("Invalid sample_idx")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, and truncated must be bool")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if type(length) is not int or length < 0:
            raise ValueError("length must be non-negative int")

        pair = (ckpt, item_id)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError("Inconsistent family for (checkpoint, id)")
        pair_family[pair] = fam

        idx_set = seen_sample_idx.setdefault(pair, set())
        if sample_idx in idx_set:
            raise ValueError("Duplicate sample_idx for (checkpoint, id)")
        idx_set.add(sample_idx)

        grouped.setdefault(ckpt, {}).setdefault(item_id, []).append(row)

    max_k = max(k_list)
    for ckpt, items in grouped.items():
        for item_id, item_rows in items.items():
            greedy_rows = [r for r in item_rows if r["greedy"]]
            normal_rows = [r for r in item_rows if not r["greedy"]]
            if len(greedy_rows) != 1:
                raise ValueError(f"Expected exactly one greedy row for {(ckpt, item_id)}")
            if len(normal_rows) < 1:
                raise ValueError(f"Expected at least one sampled row for {(ckpt, item_id)}")
            if max_k > len(normal_rows):
                raise ValueError(f"k={max_k} exceeds sampled count for {(ckpt, item_id)}")

    def _compute_metrics(id_to_rows: dict[str, list[dict]]) -> dict:
        all_rows = [r for rlist in id_to_rows.values() for r in rlist]
        greedy_rows = [r for r in all_rows if r["greedy"]]
        num_ids = len(id_to_rows)

        metrics: dict[str, float] = {}
        for k in k_list:
            total_pass = 0.0
            for item_rows in id_to_rows.values():
                normal_rows = [r for r in item_rows if not r["greedy"]]
                c = sum(r["correct"] for r in normal_rows)
                total_pass += pass_at_k(len(normal_rows), c, k)
            metrics[f"pass_at_{k}"] = total_pass / num_ids

        metrics["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        metrics["format_rate"] = sum(1 for r in all_rows if r["formatted"]) / len(all_rows)
        metrics["truncation_rate"] = sum(1 for r in all_rows if r["truncated"]) / len(all_rows)
        metrics["mean_length"] = sum(r["length"] for r in all_rows) / len(all_rows)
        return metrics

    result: dict[str, dict] = {}
    for ckpt in sorted(grouped.keys()):
        id_to_rows = grouped[ckpt]
        ckpt_summary = _compute_metrics(id_to_rows)
        by_fam_items: dict[str, dict[str, list[dict]]] = {}
        for item_id, item_rows in id_to_rows.items():
            fam = item_rows[0]["family"]
            by_fam_items.setdefault(fam, {})[item_id] = item_rows
        ckpt_summary["by_family"] = {
            fam: _compute_metrics(by_fam_items[fam])
            for fam in sorted(by_fam_items.keys())
        }
        result[ckpt] = ckpt_summary

    return result
