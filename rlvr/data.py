"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash


def _is_int(value) -> bool:
    return type(value) is int


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be str")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos] in " \t\r\n\v\f":
            pos += 1

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Unexpected end of expression")
        if expr[pos] == "(":
            pos += 1
            inner = parse_expr()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return inner
        if expr[pos] == "-" or ("0" <= expr[pos] <= "9"):
            start = pos
            if expr[pos] == "-":
                pos += 1
                if pos >= n or not ("0" <= expr[pos] <= "9"):
                    raise ValueError("Unary minus must immediately precede digits")
            while pos < n and ("0" <= expr[pos] <= "9"):
                pos += 1
            return str(int(expr[start:pos]))
        raise ValueError(f"Unexpected character in expression at {pos}")

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                a, b = sorted((left, right))
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+":
                    a, b = sorted((left, right))
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    result = parse_expr()
    skip_ws()
    if pos != n:
        raise ValueError(f"Unexpected trailing character at {pos}")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("Invalid rows or heldout_families")
    if not all(isinstance(fam, str) and fam for fam in heldout_families):
        raise ValueError("Invalid family name in heldout_families")

    heldout_set = set(heldout_families)
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")

        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Invalid id")
        if not isinstance(family, str) or not family:
            raise ValueError("Invalid family")
        if not isinstance(expr, str):
            raise ValueError("Invalid expr")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("Invalid prompt")
        for msg in prompt:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                raise ValueError("Invalid prompt message")
            if "role" in msg and not isinstance(msg["role"], str):
                raise ValueError("Invalid prompt message role")
        if split not in priority:
            raise ValueError("Invalid split")

        target_split = "heldout" if family in heldout_set else split
        if family not in heldout_set and target_split not in ("train_pool", "dev"):
            raise ValueError("Non-heldout family cannot have split='heldout'")

        try:
            phash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Row is not JSON-serializable") from exc

        prepared.append((
            (row_id, priority[target_split], canonical_json),
            target_split,
            row_id,
            phash,
            fp,
            row,
        ))

    prepared.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, target_split, row_id, phash, fp, row in prepared:
        if row_id in seen_ids or phash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(phash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p must be a finite number in [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if p == 0.0 or p == 1.0 or G == 1:
        return 1.0
    p_f = float(p)
    return float(p_f ** G + (1.0 - p_f) ** G)


def _validate_passrate_rows(passrates: list[dict]) -> list[tuple[str, str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    validated = []
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("Invalid id in passrates")
        if row_id in seen_ids:
            raise ValueError("Duplicate id in passrates")
        seen_ids.add(row_id)
        if not isinstance(family, str) or not family:
            raise ValueError("Invalid family in passrates")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError("Invalid c in passrates")
        if "n" in row:
            n_val = row["n"]
            if not _is_int(n_val) or n_val != 8:
                raise ValueError("Optional n in passrates must be 8")
        validated.append((row_id, family, c))
    return validated


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must satisfy 0 <= lo <= hi <= 8")
    if type(per_family) is not bool:
        raise ValueError("per_family must be bool")

    validated = _validate_passrate_rows(passrates)
    eligible = [(row_id, family, c) for row_id, family, c in validated if lo <= c <= hi]
    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))

    if len(eligible) < n:
        raise ValueError("Not enough eligible rows")
    if n == 0:
        return []

    if not per_family:
        return [row_id for row_id, _, _ in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for row_id, family, _ in eligible:
        by_family.setdefault(family, []).append(row_id)

    families = sorted(by_family.keys())
    indices = {fam: 0 for fam in families}
    selected: list[str] = []

    while len(selected) < n:
        progressed = False
        for fam in families:
            idx = indices[fam]
            bucket = by_family[fam]
            if idx < len(bucket):
                selected.append(bucket[idx])
                indices[fam] = idx + 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break

    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")

    validated = _validate_passrate_rows(passrates)
    c_by_id = {row_id: c for row_id, _, c in validated}

    seen_req: set[str] = set()
    for req_id in ids:
        if not isinstance(req_id, str) or not req_id:
            raise ValueError("Invalid id in ids")
        if req_id in seen_req:
            raise ValueError("Duplicate id in ids")
        if req_id not in c_by_id:
            raise ValueError(f"Missing id in passrates: {req_id}")
        seen_req.add(req_id)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(c_by_id[req_id] / 8.0, G) for req_id in ids)
    return total / len(ids)
