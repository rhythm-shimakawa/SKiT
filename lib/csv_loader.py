"""csv_loader.py — 実観測 CSV カタログ → モデル入力テンソルへの変換。

概要:
    schema.py のカラム定義に従い、1 天体 1 行の CSV を読み、各天体について:
    - リスト列をパースして可変点数のファイバー点群に展開
    - 13 点に padding し padding_mask を生成
    - sparse_x (37次元) を構築 (dataset と同じ正規化・並び)
    - 測光事前値 prior_x (7次元) を構築 (dataset._build_prior と同一規約)
    - χ² 用に観測スペクトル flux / error / 座標 / seeing / sigma_inst を保持

"""

import ast

import numpy as np

from . import schema as S


# ==========================================
# リストセルのパース
# ==========================================
def parse_list_cell(cell):
    """セル (文字列化リスト or リスト) を numpy 配列にする。

    対応形式:
    "[0.1, 0.3, ...]"           (JSON/Python リテラル文字列)
    "[np.float64(0.1), ...]"    (numpy スカラーが混ざった文字列, 実観測で混入しうる)
    [0.1, 0.3, ...]             (既にリスト)
    ネストリストも可

    ast.literal_eval を第一手とし、失敗したら numpy ラッパ等を除去して再試行、
    それも失敗したら数値抽出のフォールバックを使う (頑健性優先)。
    """
    if isinstance(cell, (list, tuple, np.ndarray)):
        return np.asarray(cell, dtype=float)
    if not isinstance(cell, str):
        raise ValueError(f"パースできないセル型: {type(cell)}")

    # 第一手: そのまま literal_eval
    try:
        return np.asarray(ast.literal_eval(cell), dtype=float)
    except (ValueError, SyntaxError):
        pass

    # 第二手: numpy スカラーラッパ np.float64(x) / np.float32(x) / nan を除去
    import re

    cleaned = re.sub(r"np\.float\d*\(([^)]*)\)", r"\1", cell)
    cleaned = re.sub(r"\bnan\b", "None", cleaned)  # None は後で nan に
    cleaned = re.sub(r"\barray\(", "(", cleaned)
    try:
        parsed = ast.literal_eval(cleaned)
        arr = np.asarray(parsed, dtype=float)
        return arr
    except (ValueError, SyntaxError):
        pass

    # 第三手: 数値を正規表現で全部抜き出す (ネスト構造は失われるので1次元のみ想定)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", cell)
    if nums:
        return np.asarray([float(x) for x in nums], dtype=float)
    raise ValueError(f"リストセルをパースできません: {cell[:80]}...")


# ==========================================
# 測光事前値 → prior_x (7次元)
# ==========================================
def build_prior_vector(row, object_id="?"):
    """CSV の測光事前値列 → prior_x (7,) float32。

    並び (学習 pfs_dataset._build_prior と厳密一致):
      [reff, sin(2PA), cos(2PA), eps, sig_reff, sig_pa_rad, sig_eps]
    単位: reff/sig_reff [arcsec], PA は CSV では deg (dx/dy と同じ座標系,
    +x から +y へ) → 内部で rad に変換, eps = 1 - b/a。
    2θ にするので PA の 180° 曖昧性 (軸のみ) はそのまま扱える。
    """
    def fget(col):
        v = row[col]
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"object {object_id}: {col} が数値ではありません: {v!r}")
        if not np.isfinite(v):
            raise ValueError(f"object {object_id}: {col} が NaN/Inf です")
        return v

    reff = fget(S.COL_REFF_PHOT)
    sig_reff = fget(S.COL_REFF_ERR)
    pa_deg = fget(S.COL_PA_PHOT)
    sig_pa_deg = fget(S.COL_PA_ERR)
    eps = fget(S.COL_ELLIP_PHOT)
    sig_eps = fget(S.COL_ELLIP_ERR)

    if sig_reff < 0 or sig_pa_deg < 0 or sig_eps < 0:
        raise ValueError(f"object {object_id}: 事前値の誤差に負の値があります")

    reff = max(reff, S.PRIOR_REFF_MIN)
    eps = float(np.clip(eps, *S.PRIOR_ELLIP_CLIP))
    pa = np.deg2rad(pa_deg)
    sig_pa = np.deg2rad(sig_pa_deg)

    return np.array(
        [reff, np.sin(2.0 * pa), np.cos(2.0 * pa), eps, sig_reff, sig_pa, sig_eps],
        dtype=np.float32,
    )


# ==========================================
# 1 天体 → モデル入力
# ==========================================
def build_object_inputs(row):
    """CSV の 1 行 (pandas Series 風 dict) → モデル入力辞書。

    返り値 (numpy):
    sparse_x     : (13, 37)
    prior_x      : (7,)   測光事前値
    obs_spectra  : (13, spec_dim)  生スケール観測 (flux そのまま)
    obs_error    : (13, spec_dim)
    seeing       : (13,)
    sigma_inst   : float  実効分解能 sqrt(σ_inst² + dv_native²/12) (レンダラ・refine にはこれを渡す)
    sigma_inst_raw, dv_native : 記録用
    coords       : (13, 2)
    padding_mask : (13,) bool
    n_valid      : int
    object_id
    """
    object_id = row[S.COL_OBJECT_ID]
    dx = parse_list_cell(row[S.COL_DX])
    dy = parse_list_cell(row[S.COL_DY])
    scale_value = parse_list_cell(row[S.COL_SCALE_VALUE])
    seeing = parse_list_cell(row[S.COL_SEEING])
    sigma_inst = float(row[S.COL_SIGMA_INST])
    # v3: native チャネル幅 (任意列) があればピクセル積分の広がりを LSF に畳み込む。
    # 学習データは LSF のみで生成されているため、実データ側でこれを足して前方モデルを一致させる
    # (KMOS 44 km/s → +12.8 km/s。無視すると σ_int が +4〜5 km/s 過大)。列が無ければ補正なし。
    dv_native = row.get(S.COL_DV_NATIVE, None)
    sigma_inst_eff = S.sigma_inst_effective(sigma_inst, dv_native)

    flux = parse_list_cell(row[S.COL_FLUX])  # (n, spec_dim)
    error = parse_list_cell(row[S.COL_ERROR])  # (n, spec_dim)
    flux = np.atleast_2d(flux)
    error = np.atleast_2d(error)

    n = len(dx)
    # 整合性チェック
    for name, arr in [("dy", dy), ("scale_value", scale_value), ("seeing", seeing)]:
        if len(arr) != n:
            raise ValueError(
                f"object {object_id}: {name} 長さ {len(arr)} != dx 長さ {n}"
            )
    if flux.shape[0] != n or error.shape[0] != n:
        raise ValueError(
            f"object {object_id}: flux/error の点数 {flux.shape[0]} != {n}"
        )
    if flux.shape[1] != S.SPEC_DIM:
        raise ValueError(
            f"object {object_id}: spec_dim {flux.shape[1]} != {S.SPEC_DIM}"
        )
    if n > S.MAX_FIBERS:
        raise ValueError(f"object {object_id}: 点数 {n} > {S.MAX_FIBERS}")

    # --- sparse_x (37次元) 構築 ---
    sigma_inst_norm = sigma_inst_eff / S.SIGMA_INST_NORM  # 実効値 (LSF ⊕ ピクセル積分)
    # scale_value は天体内 max=1 で相対正規化 (学習 pfs_dataset と同一規約)。
    # 生の積分フラックスは絶対スケールが学習データと揃わず分布外になりうるため、
    # ファイバー間の相対強度のみを残す。学習・推論で必ず同じ正規化にすること。
    sv_max = scale_value.max()
    scale_value_rel = scale_value / sv_max if sv_max > 0 else scale_value
    sparse_active = np.zeros((n, 37), dtype=np.float32)
    for i in range(n):
        seeing_norm = seeing[i] / S.SEEING_NORM
        # モデル入力スペクトルは各ファイバー max=1 正規化 (dataset と同じ)
        spec = flux[i]
        m = spec.max()
        spec_norm = spec / m if m > 0 else spec
        sparse_active[i] = np.concatenate(
            ([dx[i], dy[i], scale_value_rel[i]], spec_norm, [sigma_inst_norm, seeing_norm])
        )

    # --- 13点 padding ---
    N = S.MAX_FIBERS
    sparse_x = np.zeros((N, 37), dtype=np.float32)
    obs_spec = np.zeros((N, S.SPEC_DIM), dtype=np.float32)
    obs_err = np.ones((N, S.SPEC_DIM), dtype=np.float32)
    seeing_pad = np.full(N, 0.6, dtype=np.float32)
    coords = np.zeros((N, 2), dtype=np.float32)
    pmask = np.ones(N, dtype=bool)

    sparse_x[:n] = sparse_active
    obs_spec[:n] = flux.astype(np.float32)  # 生スケール (χ² 用)
    obs_err[:n] = error.astype(np.float32)
    seeing_pad[:n] = seeing.astype(np.float32)
    coords[:n] = np.stack([dx, dy], axis=-1).astype(np.float32)
    pmask[:n] = False

    # --- 測光事前値 ---
    prior_x = build_prior_vector(row, object_id=object_id)

    return {
        "object_id": object_id,
        "sparse_x": sparse_x,
        "prior_x": prior_x,
        "obs_spectra": obs_spec,
        "obs_error": obs_err,
        "seeing": seeing_pad,
        "sigma_inst": sigma_inst_eff,  # モデル/レンダラに渡す実効分解能
        "sigma_inst_raw": sigma_inst,  # CSV の生値 (記録用)
        "dv_native": float(dv_native) if dv_native is not None and np.isfinite(float(dv_native)) else np.nan,
        "coords": coords,
        "padding_mask": pmask,
        "n_valid": n,
    }


def load_catalog(csv_path):
    """CSV カタログを読み、各天体のモデル入力辞書のリストを返す。"""
    import pandas as pd

    df = pd.read_csv(csv_path)
    missing = [c for c in S.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV に必須カラムがありません: {missing}")

    objects = []
    for _, row in df.iterrows():
        objects.append(build_object_inputs(row.to_dict()))
    return objects
