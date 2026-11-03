"""chi2.py — 観測スペクトルとモデルスペクトルの χ² 計算 (共通 α スケーリング)。

概要:
    χ² は生カタログ flux/error に対し、モデルスペクトルを全ファイバー共通の
    スケール係数 α で合わせて計算する。α はノイズ重み付き線形最小二乗の解析解。

    α* = Σ_{i,v} (flux_obs·model / error²) / Σ_{i,v} (model² / error²)

    これにより:
    - 生のカタログ flux/error をそのまま使える (加工不要)
    - ファイバー間の相対強度が χ² に効く (輝度マップ=r_eff を駆動)
    - 物理的に正しい χ² (分子分母のスケールが揃う)

"""


def _xp_of(arr):
    """配列のバックエンド (numpy or torch) を判定して返す。"""
    typ = type(arr).__module__
    if typ.startswith("torch"):
        import torch

        return torch, "torch"
    else:
        import numpy as np

        return np, "numpy"


def solve_common_alpha(flux_obs, model, inv_var, mask=None):
    """全ファイバー共通のスケール係数 α* を解析的に解く。

    flux_obs : (..., N, V)  観測フラックス (生カタログ値)
    model    : (..., N, V)  モデルスペクトル (正規化前, 内部一貫スケール)
    inv_var  : (..., N, V)  1/error²  (ノイズ重み)
    mask     : (..., N) or None  有効ファイバー (1=有効, 0=無効/パディング)

    返り値: α*  形状 (...,) — バッチごとに1つ
    """
    xp, kind = _xp_of(model)
    if mask is not None:
        # (...,N) -> (...,N,1) でブロードキャスト
        if kind == "torch":
            m = mask.unsqueeze(-1)
        else:
            m = mask[..., None]
        w = inv_var * m
    else:
        w = inv_var

    num = (flux_obs * model * w).sum(axis=(-1, -2)) if kind == "numpy" else (
        flux_obs * model * w
    ).sum(dim=(-1, -2))
    den = (model * model * w).sum(axis=(-1, -2)) if kind == "numpy" else (
        model * model * w
    ).sum(dim=(-1, -2))

    if kind == "torch":
        alpha = num / (den + 1e-12)
    else:
        alpha = num / (den + 1e-12)
    return alpha


def chi2_common_alpha(flux_obs, model, error, mask=None, reduced=False, eps=1e-12):
    """共通 α でスケールしたモデルと観測の χ² を返す。

    flux_obs : (..., N, V)
    model    : (..., N, V)  正規化前のモデルスペクトル
    error    : (..., N, V)  観測ノイズ (1σ, flux_obs と同単位)
    mask     : (..., N) or None
    reduced  : True なら自由度で割った reduced χ² を返す

    返り値:
        chi2     : (...,)  χ² (または reduced χ²)
        alpha    : (...,)  推定された共通スケール係数
        resid    : (..., N, V)  残差 (flux_obs − α·model)。可視化・診断用。
    """
    xp, kind = _xp_of(model)
    inv_var = 1.0 / (error**2 + eps)

    alpha = solve_common_alpha(flux_obs, model, inv_var, mask=mask)

    # α をブロードキャストして残差
    if kind == "torch":
        a = alpha.view(*alpha.shape, 1, 1)
    else:
        a = alpha.reshape(*alpha.shape, 1, 1)
    resid = flux_obs - a * model

    if mask is not None:
        if kind == "torch":
            m = mask.unsqueeze(-1)
        else:
            m = mask[..., None]
        weighted_sq = (resid**2) * inv_var * m
    else:
        weighted_sq = (resid**2) * inv_var

    if kind == "numpy":
        chi2 = weighted_sq.sum(axis=(-1, -2))
    else:
        chi2 = weighted_sq.sum(dim=(-1, -2))

    if reduced:
        # 自由度 = 有効データ点数 − 1 (α 1個を引く)
        V = flux_obs.shape[-1]
        if mask is not None:
            if kind == "numpy":
                n_valid = mask.sum(axis=-1) * V
            else:
                n_valid = mask.sum(dim=-1) * V
        else:
            N = flux_obs.shape[-2]
            n_valid = N * V
        dof = n_valid - 1
        if kind == "torch":
            dof = dof.clamp(min=1) if hasattr(dof, "clamp") else max(dof, 1)
        else:
            dof = xp.clip(dof, 1, None) if hasattr(dof, "__len__") else max(dof, 1)
        chi2 = chi2 / dof

    return chi2, alpha, resid
