"""explain.py — 1 天体の「どのファイバーが何を決めているか」を可視化。

概要:
    4 種の帰属をファイバー配置図に色付けする:
    (a) χ2_i         : refine 後のモデルに対する各ファイバーの reduced χ² (モデルから外れている場所)
    (b) Fisher 寄与率 : refine の最適点でのヤコビアン J から I_i = J_iᵀJ_i を作り、パラメータ k の情報
                    I_i[k,k] / Σ_i I_i[k,k] (そのパラメータをどのファイバーが決めているか)。
    (c) LOO Δθ      : ファイバー i を padding に落として ONNX を再推論したときの推定値の変化
                    (Set Transformer がどの点を見て答えたか)。n_valid-1 < 5 だと学習分布外なので注意表示。
    参考: 線フラックス (scale_value) と、refine 解の楕円 (r_eff, inc, PA) を重ねる。

"""

import argparse
import os

import numpy as np

try:
    from . import physics as P
    from . import refine as RF
    from . import schema as S
    from .csv_loader import build_object_inputs
except ImportError:  # 単体実行
    import physics as P  # noqa
    import schema as S
    import refine as RF
    from csv_loader import build_object_inputs

PARAM_NAMES = RF.PARAM_NAMES  # V_max, Sigma_int, PA, inc, R_turn, r_eff, v_sys


# ==========================================
# 帰属の計算
# ==========================================
def _refine_problem(row, res_row, args=None):
    """refine.py と同じ Problem を組み、結果行のパラメータを無制約座標にして返す。"""
    a = args or argparse.Namespace(
        dv_native=0.0, pixel_broadening=True, pa_prior_floor=20.0, vsys_prior=30.0
    )
    R = RF.LiteRenderer()
    fibers = list(zip(RF._parse(row["dx"]), RF._parse(row["dy"])))
    F = np.atleast_2d(RF._parse(row["flux"]))
    E = np.atleast_2d(RF._parse(row["error"]))
    seeing = RF._parse(row["seeing"])
    sigma_inst = float(row[S.COL_SIGMA_INST])
    dv = row.get(S.COL_DV_NATIVE, np.nan)
    sig_eff = (
        S.sigma_inst_effective(sigma_inst, dv) if a.pixel_broadening else sigma_inst
    )
    prior = dict(
        reff=float(row[S.COL_REFF_PHOT]),
        reff_err=float(row[S.COL_REFF_ERR]),
        pa_rad=np.radians(float(row[S.COL_PA_PHOT])),
        ellip=float(row[S.COL_ELLIP_PHOT]),
        ellip_err=float(row[S.COL_ELLIP_ERR]),
    )
    pa_sig = np.radians(max(float(row[S.COL_PA_ERR]), a.pa_prior_floor))
    prob = RF.Problem(R, F, E, fibers, seeing, sig_eff, prior, pa_sig, a.vsys_prior)
    p = np.array([res_row[k] for k in PARAM_NAMES], dtype=float)
    return prob, RF.to_u(p), fibers, F, E


def fisher_and_chi2(row, res_row, args=None):
    """refine 解での per-fibre χ²_i と Fisher 寄与率 (n_fib, 7)。"""
    prob, u, fibers, F, E = _refine_problem(row, res_row, args)
    n, D = F.shape
    r0, alpha = prob.residuals(u)
    # ヤコビアン (前進差分; refine.lm_minimize と同じ刻み)
    step = np.array([0.02, 0.02, 0.02, 0.05, 0.05, 0.02, 2.0])
    J = np.empty((r0.size, u.size))
    for k in range(u.size):
        du = np.zeros_like(u)
        du[k] = step[k]
        rk, _ = prob.residuals(u + du)
        J[:, k] = (rk - r0) / step[k]
    Jd = J[: n * D].reshape(n, D, u.size)
    r_data = r0[: n * D].reshape(n, D)
    chi2_i = (r_data**2).mean(axis=1)  # per-fibre reduced χ² (bin 平均)
    I_i = np.einsum(
        "ndk,ndk->nk", Jd, Jd
    )  # 対角 Fisher 情報 (n, 7), 無制約座標 (log V, log σ, ...)
    share = I_i / np.clip(I_i.sum(axis=0, keepdims=True), 1e-30, None)
    # 相関を含めた版: 共分散の逆 (JᵀJ) にファイバー i を除いたときの σ_k の増加率 (leave-one-out 情報)
    H = J.T @ J
    try:
        cov_full = np.linalg.inv(H)
        var_full = np.diag(cov_full)
        loo_var_ratio = np.empty((n, u.size))
        for i in range(n):
            Hi = H - Jd[i].T @ Jd[i]
            try:
                loo_var_ratio[i] = np.diag(np.linalg.inv(Hi)) / var_full
            except np.linalg.LinAlgError:
                loo_var_ratio[i] = np.nan
    except np.linalg.LinAlgError:
        loo_var_ratio = np.full((n, u.size), np.nan)
    return dict(
        fibers=np.array(fibers),
        chi2_i=chi2_i,
        fisher_share=share,
        loo_var_ratio=loo_var_ratio,
        chi2_red=prob.chi2_red(u),
        alpha=alpha,
        F=F,
        E=E,
        model=prob.model(RF.to_phys(u)) * alpha,
    )


def loo_network(obj, predict_fn):
    """ファイバー i を落として ONNX 再推論 → Δθ (n_fib, 6) と基準値 (6,)。"""
    sx, px, pm = obj["sparse_x"], obj["prior_x"], obj["padding_mask"]
    n = int(obj["n_valid"])
    base = predict_fn(sx, px, pm)
    deltas = np.zeros((n, 6))
    for i in range(n):
        sx2 = sx.copy()
        pm2 = pm.copy()
        sx2[i] = 0.0
        pm2[i] = True
        deltas[i] = predict_fn(sx2, px, pm2) - base
    # PA は 2π 周期で折り返す
    deltas[:, 2] = (deltas[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return dict(base=base, deltas=deltas, ood=(n - 1) < 5)


def explain_object(obj, row, res_row, predict_fn, args=None):
    ex = fisher_and_chi2(row, res_row, args)
    ex.update(loo_network(obj, predict_fn))
    ex["object_id"] = row[S.COL_OBJECT_ID]
    ex["refined"] = {k: float(res_row[k]) for k in PARAM_NAMES}
    ex["scale_value"] = RF._parse(row[S.COL_SCALE_VALUE])
    return ex


# ==========================================
# 図
# ==========================================
def _fibre_panel(
    ax,
    fibers,
    values,
    title,
    cmap,
    vmin=None,
    vmax=None,
    fmt="{:.2f}",
    ellipse=None,
    radius=0.30,
    center_text=True,
):
    """radius は表示用 (実開口 0.55" だと内リングが重なって読めないため縮小。配置は実座標)。"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Ellipse

    vals = np.asarray(values, float)
    if vmin is None:
        vmin = np.nanmin(vals)
    if vmax is None:
        vmax = np.nanmax(vals)
    norm = plt.Normalize(vmin, vmax)
    cm = plt.get_cmap(cmap)
    for (x, y), v in zip(fibers, vals):
        ax.add_patch(
            Circle(
                (x, y),
                radius,
                facecolor=cm(norm(v)) if np.isfinite(v) else "none",
                edgecolor="k",
                lw=0.6,
                alpha=0.95,
            )
        )
        if center_text:
            ax.text(
                x,
                y,
                fmt.format(v) if np.isfinite(v) else "—",
                ha="center",
                va="center",
                fontsize=7,
                color="w" if (np.isfinite(v) and norm(v) > 0.55) else "k",
            )
    if ellipse is not None:
        re, inc, pa = ellipse
        ax.add_patch(
            Ellipse(
                (0, 0),
                2 * re,
                2 * re * np.cos(inc),
                angle=np.degrees(pa),
                fill=False,
                ls="--",
                lw=1.0,
                color="0.3",
            )
        )
        ax.plot(
            [0, 1.6 * np.cos(pa)], [0, 1.6 * np.sin(pa)], color="0.3", lw=0.8
        )  # 接近側方向
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-2.0, 2.0)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("dx [arcsec]")
    ax.set_ylabel("dy [arcsec]")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)


def plot_explanation(ex, out_path, dpi=130):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fib = ex["fibers"]
    ref = ex["refined"]
    ell = (ref["r_eff"], ref["inc"], ref["PA"])
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    # (a) χ²_i
    _fibre_panel(
        axes[0, 0],
        fib,
        ex["chi2_i"],
        f"(a) per-fibre reduced χ²  (total {ex['chi2_red']:.2f})",
        "Reds",
        vmin=0,
        vmax=max(3.0, np.nanmax(ex["chi2_i"])),
        ellipse=ell,
    )
    # (b) Fisher share σ_int, (c) Fisher share V_max  (%)
    _fibre_panel(
        axes[0, 1],
        fib,
        100 * ex["fisher_share"][:, 1],
        "(b) Fisher information share for σ_int [%]",
        "Blues",
        vmin=0,
        fmt="{:.0f}",
        ellipse=ell,
    )
    _fibre_panel(
        axes[0, 2],
        fib,
        100 * ex["fisher_share"][:, 0],
        "(c) Fisher information share for V_max [%]",
        "Blues",
        vmin=0,
        fmt="{:.0f}",
        ellipse=ell,
    )
    # (d) LOO Δσ_int, (e) LOO ΔV_max (network)
    d = ex["deltas"]
    ood = " [n−1<5: OOD]" if ex["ood"] else ""
    lim_s = max(1.0, np.nanmax(np.abs(d[:, 1])))
    _fibre_panel(
        axes[1, 0],
        fib,
        d[:, 1],
        f"(d) network leave-one-out Δσ_int [km/s]{ood}\n(base σ_int={ex['base'][1]:.1f})",
        "RdBu_r",
        vmin=-lim_s,
        vmax=lim_s,
        fmt="{:+.1f}",
        ellipse=ell,
    )
    lim_v = max(5.0, np.nanmax(np.abs(d[:, 0])))
    _fibre_panel(
        axes[1, 1],
        fib,
        d[:, 0],
        f"(e) network leave-one-out ΔV_max [km/s]{ood}\n(base V_max={ex['base'][0]:.0f})",
        "RdBu_r",
        vmin=-lim_v,
        vmax=lim_v,
        fmt="{:+.0f}",
        ellipse=ell,
    )
    # (f) 線フラックス + refine σ の LOO 分散比 (情報を落としたときの σ_int 誤差の増加率)
    ratio = ex["loo_var_ratio"][:, 1]
    _fibre_panel(
        axes[1, 2],
        fib,
        np.sqrt(ratio),
        "(f) σ(σ_int) inflation if fibre removed (refine, incl. correlations)",
        "Purples",
        vmin=1.0,
        fmt="{:.2f}",
        ellipse=ell,
    )
    r = ref
    fig.suptitle(
        f"{ex['object_id']}  —  refined: V_max={r['V_max']:.0f} km/s, σ_int={r['Sigma_int']:.1f} km/s, "
        f'PA={np.degrees(r["PA"]):.0f}°, inc={np.degrees(r["inc"]):.0f}°, R_turn={r["R_turn"]:.2f}", r_eff={r["r_eff"]:.2f}"  '
        f"| network raw: V={ex['base'][0]:.0f}, σ={ex['base'][1]:.1f}",
        fontsize=10,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


# ==========================================
# CLI
# ==========================================
def main():
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument(
        "--results", required=True, help="skit.py の出力 (refine 済み列を使う)"
    )
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--ids", default=None, help="カンマ区切り (省略時は全天体)")
    ap.add_argument("--outdir", default="fig")
    args = ap.parse_args()

    import onnxruntime as ort

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    out_scale = np.array(S.OUT_SCALE)

    def _softplus(x):
        return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)

    def predict_fn(sx, px, pm):
        mu, _ = sess.run(
            None,
            {
                "sparse_features": sx[None].astype(np.float32),
                "prior": px[None].astype(np.float32),
                "padding_mask": pm[None],
            },
        )
        m = mu[0] * out_scale
        return np.array(
            [
                _softplus(m[0]),
                _softplus(m[1]) + 1.0,
                np.arctan2(m[2], m[3]),
                1 / (1 + np.exp(-m[4])) * (np.pi / 2 - 1e-3) + 1e-3,
                _softplus(m[5]) + 1e-2,
                _softplus(m[6]) + 0.1,
            ]
        )

    cat = pd.read_csv(args.catalog)
    res = pd.read_csv(args.results).set_index("object_id")
    ids = args.ids.split(",") if args.ids else list(res.index)
    for oid in ids:
        row = cat[cat[S.COL_OBJECT_ID] == oid].iloc[0].to_dict()
        obj = build_object_inputs(row)
        ex = explain_object(obj, row, res.loc[oid], predict_fn)
        p = plot_explanation(ex, os.path.join(args.outdir, f"explain_{oid}.png"))
        print(
            f"✅ {p}  χ²={ex['chi2_red']:.2f}  σ_int Fisher top fibre: {int(np.argmax(ex['fisher_share'][:, 1]))}, "
            f"V_max top: {int(np.argmax(ex['fisher_share'][:, 0]))}"
        )


if __name__ == "__main__":
    main()
