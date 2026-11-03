"""refine.py — SKiT 出力を初期値とする物理レンダラでの最尤 (MAP) リファイン。

概要:
    SKiT の点推定は Gaussian NLL の事後平均で、実データでは事前分布平均へ強く回帰する。
    微分可能レンダラ (physics.py と同じ前方モデル) で render χ² を直接最小化すれば、
    点推定が「事後平均」から「データ最尤」に変わり shrinkage が原理的に消える。
    DysmalPy 3D フィット (30 s〜20 min/天体) と同じことを ~1-10 s/天体 でやる位置づけ。
    ニューラルネットで合理的な解を事前探索することで、カイ二乗でベストフィット値を
    効率的に見つけることができる（スパースデータなので初めからカイ二乗だと収束しない）。

    χ2: 全ファイバー共通スケール alpha を解析的に解く。誤差はカタログ error。
    最適化: 減衰 Gauss-Newton (LM) + 前進差分ヤコビアン。
    多重初期値: (PA, PA+π) x (R_turn: SKiT 値, 0.3·r_eff) の 4 通り → 最良 χ2 を採用。
    誤差: 最適点の (JᵀJ)⁻¹ から (較正済み誤差なら形式誤差がそのまま 1sigma)。

    skit.py からは refine_catalog(catalog_df, results_df) を呼ぶか、CLI で results CSV を後処理する。
    dv_native はカタログの任意列 (schema.COL_DV_NATIVE) から取り、sigma_inst_eff = schema.sigma_inst_effective() で
    ピクセル積分の広がりを加える (csv_loader が sparse_x に入れる sigma_inst と同じ規約)。

"""

import argparse
import ast
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:  # 配布パッケージ (lib/) 内から
    from . import physics as P
    from . import schema as S
    from .csv_loader import parse_list_cell as _parse
except ImportError:  # 単体スクリプトとして (同一ディレクトリに physics.py / schema.py)
    import physics as P
    import schema as S

    try:
        from csv_loader import parse_list_cell as _parse
    except ImportError:

        def _parse(cell):
            return np.asarray(
                ast.literal_eval(cell) if isinstance(cell, str) else cell, dtype=float
            )


PARAM_NAMES = ["V_max", "Sigma_int", "PA", "inc", "R_turn", "r_eff", "v_sys"]
MAX_STEP = np.array(
    [0.5, 0.5, 0.5, 1.0, 0.7, 0.3, 30.0]
)  # 1 反復の最大更新 (log/rad/km/s)


# ==========================================
# 軽量 numpy レンダラ (renderer.NumpyRenderer と同じ数学、scipy 非依存)
# ==========================================
class LiteRenderer:
    def __init__(self, cfg=None):
        self.cfg = cfg or P.PhysicsConfig()
        self.B = P.get_backend("numpy")
        c = self.cfg
        n, ps = c.sim_grid_size, c.sim_pixel_scale
        yi, xi = np.indices((n, n))
        self.y_sim = (yi - n / 2 + 0.5) * ps
        self.x_sim = (xi - n / 2 + 0.5) * ps
        self.v_axis = (np.arange(c.v_dim) - c.v_dim / 2 + 0.5) * c.dv
        no, pso = c.out_grid_size, c.out_pixel_scale
        yo, xo = np.indices((no, no))
        self.y_out = (yo - no / 2 + 0.5) * pso
        self.x_out = (xo - no / 2 + 0.5) * pso
        self._psf_fft = {}

    def _psf_fft_for(self, seeing):
        key = round(float(seeing), 4)
        if key not in self._psf_fft:
            n = self.cfg.sim_grid_size
            psf = P.moffat_psf(seeing, self.cfg.sim_pixel_scale, self.cfg, self.B)
            k = psf.shape[0]
            # 'same' 畳み込みを FFT で: パディング後にシフト
            pad = np.zeros((n + k - 1, n + k - 1))
            pad[:k, :k] = psf
            self._psf_fft[key] = (np.fft.rfft2(pad), k)
        return self._psf_fft[key]

    def _convolve(self, cube, seeing):
        n = self.cfg.sim_grid_size
        F_psf, k = self._psf_fft_for(seeing)
        m = n + k - 1
        out = np.empty_like(cube)
        for j in range(cube.shape[2]):
            F_c = np.fft.rfft2(cube[:, :, j], s=(m, m))
            full = np.fft.irfft2(F_c * F_psf, s=(m, m))
            h = k // 2
            out[:, :, j] = full[h : h + n, h : h + n]
        return out

    def render(self, params, fibers, seeing_per_fiber, sigma_inst_eff, v_sys=0.0):
        """生スケール (normalize=False 相当) のモデルスペクトル (N_fiber, v_dim)。"""
        cfg, B = self.cfg, self.B
        v_max, sigma_int, pa, inc, r_turn, r_eff = params
        V = (
            P.velocity_field(
                self.x_sim, self.y_sim, v_max, sigma_int, pa, inc, r_turn, cfg, B
            )
            + v_sys
        )
        I = P.intensity_field(self.x_sim, self.y_sim, pa, inc, r_eff, cfg, B)
        st = np.sqrt(sigma_int**2 + sigma_inst_eff**2)
        cube = I[:, :, None] * np.exp(
            -0.5 * ((self.v_axis[None, None, :] - V[:, :, None]) / st) ** 2
        )
        s, no, D = cfg.supersample, cfg.out_grid_size, cfg.v_dim
        cache = {}
        specs = np.zeros((len(fibers), D))
        for i, (fx, fy) in enumerate(fibers):
            key = round(float(seeing_per_fiber[i]), 4)
            if key not in cache:
                conv = self._convolve(cube, seeing_per_fiber[i])
                cache[key] = conv.reshape(no, s, no, s, D).mean(axis=(1, 3))
            lo = cache[key]
            mask = np.hypot(self.x_out - fx, self.y_out - fy) <= cfg.fiber_radius
            specs[i] = lo[mask, :].sum(axis=0)  # 形×fiber_flux = マスク内総和
        return specs


# ==========================================
# パラメータ変換 (無制約 ← → 物理)
# ==========================================
INC_MAX = np.pi / 2 - 1e-3


def to_phys(u):
    lv, ls, pa, li, lr, le, vs = u
    inc = INC_MAX / (1.0 + np.exp(-li))
    return np.array([np.exp(lv), np.exp(ls), pa, inc, np.exp(lr), np.exp(le), vs])


def to_u(p):
    v, s, pa, inc, rt, re, vs = p
    x = np.clip(inc / INC_MAX, 1e-4, 1 - 1e-4)
    return np.array(
        [np.log(v), np.log(s), pa, np.log(x / (1 - x)), np.log(rt), np.log(re), vs]
    )


# ==========================================
# 残差 (データ χ² + 事前)
# ==========================================
class Problem:
    def __init__(
        self,
        R,
        F,
        E,
        fibers,
        seeing,
        sigma_inst_eff,
        prior,
        pa_prior_sigma,
        vsys_prior,
        net_prior=None,
        rt_prior=(np.log(0.2), 0.7),
    ):
        self.R, self.F, self.E = R, F, E
        self.fibers, self.seeing, self.sig = fibers, seeing, sigma_inst_eff
        self.prior = prior  # dict reff, reff_err, pa_rad, ellip, ellip_err
        self.pa_sig = pa_prior_sigma
        self.vsys_sig = vsys_prior
        # v2: ネットの予測分布を log V_max / log σ_int の事前にする (amortised posterior → MAP の事前)。
        #   dict(lv_mu, lv_sig, ls_mu, ls_sig)。None なら旧版の固定の弱い正則化。
        self.net_prior = net_prior
        # v2: log(R_turn / r_eff) ~ N(log 0.2, 0.7) (学習の一様事前 0.05–0.6 に対応)。上昇 RC の V–R_turn 縮退で
        #   R_turn が r_eff を超えて V_max が発散するのを防ぐ。
        self.rt_prior = rt_prior
        # v2: モデル不適合 (χ²_ν≫1) の天体では尤度が事前値を踏み潰す (ε 事前 σ=0.02 でも inc→0 に落ちる) ため、
        #   1 回目のフィット後に誤差を √χ²_ν 倍して (e_scale) 事前値との重みを揃えて再フィットする。
        self.e_scale = 1.0
        self.w = 1.0 / np.clip(E, 1e-30, None) ** 2
        self.n_data = F.size

    def model(self, p):
        return self.R.render(p[:6], self.fibers, self.seeing, self.sig, v_sys=p[6])

    def residuals(self, u):
        p = to_phys(u)
        M = self.model(p)
        alpha = (self.w * self.F * M).sum() / max((self.w * M * M).sum(), 1e-30)
        r_data = ((self.F - alpha * M) / self.E).ravel() / self.e_scale
        pr = self.prior
        eps = 1.0 - np.cos(p[3])
        dpa = np.angle(np.exp(1j * 2.0 * (p[2] - pr["pa_rad"])))  # 2θ の差を (−π, π] に
        if self.net_prior is not None:
            npr = self.net_prior
            r_kin = [
                (u[0] - npr["lv_mu"]) / npr["lv_sig"],  # log V_max ~ ネット予測分布
                (u[1] - npr["ls_mu"]) / npr["ls_sig"],
            ]  # log σ_int ~ ネット予測分布
        else:
            # 旧版: 弱い正則化 (log 空間の広いガウス)。発散を防ぐだけで通常の解には効かない
            r_kin = [(u[0] - np.log(200.0)) / 1.5, (u[1] - np.log(30.0)) / 1.2]
        r_prior = np.array(
            [
                (eps - pr["ellip"]) / pr["ellip_err"],
                (p[5] - pr["reff"]) / pr["reff_err"],
                dpa / (2.0 * self.pa_sig),
                p[6] / self.vsys_sig,
                r_kin[0],
                r_kin[1],
                ((u[4] - u[5]) - self.rt_prior[0])
                / self.rt_prior[1],  # log(R_turn/r_eff)
            ]
        )
        return np.concatenate([r_data, r_prior]), alpha

    def chi2_red(self, u):
        """誤差スケール (e_scale) を戻した本来の reduced χ²。"""
        r, _ = self.residuals(u)
        return float(
            ((r[: self.n_data] * self.e_scale) ** 2).sum() / max(self.n_data - 7, 1)
        )

    def n_free(self):
        return 7


def lm_minimize(prob, u0, max_iter=40, tol=1e-4, step=None):
    """減衰 Gauss–Newton。前進差分ヤコビアン。返り値 (u, cost, n_iter, converged, J)."""
    step = (
        step
        if step is not None
        else np.array([0.02, 0.02, 0.02, 0.05, 0.05, 0.02, 2.0])
    )
    u = u0.copy()
    r, _ = prob.residuals(u)
    cost = float(r @ r)
    lam = 1e-2
    converged = False
    J = None
    for it in range(max_iter):
        J = np.empty((r.size, u.size))
        for k in range(u.size):
            du = np.zeros_like(u)
            du[k] = step[k]
            rk, _ = prob.residuals(u + du)
            J[:, k] = (rk - r) / step[k]
        g = J.T @ r
        H = J.T @ J
        improved = False
        for _ in range(8):
            try:
                delta = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            delta = np.clip(delta, -MAX_STEP, MAX_STEP)  # 信頼領域 (無制約空間)
            u_new = u + delta
            r_new, _ = prob.residuals(u_new)
            c_new = float(r_new @ r_new)
            if c_new < cost:
                rel = (cost - c_new) / max(cost, 1e-30)
                u, r, cost = u_new, r_new, c_new
                lam = max(lam / 3, 1e-6)
                improved = True
                if rel < tol:
                    converged = True
                break
            lam *= 5
        if not improved:
            converged = lam > 1e3  # 進めない = 極小
            break
        if converged:
            break
    return u, cost, it + 1, converged, J


def refine_one(R, row, res_row, qc_row, args):
    fibers = list(zip(_parse(row["dx"]), _parse(row["dy"])))
    F = np.atleast_2d(_parse(row["flux"]))
    E = np.atleast_2d(_parse(row["error"]))
    seeing = _parse(row["seeing"])
    sigma_inst = float(row["sigma_inst"])
    dv_native = args.dv_native
    if S.COL_DV_NATIVE in row and np.isfinite(float(row.get(S.COL_DV_NATIVE, np.nan))):
        dv_native = float(row[S.COL_DV_NATIVE])  # カタログ任意列 (v3 schema)
    elif qc_row is not None and np.isfinite(qc_row.get("dv_native_kms", np.nan)):
        dv_native = float(qc_row["dv_native_kms"])  # kmos3d QC 互換
    sig_eff = (
        S.sigma_inst_effective(sigma_inst, dv_native)
        if args.pixel_broadening
        else sigma_inst
    )
    prior = dict(
        reff=float(row["reff_phot"]),
        reff_err=float(row["reff_err"]),
        pa_rad=np.radians(float(row["pa_phot"])),
        ellip=float(row["ellip_phot"]),
        ellip_err=float(row["ellip_err"]),
    )
    pa_sig = np.radians(max(float(row["pa_err"]), args.pa_prior_floor))

    # ネット出力 (skit.py の統合出力なら *_raw 列が生出力)
    def _net(k):
        return (
            float(res_row[k + "_raw"]) if (k + "_raw") in res_row else float(res_row[k])
        )

    net_prior = None
    if getattr(args, "net_prior_scale", 2.0) > 0:
        k = float(args.net_prior_scale)
        lo, hi = 0.15, 1.0  # 相対 σ の下限/上限 (ネット σ の較正不足と過大を抑える)
        v_mu, s_mu = max(_net("V_max"), 10.0), max(_net("Sigma_int"), 3.0)
        v_sd, s_sd = _net("V_max_std"), _net("Sigma_int_std")
        net_prior = dict(
            lv_mu=np.log(v_mu),
            lv_sig=float(np.clip(k * v_sd / v_mu, lo, hi)) if np.isfinite(v_sd) else hi,
            ls_mu=np.log(s_mu),
            ls_sig=float(np.clip(k * s_sd / s_mu, lo, hi)) if np.isfinite(s_sd) else hi,
        )
    prob = Problem(
        R,
        F,
        E,
        fibers,
        seeing,
        sig_eff,
        prior,
        pa_sig,
        args.vsys_prior,
        net_prior=net_prior,
    )

    p0 = np.array(
        [
            _net("V_max"),
            _net("Sigma_int"),
            _net("PA"),
            _net("inc"),
            _net("R_turn"),
            _net("r_eff"),
            0.0,
        ],
        dtype=float,
    )
    p0[0] = np.clip(p0[0], 10, 600)
    p0[1] = np.clip(p0[1], 3, 200)
    p0[4] = np.clip(p0[4], 0.02, 1.5)
    p0[5] = np.clip(p0[5], 0.08, 3)
    chi2_init = prob.chi2_red(to_u(p0))

    starts = []
    for dpa in (0.0, np.pi):
        for rt in (p0[4], 0.3 * p0[5]):
            q = p0.copy()
            q[2] = p0[2] + dpa
            q[4] = rt
            starts.append(q)
    best = None
    n_eval = 0
    for q in starts[: args.n_starts]:
        u, cost, nit, conv, J = lm_minimize(prob, to_u(q), max_iter=args.max_iter)
        n_eval += nit
        if best is None or cost < best[1]:
            best = (u, cost, nit, conv, J)
    u, cost, nit, conv, J = best
    # 2 パス目: モデル不適合 (χ²_ν > rescale_above) なら誤差を √χ²_ν 倍して事前値との重みを揃え、最良解から再収束
    err_scale = 1.0
    chi2_pass1 = prob.chi2_red(u)
    if chi2_pass1 > getattr(args, "rescale_above", 1.5):
        err_scale = float(np.sqrt(chi2_pass1))
        prob.e_scale = err_scale
        cands = [
            lm_minimize(prob, u, max_iter=args.max_iter),
            lm_minimize(prob, to_u(p0), max_iter=args.max_iter),
        ]
        u, cost, nit2, conv, J = min(cands, key=lambda t: t[1])
        nit += nit2
    p = to_phys(u)
    p[2] = np.angle(np.exp(1j * p[2]))  # PA を (−π, π]
    # 共分散 (無制約空間) → 物理空間へ一次伝播
    try:
        cov_u = np.linalg.inv(J.T @ J)
        jac = np.array(
            [p[0], p[1], 1.0, p[3] * (1 - p[3] / INC_MAX), p[4], p[5], 1.0]
        )  # d phys / d u
        std = np.sqrt(np.clip(np.diag(cov_u), 0, None)) * np.abs(jac)
    except np.linalg.LinAlgError:
        std = np.full(7, np.nan)
    _, alpha = prob.residuals(u)
    chi2_red = prob.chi2_red(u)
    # 形式誤差は χ²_red>1 (モデル不適合・残る誤差過小) の分だけスケール。KMOS-3D 高 S/N での
    # DysmalPy 比 z-score NMAD はスケール後も ~2 (真値側の不定性込み) なので、更に ×2 程度は見ておく。
    std = std * np.sqrt(
        max(chi2_red / err_scale**2, 1.0)
    )  # 2 パス目の誤差スケールは J に織り込み済み
    out = {
        "object_id": row["object_id"],
        "n_fibers": len(fibers),
        "chi2_init": chi2_init,
        "reduced_chi2": chi2_red,
        "alpha": alpha,
        "n_iter": nit,
        "converged": conv,
        "dv_native": dv_native,
        "sigma_inst_eff": sig_eff,
        "err_scale": err_scale,
    }
    for k, nm in enumerate(PARAM_NAMES):
        out[nm] = p[k]
        out[nm + "_std"] = std[k]
    # 診断フラグ (v2): 縮退方向へ逃げた解を検出し、V_max/R_turn/inc をネット値に戻す (σ_int, PA, r_eff は refine 値のまま)
    flags = []
    if np.degrees(p[3]) < 25.0:
        flags.append("face_on")  # sin i 縮退: V_max 不定
    if p[4] > p[5]:
        flags.append("rising_rc")  # R_turn > r_eff: V–R_turn 縮退
    if p[0] > 3.0 * max(_net("V_max"), 30.0):
        flags.append("v_runaway")  # ネット値の 3 倍超
    if abs(np.angle(np.exp(1j * (p[2] - _net("PA"))))) > np.pi / 2:
        flags.append("pa_flip")  # 回転の向きがネットと逆 (情報のみ、置換しない)
    s_net, s_sd = _net("Sigma_int"), _net("Sigma_int_std")
    if (
        p[1] > max(2.5 * s_net, s_net + 3.0 * (s_sd if np.isfinite(s_sd) else 0.0))
        and p[1] > 40.0
    ):
        flags.append(
            "sigma_jump"
        )  # σ_int がネットから大きく跳ねた: 非円盤構造を σ が吸収している可能性 (情報のみ)
    out["refine_flag"] = ";".join(flags)
    for nm in ("V_max", "R_turn", "inc"):
        out[nm + "_fit"] = out[nm]
    if any(f in flags for f in ("face_on", "rising_rc", "v_runaway")):
        for nm in ("V_max", "R_turn", "inc"):
            out[nm] = _net(nm)
            out[nm + "_std"] = (
                _net(nm + "_std") if np.isfinite(_net(nm + "_std")) else np.nan
            )
        out["refine_flag"] = "fallback:" + out["refine_flag"]
    return out


_R = None


def _work(job):
    """プロセスプール用 (picklable)。レンダラはプロセスごとに 1 回だけ作る。"""
    global _R
    if _R is None:
        _R = LiteRenderer()
    row, res_row, qc_row, a = job
    return refine_one(_R, row, res_row, qc_row, argparse.Namespace(**a))


def refine_catalog(cat, res, nproc=1, **kw):
    """skit.py 統合用 API。cat: カタログ DataFrame (schema 準拠), res: SKiT 生出力 DataFrame
    (object_id, V_max, Sigma_int, PA, inc, R_turn, r_eff ...)。返り値: refine 結果 DataFrame。
    kw: pa_prior_floor=20.0, vsys_prior=30.0, n_starts=4, max_iter=40, dv_native=0.0, pixel_broadening=True
    """
    defaults = dict(
        dv_native=0.0,
        pixel_broadening=True,
        pa_prior_floor=20.0,
        vsys_prior=30.0,
        n_starts=4,
        max_iter=40,
        net_prior_scale=2.0,
        rescale_above=1.5,
    )
    defaults.update(kw)
    res = res.set_index("object_id") if "object_id" in res.columns else res
    cat = cat[cat["object_id"].isin(res.index)].reset_index(drop=True)
    jobs = [
        (
            cat.iloc[i].to_dict(),
            res.loc[cat.iloc[i]["object_id"]].to_dict(),
            None,
            defaults,
        )
        for i in range(len(cat))
    ]
    if nproc > 1:
        # onnxruntime 初期化後の fork はスレッドプールの既知の不安定要因になるため spawn で起動する
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(nproc, mp_context=mp.get_context("spawn")) as ex:
            rows = list(ex.map(_work, jobs, chunksize=2))
    else:
        rows = [_work(j) for j in jobs]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="data/kmos3d_yj_catalog.csv")
    ap.add_argument(
        "--results", default="data/kmos3d_yj_results.csv", help="SKiT 推論 (初期値)"
    )
    ap.add_argument(
        "--qc",
        default="",
        help="(kmos3d 互換) QC CSV の dv_native_kms を使う。通常はカタログの dv_native 列",
    )
    ap.add_argument("--out", default="data/kmos3d_yj_refined.csv")
    ap.add_argument("--only", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument(
        "--dv-native",
        type=float,
        default=0.0,
        help="QC が無い時の native ch 幅 [km/s] (0 で広がり無し)",
    )
    ap.add_argument(
        "--no-pixel-broadening", dest="pixel_broadening", action="store_false"
    )
    ap.add_argument(
        "--pa-prior-floor",
        type=float,
        default=20.0,
        help="PA 事前値 σ の下限 [deg] (測光–運動学ミスアライメント)",
    )
    ap.add_argument(
        "--vsys-prior", type=float, default=30.0, help="v_sys の事前 σ [km/s]"
    )
    ap.add_argument(
        "--net-prior-scale",
        type=float,
        default=2.0,
        help="ネット予測分布を log V/log σ の事前にする際の σ 倍率 (0 で旧版の固定正則化)",
    )
    ap.add_argument(
        "--rescale-above",
        type=float,
        default=1.5,
        help="1 パス目の χ²_ν がこれを超えたら誤差を √χ²_ν 倍して再フィット (事前値との重み合わせ)",
    )
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--max-iter", type=int, default=40)
    ap.add_argument("--nproc", type=int, default=1)
    args = ap.parse_args()

    cat = pd.read_csv(args.catalog)
    res = pd.read_csv(args.results).set_index("object_id")
    qc = (
        pd.read_csv(args.qc).set_index("object_id")
        if args.qc and os.path.exists(args.qc)
        else None
    )
    if args.only:
        cat = cat[cat.object_id.isin(args.only.split(","))]
    cat = cat.iloc[args.offset :]
    if args.limit:
        cat = cat.head(args.limit)
    cat = cat[cat.object_id.isin(res.index)]

    rows = []
    t0 = time.time()
    jobs = [
        (
            cat.iloc[i].to_dict(),
            res.loc[cat.iloc[i]["object_id"]].to_dict(),
            qc.loc[cat.iloc[i]["object_id"]].to_dict()
            if qc is not None and cat.iloc[i]["object_id"] in qc.index
            else None,
            vars(args),
        )
        for i in range(len(cat))
    ]

    if args.nproc > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(args.nproc) as ex:
            for o in ex.map(_work, jobs, chunksize=2):
                rows.append(o)
                print(
                    f"{o['object_id']}: χ² {o['chi2_init']:.2f}→{o['reduced_chi2']:.2f}, V {o['V_max']:.0f}±{o['V_max_std']:.0f}, σ {o['Sigma_int']:.1f}±{o['Sigma_int_std']:.1f}, "
                    f"inc {np.degrees(o['inc']):.0f}°, iter {o['n_iter']} {'✓' if o['converged'] else '…'}",
                    flush=True,
                )
    else:
        for j in jobs:
            o = _work(j)
            rows.append(o)
            print(
                f"{o['object_id']}: χ² {o['chi2_init']:.2f}→{o['reduced_chi2']:.2f}, V {o['V_max']:.0f}±{o['V_max_std']:.0f}, σ {o['Sigma_int']:.1f}±{o['Sigma_int_std']:.1f}, "
                f"inc {np.degrees(o['inc']):.0f}°, v_sys {o['v_sys']:+.0f}, iter {o['n_iter']} {'✓' if o['converged'] else '…'}  [{time.time() - t0:.0f}s]",
                flush=True,
            )
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"✅ {args.out}: {len(rows)} 天体, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
