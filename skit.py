"""skit.py — SKIT: スパース 3D スペクトルからの銀河運動学推定 (ONNX, torch不要)。

概要：
    スパースな PFS 空間サンプリング由来の 3 次元スペクトルから、銀河の運動学
    パラメータ (V_max, Σ_int, PA, inc, R_turn, r_eff) を推定し、残差 χ² で当てはまりを
    診断する。onnxruntime + numpy + pandas のみで動作 (torch 不要、CPU で可)。

    ユーザーが触るのはこの skit.py のみ（内部実装は lib/ パッケージに格納）。

"""

import argparse
import os

import numpy as np
from lib import physics as P
from lib import schema as S
from lib.chi2 import chi2_common_alpha
from lib.csv_loader import load_catalog
from lib.refine import refine_catalog
from lib.renderer import NumpyRenderer

# --- 配布物のデフォルトパス (skit.py からの相対) ---
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ONNX = os.path.join(_HERE, "skit_model.onnx")
DEFAULT_CATALOG = os.path.join(_HERE, "data", "test_catalog.csv")

PARAM_NAMES = ["V_max", "Sigma_int", "PA", "inc", "R_turn", "r_eff"]
OUT_SCALE = np.array(
    S.OUT_SCALE
)  # lib/schema.py が単一の真実 (学習 pfs_model.OUT_SCALE と一致)


def _softplus(x):
    # 数値安定な softplus
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def constrain_physical_params_np(pred_mu_norm):
    """torch 版 constrain_physical_params の numpy 厳密再実装。

    pred_mu_norm: (B,7) [V_max, Σ_int, sinPA, cosPA, inc, R_turn, r_eff] 無次元
    返り値: (B,6) [V_max, Σ_int, PA(rad), inc(rad), R_turn, r_eff] 物理値

    torch 版と完全一致させること (式・定数を厳密に合わせる)。
    """
    mu = pred_mu_norm * OUT_SCALE
    v_max = _softplus(mu[:, 0])
    sigma = _softplus(mu[:, 1]) + 1.0
    sin_pa = mu[:, 2]
    cos_pa = mu[:, 3]
    pa = np.arctan2(sin_pa, cos_pa)  # 1θ, 2π周期
    inc = _sigmoid(mu[:, 4]) * (np.pi / 2.0 - 1e-3) + 1e-3
    r_turn = _softplus(mu[:, 5]) + 1e-2
    r_eff = _softplus(mu[:, 6]) + 0.1
    return np.stack([v_max, sigma, pa, inc, r_turn, r_eff], axis=-1)


def check_onnx_compat(session, onnx_path):
    """ONNX のメタデータ (export_onnx.py v3 が埋め込む out_scale / head_in_dim) と lib/schema.OUT_SCALE の整合を検査。

    旧 ONNX (OUT_SCALE [300,60,...,1.2], head 512) を v3 コード (OUT_SCALE [400,80,...,1.5]) で動かすと、
    入力形状は同じなのでエラーにならず、V_max と Σ_int が 0.75 倍・r_eff が 0.8 倍に静かに偏る。
    メタデータが無い ONNX は v3 以前の export なので警告し、onnx パッケージがあれば head 次元で判定する。
    """
    import json

    meta = session.get_modelmeta().custom_metadata_map or {}
    if "out_scale" in meta:
        os_onnx = json.loads(meta["out_scale"])
        if not np.allclose(os_onnx, OUT_SCALE):
            raise SystemExit(
                f"❌ ONNX の OUT_SCALE {os_onnx} が lib/schema.OUT_SCALE {list(OUT_SCALE)} と一致しません。\n"
                f"   {onnx_path} は別バージョンの学習モデルです。対応する lib/schema.py と組で使ってください。"
            )
        print(
            f"  ONNX metadata: version={meta.get('skit_version', '?')}, export={meta.get('export_date', '?')}, "
            f"head_in_dim={meta.get('head_in_dim', '?')} ✓ OUT_SCALE 一致"
        )
        return
    # メタデータ無し: onnx パッケージがあれば head 入力次元で v3 (519) かどうかを判定
    try:
        import onnx

        m = onnx.load(onnx_path)
        dims = {i.name: list(i.dims) for i in m.graph.initializer}
        head = [v for k, v in dims.items() if k.endswith("head.net.0.weight")]
        if head and head[0][1] != 519:
            raise SystemExit(
                f"❌ {onnx_path} は head 入力 {head[0][1]} 次元 (v3 は 519)。旧モデルです。\n"
                f"   v3 の skit_model.onnx を置くか、旧コード一式 (OUT_SCALE [300,60,...]) で使ってください。"
            )
        print(
            f"  ⚠️ ONNX にメタデータ無し (v3 以前の export)。head 入力 {head[0][1] if head else '?'} 次元で v3 と判定。"
            f" 次回 export は export_onnx.py v3 でメタデータを埋め込んでください。"
        )
    except ImportError:
        print(
            "  ⚠️ ONNX にメタデータ無し・onnx パッケージ無し: モデル版の検査をスキップ。"
            " 旧 ONNX だと V_max/Σ_int が 0.75 倍に偏ります (pip install onnx で検査可)。"
        )


def run_onnx(session, sparse_x, prior_x, padding_mask):
    """onnxruntime でモデル forward。返り値: (pred_mu, pred_std) numpy。

    prior_x: (B,7) float32 測光事前値 [reff, sin2PA, cos2PA, eps, σ_reff, σ_pa, σ_eps]。
    skit_model.onnx の入力は (sparse_features, prior, padding_mask) の 3 つ。
    """
    outputs = session.run(
        None,
        {
            "sparse_features": sparse_x.astype(np.float32),
            "prior": prior_x.astype(np.float32),
            "padding_mask": padding_mask,  # bool
        },
    )
    return outputs[0], outputs[1]  # pred_mu, pred_std


def infer_onnx(session, renderer, fibers, objects):
    """ONNX 推論 + NumpyRenderer 残差。返り値: 結果 dict リスト。"""
    sparse_x = np.stack([o["sparse_x"] for o in objects])  # (B,13,37)
    prior_x = np.stack([o["prior_x"] for o in objects])  # (B,7)
    pmask = np.stack([o["padding_mask"] for o in objects])  # (B,13) bool

    # padding 行はゼロのまま ONNX に渡す。disentangler の moment 正規化は
    # clamp ガードで 0/0 を防いでおり、padding 行は SetEncoder のマスク平均と
    # chi2 で除外されるため出力に影響しない。
    pred_mu, pred_std = run_onnx(session, sparse_x, prior_x, pmask)
    phys = constrain_physical_params_np(pred_mu)  # (B,6)
    std_phys = pred_std * OUT_SCALE  # (B,7)

    results = []
    for i, obj in enumerate(objects):
        n = obj["n_valid"]
        fibers_active = [tuple(obj["coords"][j]) for j in range(n)]
        seeing_active = list(obj["seeing"][:n])
        sigma_inst = obj[
            "sigma_inst"
        ]  # 実効値 (LSF ⊕ native ピクセル積分, csv_loader が変換済み)

        # モデルスペクトル再生成 (生スケール)
        model_spec = renderer.render(
            list(phys[i]),
            fibers_active,
            seeing_active,
            sigma_inst,
            normalize=False,
        )  # (n, spec_dim)

        obs = obj["obs_spectra"][:n]
        err = obj["obs_error"][:n]
        rchi2, alpha, resid = chi2_common_alpha(
            obs[None], model_spec[None], err[None], reduced=True
        )

        pa_std = 0.5 * (std_phys[i, 2] + std_phys[i, 3])  # 1θ: sinPA/cosPA std 平均
        std6 = [
            std_phys[i, 0],
            std_phys[i, 1],
            pa_std,
            std_phys[i, 4],
            std_phys[i, 5],
            std_phys[i, 6],
        ]
        res = {
            "object_id": obj["object_id"],
            "n_fibers": n,
            "reduced_chi2": float(rchi2[0]),
            "alpha": float(alpha[0]),
        }
        for j, nm in enumerate(PARAM_NAMES):
            res[nm] = float(phys[i, j])
            res[nm + "_std"] = float(std6[j])
        results.append(res)
    return results


def main():
    ap = argparse.ArgumentParser(
        description="SKIT: スパース3DスペクトルからのGalaxy運動学推定 (ONNX, torch不要)"
    )
    ap.add_argument(
        "csv",
        nargs="?",
        default=DEFAULT_CATALOG,
        help="入力カタログ CSV (省略時は同梱テストカタログ data/test_catalog.csv)",
    )
    ap.add_argument(
        "--onnx", default=DEFAULT_ONNX, help="ONNXモデル (既定: 同梱モデル)"
    )
    ap.add_argument("--out", default="results.csv", help="結果CSVの出力先")
    ap.add_argument(
        "--no-refine",
        action="store_true",
        help="物理リファイン (render χ² の最尤化) を行わず、ONNX 生出力のみを返す",
    )
    ap.add_argument("--nproc", type=int, default=1, help="refine の並列数")
    ap.add_argument(
        "--pa-prior-floor",
        type=float,
        default=20.0,
        help="refine の PA 事前値 σ の下限 [deg] (測光–運動学ミスアライメント)",
    )
    ap.add_argument(
        "--vsys-prior", type=float, default=30.0, help="refine の系統速度事前 σ [km/s]"
    )
    ap.add_argument(
        "--explain",
        default=None,
        help="帰属図を出す天体 ID (カンマ区切り, 'all' で全天体)。fig/explain_{id}.png に保存。refine 必須",
    )
    ap.add_argument("--fig-dir", default="fig", help="--explain の出力先")
    args = ap.parse_args()

    if not os.path.exists(args.onnx):
        ap.error(
            f"ONNXモデルが見つかりません: {args.onnx}\n"
            f"  学習済み skit_model.onnx を skit.py と同じ階層に置いてください。"
        )
    if not os.path.exists(args.csv):
        ap.error(f"カタログCSVが見つかりません: {args.csv}")

    import onnxruntime as ort

    cfg = P.PhysicsConfig()

    print(f"Loading catalog: {args.csv}")
    objects = load_catalog(args.csv)
    print(f"  {len(objects)} 天体")

    print(f"Loading ONNX model: {args.onnx}")
    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    check_onnx_compat(session, args.onnx)

    renderer = NumpyRenderer(cfg)
    fibers = P.standard_fiber_layout()

    print("Inferring (onnxruntime + numpy)...")
    results = infer_onnx(session, renderer, fibers, objects)

    import pandas as pd

    df = pd.DataFrame(results)

    if not args.no_refine:
        # --- 物理リファイン (v3) ---
        # ONNX の点推定は Gaussian NLL の事後平均で、実データでは事前分布平均へ回帰する
        # (KMOS-3D 検証: 高 S/N で σ_int の回帰係数 0.25)。ONNX 出力を初期値に、同じ前方モデル
        # (lib/physics) で render χ² を最尤化すると shrinkage が消え (回帰係数 0.85)、χ² が
        # 真のフィット統計量になる。inc/r_eff は測光事前値に係留 (MAP)。~1 s/天体。
        print("Refining (render χ² MAP, numpy)...")
        cat_df = pd.read_csv(args.csv)
        ref = refine_catalog(
            cat_df,
            df,
            nproc=args.nproc,
            pa_prior_floor=args.pa_prior_floor,
            vsys_prior=args.vsys_prior,
        )
        raw = df.set_index("object_id").add_suffix("_raw")
        df = ref.merge(raw, left_on="object_id", right_index=True, how="left")
        # 観測量 (縮退の無い比較量): 外リング半径 1.1" での視線速度振幅
        df["v_los_1p1"] = (
            (2.0 / np.pi)
            * df["V_max"]
            * np.arctan(1.1 / df["R_turn"])
            * np.sin(df["inc"])
        )
        show_cols = (
            ["object_id", "n_fibers", "chi2_init", "reduced_chi2"]
            + PARAM_NAMES
            + ["v_sys", "refine_flag"]
        )
    else:
        show_cols = ["object_id", "n_fibers", "reduced_chi2"] + PARAM_NAMES

    df.to_csv(args.out, index=False)
    print(f"✅ 結果を保存: {args.out}")

    if args.explain:
        if args.no_refine:
            print(
                "⚠️ --explain は refine 結果を使うため --no-refine とは併用できません (スキップ)"
            )
        else:
            from lib.csv_loader import build_object_inputs
            from lib.explain import explain_object, plot_explanation

            ids = (
                list(df["object_id"])
                if args.explain == "all"
                else args.explain.split(",")
            )
            res_idx = df.set_index("object_id")

            def predict_fn(sx, px, pm):
                mu, _ = run_onnx(session, sx[None], px[None], pm[None])
                return constrain_physical_params_np(mu)[0]

            for oid in ids:
                row = cat_df[cat_df[S.COL_OBJECT_ID].astype(str) == str(oid)]
                if len(row) == 0 or oid not in res_idx.index:
                    print(f"  ⏭️ {oid}: カタログ/結果に無い")
                    continue
                row = row.iloc[0].to_dict()
                ex = explain_object(
                    build_object_inputs(row), row, res_idx.loc[oid], predict_fn
                )
                p = plot_explanation(
                    ex, os.path.join(args.fig_dir, f"explain_{oid}.png")
                )
                print(
                    f"  🖼  {p}  (χ²={ex['chi2_red']:.2f}, σ_int top fibre {int(np.argmax(ex['fisher_share'][:, 1]))}, "
                    f"V_max top {int(np.argmax(ex['fisher_share'][:, 0]))})"
                )
    print()
    with pd.option_context(
        "display.width", 200, "display.float_format", "{:.3g}".format
    ):
        print(df[show_cols].to_string(index=False))

    high = df[df["reduced_chi2"] > 3.0]
    if len(high):
        print(
            f"\n⚠️ reduced χ² > 3 (異常/単一円盤で説明困難): {high['object_id'].tolist()}"
        )
    if not args.no_refine:
        fl = df["refine_flag"].fillna("")
        fb = df[fl.str.startswith("fallback")]
        if len(fb):
            print(
                f"ℹ️ refine が縮退方向へ逃げたため V_max/R_turn/inc をネット値に戻した天体 (refine_flag 参照, フィット値は *_fit): "
                f"{fb['object_id'].tolist()}"
            )
        sj = df[fl.str.contains("sigma_jump")]
        if len(sj):
            print(
                f"ℹ️ σ_int がネット値から大きく跳ねた天体 (非円盤構造を σ が吸収している可能性): {sj['object_id'].tolist()}"
            )
        face = df[np.degrees(df["inc"]) < 25.0]
        if len(face):
            print(
                f"ℹ️ inc < 25° (V_max は sin i 縮退で不定、v_los_1p1 を参照): {face['object_id'].tolist()}"
            )


if __name__ == "__main__":
    main()
