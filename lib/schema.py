"""schema.py — CSV カタログ (ファイバー量 + 測光事前値) のスキーマ定義。

概要：
    実観測 CSV のカラム名・単位規約をここで一元管理する。実観測
    フォーマットが微調整されても、このファイルだけ直せば loader/infer が追従する。

"""

import math

# ==========================================
# CSV カラム名 (ここを直せば全体が追従)
# ==========================================
COL_OBJECT_ID = "object_id"
COL_DX = "dx"
COL_DY = "dy"
COL_SCALE_VALUE = "scale_value"
COL_FLUX = "flux"
COL_ERROR = "error"
COL_SEEING = "seeing"
COL_SIGMA_INST = "sigma_inst"
COL_DV_NATIVE = "dv_native"  # 任意 (v3)
# 測光事前値 (天体共通スカラー)
COL_REFF_PHOT = "reff_phot"
COL_REFF_ERR = "reff_err"
COL_PA_PHOT = "pa_phot"
COL_PA_ERR = "pa_err"
COL_ELLIP_PHOT = "ellip_phot"
COL_ELLIP_ERR = "ellip_err"

# 必須カラム一覧 (loader が存在チェックに使う)
REQUIRED_COLUMNS = [
    COL_OBJECT_ID,
    COL_DX,
    COL_DY,
    COL_SCALE_VALUE,
    COL_FLUX,
    COL_ERROR,
    COL_SEEING,
    COL_SIGMA_INST,
    COL_REFF_PHOT,
    COL_REFF_ERR,
    COL_PA_PHOT,
    COL_PA_ERR,
    COL_ELLIP_PHOT,
    COL_ELLIP_ERR,
]
OPTIONAL_COLUMNS = [COL_DV_NATIVE]

# リスト型カラム (セルにリストが入る) と スカラー型カラム の区別
LIST_COLUMNS = [COL_DX, COL_DY, COL_SCALE_VALUE, COL_SEEING]  # 1次元リスト (長さ=点数)
NESTED_LIST_COLUMNS = [COL_FLUX, COL_ERROR]  # 2次元リスト (点数 × spec_dim)
SCALAR_COLUMNS = [
    COL_SIGMA_INST,
    COL_REFF_PHOT,
    COL_REFF_ERR,
    COL_PA_PHOT,
    COL_PA_ERR,
    COL_ELLIP_PHOT,
    COL_ELLIP_ERR,
]  # スカラー (必須)
OPTIONAL_SCALAR_COLUMNS = [COL_DV_NATIVE]

# ==========================================
# 物理・モデル定数 (cfg と整合させること)
# ==========================================
SPEC_DIM = 32  # スペクトル次元 (Δv=20km/s, 640km/s 幅)
MAX_FIBERS = 13  # モデルが扱う最大ファイバー数 (padding 先)
PRIOR_DIM = 7  # 測光事前値ベクトル次元
PRIOR_REFF_MIN = 0.05  # reff の下限クリップ (arcsec, dataset と同一)
PRIOR_ELLIP_CLIP = (0.0, 0.95)  # ε のクリップ範囲 (dataset と同一)

# 正規化定数 (sparse_x 構築で使用, dataset と一致させること)
SIGMA_INST_NORM = 50.0  # sigma_inst_norm = sigma_inst / 50
SEEING_NORM = 1.5  # seeing_norm = seeing / 1.5

# 出力の無次元化スケール (学習 pfs_model.OUT_SCALE と厳密一致させること。v3 で更新)
# idx: V_max, Σ_int, sinPA, cosPA, inc, R_turn, r_eff
OUT_SCALE = [400.0, 80.0, 1.0, 1.0, 1.57, 1.0, 1.5]

# v3 学習の事前分布レンジ (pfs_dataset と同一; 分布外警告に使う)
V_MAX_RANGE = (30.0, 450.0)
SIGMA_INT_RANGE = (5.0, 120.0)
R_EFF_RANGE = (0.2, 1.8)


def sigma_inst_effective(sigma_inst, dv_native=None):
    """モデル/レンダラに渡す実効分解能 [km/s]: LSF ⊕ native ピクセル積分 (箱型, 分散 dv²/12)。

    dv_native が None/NaN/0 なら sigma_inst をそのまま返す。
    csv_loader (sparse_x の sigma_inst_norm) と refine.py の両方で必ずこれを通すこと。
    """
    try:
        dv = float(dv_native)
    except (TypeError, ValueError):
        return float(sigma_inst)
    if not math.isfinite(dv) or dv <= 0:
        return float(sigma_inst)
    return math.sqrt(float(sigma_inst) ** 2 + dv * dv / 12.0)
