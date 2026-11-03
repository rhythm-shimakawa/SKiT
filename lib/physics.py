"""physics.py — PFS3D 物理モデルの「Single Source of Truth)」。

概要:
    銀河運動学の前方物理モデルを **バックエンド非依存** で定義する。
    NumPy でも PyTorch でも、同一の数式コードを呼び出せるように設計している。
    「データ生成」と「微分可能レンダラ」が投影式を二重管理することを避け、両者の数値一致を構造的に保証する。

"""

from dataclasses import dataclass


# ==========================================
# バックエンド抽象化
# ==========================================
class Backend:
    """numpy / torch を統一APIで扱うための薄いラッパ。

    投影式は cos/sin/sqrt/arctan/clamp/exp しか使わないため、これらだけを
    バックエンドごとに束ねれば、数式本体を 1 箇所で共有できる。
    """

    def __init__(self, xp, kind):
        self.xp = xp
        self.kind = kind  # "numpy" or "torch"

    # --- 初等関数 (両バックエンドで同名) ---
    def cos(self, x):
        return self.xp.cos(x)

    def sin(self, x):
        return self.xp.sin(x)

    def sqrt(self, x):
        return self.xp.sqrt(x)

    def exp(self, x):
        return self.xp.exp(x)

    def arctan(self, x):
        # numpy: arctan, torch: atan
        return self.xp.arctan(x) if self.kind == "numpy" else self.xp.atan(x)

    def clamp(self, x, lo):
        # 下限のみのクランプ (cos_inc のゼロ割れ防止などに使用)
        if self.kind == "numpy":
            return self.xp.clip(x, lo, None)
        else:
            return self.xp.clamp(x, min=lo)

    def where_zero_eps(self, x, eps=1e-5):
        """x==0 の要素を eps で置換 (R=0 でのゼロ割れ防止)。両バックエンド対応。"""
        if self.kind == "numpy":
            return self.xp.where(x == 0, eps, x)
        else:
            return self.xp.where(x == 0, self.xp.full_like(x, eps), x)


def get_backend(kind):
    if kind == "numpy":
        import numpy as np

        return Backend(np, "numpy")
    elif kind == "torch":
        import torch

        return Backend(torch, "torch")
    else:
        raise ValueError(f"unknown backend: {kind}")


# ==========================================
# 物理定数・既定設定
# ==========================================
@dataclass(frozen=True)
class PhysicsConfig:
    """データ生成・レンダラ・モデルで共有すべき物理定数。

    dv はデータ生成とモデル (LSFDisentangler) で必ず一致させること。
    """

    dv: float = 20.0  # km/s per spectral pixel
    v_dim: int = 32  # スペクトル速度チャネル数 (640 km/s 幅)
    out_grid_size: int = 32  # 出力空間グリッド
    out_pixel_scale: float = 0.168  # arcsec/pixel (出力)
    supersample: int = 2  # 内部高解像度の倍率 (アンチエイリアス)
    fiber_radius: float = 0.55  # arcsec
    moffat_beta: float = 2.6  # Moffat PSF の裾野パラメータ (Subaru 実機準拠)
    sersic_b: float = 1.6783  # I_map の指数係数 (旧実装踏襲)
    cos_inc_floor: float = 1e-2  # cos(inc) の下限 (edge-on ゼロ割れ防止)

    @property
    def sim_grid_size(self):
        return self.out_grid_size * self.supersample

    @property
    def sim_pixel_scale(self):
        return self.out_pixel_scale / self.supersample


# 標準的な13ファイバー配置 (中心 + 外側リング6 + 内側リング6)。
# pfs_dataset / 2_gen と同一。座標は arcsec。
def standard_fiber_layout():
    import numpy as np

    fibers = [(0.0, 0.0)]
    outer = np.deg2rad([0, 60, 120, 180, 240, 300])
    fibers += [(1.1 * np.cos(a), 1.1 * np.sin(a)) for a in outer]
    inner = np.deg2rad([30, 90, 150, 210, 270, 330])
    fibers += [(0.55 * np.cos(a), 0.55 * np.sin(a)) for a in inner]
    return fibers


# ==========================================
# 中核: 投影と速度場 (バックエンド非依存)
# ==========================================
def deproject_radius(x, y, pa, inc, cfg, B):
    """天球面座標 (x, y) を PA 回転し、傾斜で脱投影した銀河面半径 R_gal を返す。

    x, y   : 座標配列 (arcsec)。numpy ndarray または torch tensor。
    pa     : position angle [rad] (スカラー or バッチ tensor)
    inc    : inclination [rad]
    返り値 : (X_prime, Y_prime, R_gal)
    """
    cos_pa = B.cos(pa)
    sin_pa = B.sin(pa)

    X_prime = x * cos_pa + y * sin_pa
    Y_prime = -x * sin_pa + y * cos_pa

    cos_inc = B.clamp(B.cos(inc), cfg.cos_inc_floor)

    R_gal = B.sqrt(X_prime**2 + (Y_prime / cos_inc) ** 2)
    R_gal = B.where_zero_eps(R_gal, 1e-5)

    return X_prime, Y_prime, R_gal


def velocity_field(x, y, v_max, sigma_int, pa, inc, r_turn, cfg, B):
    """脱投影を含む正しい視線速度場 V(x, y) を返す。

    旧実装との差分: R を R_gal に置換し、傾斜による楕円変形を反映する。
    """
    X_prime, Y_prime, R_gal = deproject_radius(x, y, pa, inc, cfg, B)

    sin_inc = B.sin(inc)
    V = (
        (2.0 / 3.141592653589793)
        * v_max
        * B.arctan(R_gal / r_turn)
        * (X_prime / R_gal)
        * sin_inc
    )
    return V


def intensity_field(x, y, pa, inc, r_eff, cfg, B):
    """脱投影半径 R_gal に従う輝度マップ I(x, y)。楕円分布になる。"""
    _, _, R_gal = deproject_radius(x, y, pa, inc, cfg, B)
    I = B.exp(-cfg.sersic_b * (R_gal / r_eff) - 1.0)
    return I


# ==========================================
# Moffat PSF (バックエンド非依存の解析形)
# ==========================================
def moffat_psf(fwhm, pixel_scale, cfg, B, size=31):
    """Moffat PSF カーネルを生成して正規化 (総和=1) して返す。

    2_gen.py / pfs_dataset.py と同一の解析形。beta=cfg.moffat_beta。
    size はカーネルの一辺ピクセル数 (奇数)。
    """
    xp = B.xp
    beta = cfg.moffat_beta
    alpha = fwhm / (2.0 * (2.0 ** (1.0 / beta) - 1.0) ** 0.5)
    alpha_pix = alpha / pixel_scale

    if B.kind == "numpy":
        y, x = xp.indices((size, size))
        y = y.astype("float64")
        x = x.astype("float64")
    else:
        rng = xp.arange(size, dtype=xp.float32)
        y = rng.view(-1, 1).expand(size, size).clone()
        x = rng.view(1, -1).expand(size, size).clone()

    c = (size - 1) / 2.0
    r2 = (x - c) ** 2 + (y - c) ** 2
    psf = (beta - 1.0) / (3.141592653589793 * alpha_pix**2) * (
        1.0 + r2 / alpha_pix**2
    ) ** (-beta)
    psf = psf / psf.sum()
    return psf
