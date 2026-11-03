"""renderer.py — 微分可能 前方レンダラ (道A の中核)。

概要：
    役割: 運動学パラメータ (v_max, sigma_int, pa, inc, r_turn, r_eff) から、
    各ファイバー位置で観測されるモデルスペクトル (N_fiber, v_dim) を物理的に生成する。
    学習時は torch バックエンドで微分可能に、推論残差計算時は numpy 軽量版で動かす。
    両者は physics.py の投影式を共有し、畳み込み・積分も同一の数学を実装する。

    パイプライン:
    params
    → physics.velocity_field / intensity_field  (高解像度グリッド)
    → 3Dキューブ I·Gaussian(v - V; sigma_total),  sigma_total=sqrt(sigma_int^2+sigma_inst^2)
    → 点ごと Moffat 畳み込み (ビームスミアリング)
    → ダウンサンプル (supersample 分の平均)
    → ファイバー円形マスク内のフラックス加重平均 → モデルスペクトル

    レンダラ自体に学習パラメータは無い (物理ハード制約)。

"""

from . import physics as P


# ==========================================
# numpy 版レンダラ (推論残差用・検証リファレンス)
# ==========================================
class NumpyRenderer:
    """numpy/scipy ベースの軽量レンダラ。微分不可だが高速・依存が軽い。

    既存 generate_pair の数値リファレンスとしても用いる。
    """

    def __init__(self, cfg: P.PhysicsConfig = None):
        import numpy as np

        self.np = np
        self.cfg = cfg or P.PhysicsConfig()
        self.B = P.get_backend("numpy")

        c = self.cfg
        n = c.sim_grid_size
        ps = c.sim_pixel_scale
        yi, xi = np.indices((n, n))
        self.y_sim = (yi - n / 2 + 0.5) * ps
        self.x_sim = (xi - n / 2 + 0.5) * ps

        # 速度軸 (中心0, dv 刻み)
        self.v_axis = (np.arange(c.v_dim) - c.v_dim / 2 + 0.5) * c.dv

        # 出力グリッド座標 (ファイバーマスク用)
        no = c.out_grid_size
        pso = c.out_pixel_scale
        yo, xo = np.indices((no, no))
        self.y_out = (yo - no / 2 + 0.5) * pso
        self.x_out = (xo - no / 2 + 0.5) * pso

    def _build_cube(
        self, v_max, sigma_int, pa, inc, r_turn, r_eff, sigma_inst, anomaly=None
    ):
        """高解像度の理想キューブ I·Gaussian を構築 (シーイング適用前)。

        anomaly: None なら単一円盤のクリーン回転場。dict を渡すと速度場に
            局所クランプ (ガウシアン擾乱) を加算する。確定設計では学習で異常を
            当てに行かず、観測データに異常を混ぜて推論残差 (モデル−観測) に
            現れることを確認する用途。
            dict キー: x_c, y_c (arcsec), r_clump (arcsec), dv_clump (km/s)
        """
        np = self.np
        cfg = self.cfg
        B = self.B

        V_map = P.velocity_field(
            self.x_sim, self.y_sim, v_max, sigma_int, pa, inc, r_turn, cfg, B
        )
        I_map = P.intensity_field(self.x_sim, self.y_sim, pa, inc, r_eff, cfg, B)

        # 運動学的異常 (クランプ) を速度場に加算。畳み込み前なので、実観測同様
        # ビームスミアリングを受けた形で観測スペクトルに反映される。
        if anomaly is not None:
            x_c = anomaly["x_c"]
            y_c = anomaly["y_c"]
            r_clump = anomaly["r_clump"]
            dv_clump = anomaly["dv_clump"]
            R_dist_sq = (self.x_sim - x_c) ** 2 + (self.y_sim - y_c) ** 2
            V_anom = dv_clump * np.exp(-R_dist_sq / (2 * r_clump**2))
            V_map = V_map + V_anom

        sigma_total = np.sqrt(sigma_int**2 + sigma_inst**2)
        v3d = self.v_axis.reshape(1, 1, cfg.v_dim)
        cube = I_map[:, :, None] * np.exp(
            -0.5 * ((v3d - V_map[:, :, None]) / sigma_total) ** 2
        )
        return cube, I_map, V_map

    def _convolve_cube(self, cube, seeing_fwhm):
        """キューブ各速度チャネルを Moffat PSF で空間畳み込み (mode='same')。"""
        from scipy.signal import fftconvolve

        cfg = self.cfg
        psf = P.moffat_psf(seeing_fwhm, cfg.sim_pixel_scale, cfg, self.B)
        out = self.np.zeros_like(cube)
        for k in range(cfg.v_dim):
            out[:, :, k] = fftconvolve(cube[:, :, k], psf, mode="same")
        return out

    def _downsample(self, cube_hi):
        """supersample 分を block 平均してダウンサンプル。"""
        s = self.cfg.supersample
        no = self.cfg.out_grid_size
        # (no, s, no, s, v) に reshape して平均
        c = cube_hi.reshape(no, s, no, s, self.cfg.v_dim)
        return c.mean(axis=(1, 3))

    def render(
        self,
        params,
        fibers,
        seeing_per_fiber,
        sigma_inst,
        normalize=True,
        return_flux=False,
        anomaly=None,
    ):
        """各ファイバーのモデルスペクトルを返す。

        params: dict or sequence [v_max, sigma_int, pa, inc, r_turn, r_eff]
        fibers: list of (fx, fy) (arcsec)
        seeing_per_fiber: list/array, 長さ N_fiber (arcsec)
        sigma_inst: scalar (km/s, 天体共通)
        normalize: True なら各ファイバー max=1 に正規化 (形のみ。既存検証互換)。
            False なら内部一貫スケールの生スペクトルを返す (ファイバー間
            相対強度を保持。χ² で全ファイバー共通 α を解くために必要)。
        return_flux: True なら (specs, fiber_flux) を返す。fiber_flux は各
            ファイバーの積分フラックス (scale_value 相当, 正規化前)。
        anomaly: None でクリーン回転場。dict で速度場に局所クランプを加算
            (データ生成時の異常混入用)。キー: x_c,y_c,r_clump,dv_clump。

        返り値:
            normalize/return_flux に応じて specs (N_fiber, v_dim) か
            (specs, fiber_flux (N_fiber,))

        χ² 設計との関係:
            確定方針では χ² は生カタログ flux/error に対し、全ファイバー共通の
            スケール係数 α で model を合わせて計算する。そのため学習・推論の
            χ² 経路では normalize=False の生スペクトルを使う。正規化版は
            可視化や旧検証スクリプトの互換用。
        """
        np = self.np
        cfg = self.cfg
        v_max, sigma_int, pa, inc, r_turn, r_eff = params

        cube_hi, _, _ = self._build_cube(
            v_max, sigma_int, pa, inc, r_turn, r_eff, sigma_inst, anomaly=anomaly
        )

        # ユニーク seeing ごとに畳み込みキャッシュ
        conv_cache = {}

        def get_conv(s):
            key = round(float(s), 6)
            if key not in conv_cache:
                conv_hi = self._convolve_cube(cube_hi, s)
                conv_cache[key] = self._downsample(conv_hi)
            return conv_cache[key]

        specs = np.zeros((len(fibers), cfg.v_dim))
        fiber_flux_arr = np.zeros(len(fibers))
        for i, (fx, fy) in enumerate(fibers):
            cube_lo = get_conv(seeing_per_fiber[i])
            dist = np.sqrt((self.x_out - fx) ** 2 + (self.y_out - fy) ** 2)
            mask = dist <= cfg.fiber_radius

            # マスク内のフラックス加重平均スペクトル。
            # fiber_flux は積分総フラックス (ファイバー間の相対強度を担う)。
            i_obs = cube_lo[:, :, :].sum(axis=2)  # 各画素の総フラックス
            fiber_flux = i_obs[mask].sum()
            fiber_flux_arr[i] = fiber_flux
            if fiber_flux > 0:
                # フラックス加重平均 = マスク内総和 / 総フラックス。
                # これは「形」で、ファイバー間で比較すると相対強度が消える。
                spec_shape = cube_lo[mask, :].sum(axis=0) / fiber_flux
            else:
                spec_shape = np.zeros(cfg.v_dim)

            if normalize:
                m = spec_shape.max()
                spec = spec_shape / m if m > 0 else spec_shape
            else:
                # 生スケール: 形 × そのファイバーの絶対フラックス。
                # これでファイバー間の相対強度 (輝度マップ=r_eff の効き) が
                # スペクトル振幅として保存され、共通 α の χ² で拘束できる。
                spec = spec_shape * fiber_flux
            specs[i] = spec

        if return_flux:
            return specs, fiber_flux_arr
        return specs


# ==========================================
# torch 版レンダラ (学習用・微分可能)
# ==========================================
class TorchRenderer:
    """torch ベースの微分可能レンダラ. F.conv2d / F.interpolate を使用。

    バッチ処理対応。params は (B, 6) tensor、fibers は (N, 2)、
    seeing は (B, N)、sigma_inst は (B,) を想定。
    physics.py を torch バックエンドで共有する。
    """

    def __init__(self, cfg: P.PhysicsConfig = None, device="cpu"):
        import torch

        self.torch = torch
        self.cfg = cfg or P.PhysicsConfig()
        self.B = P.get_backend("torch")
        self.device = device

        c = self.cfg
        n = c.sim_grid_size
        ps = c.sim_pixel_scale
        yi, xi = torch.meshgrid(
            torch.arange(n, dtype=torch.float32),
            torch.arange(n, dtype=torch.float32),
            indexing="ij",
        )
        self.y_sim = ((yi - n / 2 + 0.5) * ps).to(device)
        self.x_sim = ((xi - n / 2 + 0.5) * ps).to(device)

        self.v_axis = (
            (torch.arange(c.v_dim, dtype=torch.float32) - c.v_dim / 2 + 0.5) * c.dv
        ).to(device)

        no = c.out_grid_size
        pso = c.out_pixel_scale
        yo, xo = torch.meshgrid(
            torch.arange(no, dtype=torch.float32),
            torch.arange(no, dtype=torch.float32),
            indexing="ij",
        )
        self.y_out = ((yo - no / 2 + 0.5) * pso).to(device)
        self.x_out = ((xo - no / 2 + 0.5) * pso).to(device)

        # ファイバーマスクのキャッシュ (fibers の id をキーに使い回す)。
        # マスクはファイバー配置のみに依存し、パラメータには依存しないため、
        # 一度作れば全バッチ・全エポックで再利用できる。
        self._mask_cache = {}

    def _fiber_masks(self, fibers):
        """全ファイバーの円形マスクを (N, no, no) でまとめて返す (キャッシュ付き)。

        fibers: (N, 2) tensor (arcsec) — バッチ共通座標。
        """
        torch = self.torch
        key = id(fibers)
        if key not in self._mask_cache:
            cfg = self.cfg
            # (N,1,1) と (1,no,no) のブロードキャストで一括距離計算
            fx = fibers[:, 0].view(-1, 1, 1)
            fy = fibers[:, 1].view(-1, 1, 1)
            dist = torch.sqrt(
                (self.x_out.unsqueeze(0) - fx) ** 2
                + (self.y_out.unsqueeze(0) - fy) ** 2
            )
            masks = (dist <= cfg.fiber_radius).to(self.x_out.dtype)  # (N,no,no)
            self._mask_cache[key] = masks
        return self._mask_cache[key]

    def _fiber_masks_batched(self, fibers_bn):
        """バッチごと可変座標のファイバーマスクを (B, N, no, no) で返す。

        fibers_bn: (B, N, 2) tensor (arcsec) — サンプルごとに異なる座標。
        実観測では 13 点の座標が天体ごとに微妙にずれる (位置 jitter) ため、
        バッチ共通の固定座標では χ² が破綻する。各 (b,fiber) の実座標で
        マスクを作る。キャッシュは効かない (毎回異なる座標) が、距離計算は軽い。
        """
        torch = self.torch
        cfg = self.cfg
        # fibers_bn: (B,N,2) → fx,fy: (B,N,1,1)
        fx = fibers_bn[..., 0].unsqueeze(-1).unsqueeze(-1)  # (B,N,1,1)
        fy = fibers_bn[..., 1].unsqueeze(-1).unsqueeze(-1)
        # x_out: (no,no) → (1,1,no,no)
        xo = self.x_out.view(1, 1, *self.x_out.shape)
        yo = self.y_out.view(1, 1, *self.y_out.shape)
        dist = torch.sqrt((xo - fx) ** 2 + (yo - fy) ** 2)  # (B,N,no,no)
        masks = (dist <= cfg.fiber_radius).to(self.x_out.dtype)
        return masks

    def _moffat_kernel(self, fwhm, size=31):
        """単一 seeing の Moffat カーネル (1,1,size,size) を生成。微分可能。"""
        return P.moffat_psf(
            fwhm, self.cfg.sim_pixel_scale, self.cfg, self.B, size=size
        )

    def render(
        self,
        params,
        fibers,
        seeing,
        sigma_inst,
        seeing_bin=0.05,
        normalize=True,
        return_flux=False,
    ):
        """バッチ対応の前方レンダリング (ベクトル化版)。

        params: (B, 6) [v_max, sigma_int, pa, inc, r_turn, r_eff]
        fibers: (N, 2) arcsec
        seeing: (B, N) arcsec  — 点ごと seeing をそのまま受ける
        sigma_inst: (B,) km/s
        seeing_bin: seeing をこの幅 (arcsec) で量子化してユニーク化する。
            点ごと seeing をバッチ横断で素朴にユニーク化すると組合せ爆発する
            ため、物理的に無視できる幅 (検証: 0.05 で線幅差〜1km/s) でビン化し、
            畳み込み回数をビン数に抑える。各 (b,fiber) は自分のビンの畳み込み
            結果から積分される。
        normalize: True なら各ファイバー max=1 正規化 (形のみ)。False なら
            内部一貫スケールの生スペクトル (形×fiber_flux, ファイバー間相対
            強度を保持)。χ² 共通α経路では False を使う。
        return_flux: True なら (specs, fiber_flux (B,N)) を返す。

        返り値: (B, N, v_dim)  または (specs, fiber_flux)
        """
        torch = self.torch
        F = __import__("torch.nn.functional", fromlist=["x"])
        cfg = self.cfg
        Bn = params.shape[0]
        # fibers: (N,2) 共通座標 or (B,N,2) バッチ可変座標
        N = fibers.shape[1] if fibers.dim() == 3 else fibers.shape[0]
        n = cfg.sim_grid_size
        no = cfg.out_grid_size
        s = cfg.supersample
        D = cfg.v_dim
        dev = params.device

        v_max = params[:, 0].view(Bn, 1, 1)
        sigma_int = params[:, 1].view(Bn, 1, 1)
        pa = params[:, 2].view(Bn, 1, 1)
        inc = params[:, 3].view(Bn, 1, 1)
        r_turn = params[:, 4].view(Bn, 1, 1)
        r_eff = params[:, 5].view(Bn, 1, 1)

        x = self.x_sim.unsqueeze(0)  # (1, n, n)
        y = self.y_sim.unsqueeze(0)

        V_map = P.velocity_field(x, y, v_max, sigma_int, pa, inc, r_turn, cfg, self.B)
        I_map = P.intensity_field(x, y, pa, inc, r_eff, cfg, self.B)

        sig_inst = sigma_inst.view(Bn, 1, 1)
        sigma_total = torch.sqrt(sigma_int**2 + sig_inst**2)  # (B,1,1)

        # 理想キューブ (B, v_dim, n, n)
        v3d = self.v_axis.view(1, D, 1, 1)
        Vexp = V_map.unsqueeze(1)  # (B,1,n,n)
        Iexp = I_map.unsqueeze(1)  # (B,1,n,n)
        cube = Iexp * torch.exp(-0.5 * ((v3d - Vexp) / sigma_total.unsqueeze(1)) ** 2)

        # --- seeing をビン量子化してユニーク化 ---
        # bin_idx[b,f] = そのファイバーが属するユニークビンの番号
        seeing_q = torch.round(seeing / seeing_bin) * seeing_bin  # (B,N) 量子化値
        unique_seeings, bin_idx = torch.unique(
            seeing_q, sorted=True, return_inverse=True
        )
        U = unique_seeings.shape[0]  # ユニークビン数 (≤ B*N, 実際は小さい)

        # 事前計算したファイバーマスク。
        # fibers が (B,N,2) ならバッチごと可変座標 (実観測の位置ずれ対応)、
        # (N,2) ならバッチ共通 (従来互換)。
        batched_coords = fibers.dim() == 3
        if batched_coords:
            masks_b = self._fiber_masks_batched(fibers)  # (B,N,no,no)
        else:
            masks = self._fiber_masks(fibers)  # (N,no,no)

        # --- 各ユニーク seeing で全バッチのキューブを畳み込み + ダウンサンプル ---
        # conv_lo_all: (U, B, D, no, no)
        cube_flat = cube.reshape(Bn * D, 1, n, n)
        conv_lo_list = []
        for u in range(U):
            sv = unique_seeings[u]
            # Moffat カーネルは sv に依存 (sv は微分可能だが、実用上 seeing は
            # 入力条件なので勾配を流す必要はない。値として使う)。
            psf = self._moffat_kernel(float(sv.detach())).to(dev)
            ksz = psf.shape[-1]
            psf_k = psf.view(1, 1, ksz, ksz)
            conv = F.conv2d(cube_flat, psf_k, padding=ksz // 2)  # (B*D,1,n,n)
            conv = conv.reshape(Bn, D, n, n)
            conv_lo = conv.reshape(Bn, D, no, s, no, s).mean(dim=(3, 5))  # (B,D,no,no)
            conv_lo_list.append(conv_lo)
        conv_lo_all = torch.stack(conv_lo_list, dim=0)  # (U,B,D,no,no)

        # --- 各 (b,fiber) を自分のビンのキューブに対応づけて積分 ---
        # bin_idx: (B,N) → 各ファイバーのビン番号で conv_lo_all から gather
        # 目標: per_fiber_cube[b,f] = conv_lo_all[bin_idx[b,f], b]  → (B,N,D,no,no)
        # gather を使うと巨大テンソルになるので、ビンごとにマスク積分してから
        # 該当ファイバーに散布する方が省メモリ。
        specs = torch.zeros(Bn, N, D, device=dev)
        fiber_flux_all = torch.zeros(Bn, N, device=dev)
        for u in range(U):
            conv_u = conv_lo_all[u]  # (B,D,no,no)
            i_obs = conv_u.sum(dim=1)  # (B,no,no)
            if batched_coords:
                # マスクがバッチごと: (B,N,no,no)
                # flux[b,n] = sum_{ij} mask[b,n,ij] * i_obs[b,ij]
                flux = torch.einsum("bnij,bij->bn", masks_b, i_obs)  # (B,N)
                masked_spec = torch.einsum("bnij,bdij->bnd", masks_b, conv_u)  # (B,N,D)
            else:
                # マスク共通: (N,no,no)
                flux = torch.einsum("nij,bij->bn", masks, i_obs)  # (B,N)
                masked_spec = torch.einsum("nij,bdij->bnd", masks, conv_u)  # (B,N,D)
            spec_shape = masked_spec / (flux.unsqueeze(-1) + 1e-8)  # (B,N,D) 形

            # このビンに属する (b,fiber) だけを採用
            sel = (bin_idx == u).unsqueeze(-1).to(spec_shape.dtype)  # (B,N,1)
            specs = specs + spec_shape * sel
            fiber_flux_all = fiber_flux_all + flux * sel.squeeze(-1)

        if normalize:
            # 各ファイバー最大値で正規化 (形のみ)
            m = specs.max(dim=-1, keepdim=True).values  # (B,N,1)
            specs = specs / (m + 1e-8)
        else:
            # 生スケール: 形 × fiber_flux でファイバー間相対強度を保持
            specs = specs * fiber_flux_all.unsqueeze(-1)

        if return_flux:
            return specs, fiber_flux_all
        return specs
