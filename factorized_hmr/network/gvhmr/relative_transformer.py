import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat

from factorized_hmr.network.base_arch.transformer.encoder_rope import EncoderRoPEBlock, EncoderRoPEwithCABlock
from factorized_hmr.network.base_arch.transformer.layer import zero_module

from factorized_hmr.utils.net_utils import length_to_mask
from timm.models.vision_transformer import Mlp


DEFAULT_IN_ATTR = ("obs", "f_cliffcam", "f_imgseq", "f_cam_angvel")


def _normalize_in_attr(in_attr):
    if in_attr is None:
        return list(DEFAULT_IN_ATTR)
    if isinstance(in_attr, str):
        return [in_attr]
    return list(in_attr)


class NetworkEncoderRoPE(nn.Module):
    def __init__(
        self,
        # x
        output_dim=151,
        max_len=120,
        # condition
        cliffcam_dim=3,
        cam_angvel_dim=6,
        cam_t_vel_dim=3,
        imgseq_dim=1024,
        obs_rays_dim=4,
        in_attr=None,
        # intermediate
        latent_dim=512,
        num_layers=12,
        num_heads=8,
        mlp_ratio=4.0,
        # output
        pred_cam_dim=3,
        static_conf_dim=6,
        # training
        dropout=0.1,
        # other
        avgbeta=True,
        beta_tail_dim=25,
    ):
        super().__init__()

        # input
        self.output_dim = output_dim
        self.max_len = max_len

        # condition
        self.cliffcam_dim = cliffcam_dim
        self.cam_angvel_dim = cam_angvel_dim
        self.cam_t_vel_dim = cam_t_vel_dim
        self.imgseq_dim = imgseq_dim
        self.obs_rays_dim = obs_rays_dim
        self.in_attr = _normalize_in_attr(in_attr)

        # intermediate
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout

        # ===== build model ===== #
        if "obs" in self.in_attr:
            self.learned_pos_linear = nn.Linear(2, 32)
            self.learned_pos_params = nn.Parameter(torch.randn(17, 32), requires_grad=True)
            self.embed_noisyobs = Mlp(
                17 * 32, hidden_features=self.latent_dim * 2, out_features=self.latent_dim, drop=dropout
            )
        if "obs_rays" in self.in_attr:
            self.learned_ray_linear = nn.Linear(3, 32)
            self.learned_ray_params = nn.Parameter(torch.randn(17, 32), requires_grad=True)
            self.embed_obsrays = Mlp(
                17 * 32, hidden_features=self.latent_dim * 2, out_features=self.latent_dim, drop=dropout
            )

        self._build_condition_embedder()

        # Transformer
        self.blocks = nn.ModuleList(
            [
                EncoderRoPEBlock(self.latent_dim, self.num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(self.num_layers)
            ]
        )

        # Output heads
        self.final_layer = Mlp(self.latent_dim, out_features=self.output_dim)
        self.pred_cam_head = pred_cam_dim > 0  # keep extra_output for easy-loading old ckpt
        if self.pred_cam_head:
            self.pred_cam_head = Mlp(self.latent_dim, out_features=pred_cam_dim)
            self.register_buffer("pred_cam_mean", torch.tensor([1.0606, -0.0027, 0.2702]), False)
            self.register_buffer("pred_cam_std", torch.tensor([0.1784, 0.0956, 0.0764]), False)

        self.static_conf_head = static_conf_dim > 0
        if self.static_conf_head:
            self.static_conf_head = Mlp(self.latent_dim, out_features=static_conf_dim)

        self.avgbeta = avgbeta
        self.beta_tail_dim = beta_tail_dim

    def _build_condition_embedder(self):
        latent_dim = self.latent_dim
        dropout = self.dropout
        if "f_cliffcam" in self.in_attr:
            self.cliffcam_embedder = nn.Sequential(
                nn.Linear(self.cliffcam_dim, latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )
        if "f_cam_angvel" in self.in_attr and self.cam_angvel_dim > 0:
            self.cam_angvel_embedder = nn.Sequential(
                nn.Linear(self.cam_angvel_dim, latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )
        if "f_cam_t_vel" in self.in_attr and self.cam_t_vel_dim > 0:
            self.cam_t_vel_embedder = nn.Sequential(
                nn.Linear(self.cam_t_vel_dim, latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )
        if "f_imgseq" in self.in_attr and self.imgseq_dim > 0:
            self.imgseq_embedder = nn.Sequential(
                nn.LayerNorm(self.imgseq_dim),
                zero_module(nn.Linear(self.imgseq_dim, latent_dim)),
            )

    def _require_condition(self, name, value):
        if value is None:
            raise ValueError(
                f"{self.__class__.__name__}: in_attr includes '{name}', but '{name}' was not provided"
            )
        return value

    def _embed_obs(self, obs):
        obs = self._require_condition("obs", obs)
        B, L, J, C = obs.shape
        assert J == 17 and C == 3

        obs = obs.clone()
        visible_mask = obs[..., [2]] > 0.5
        obs[~visible_mask[..., 0]] = 0
        f_obs = self.learned_pos_linear(obs[..., :2])
        f_obs = f_obs * visible_mask + self.learned_pos_params.repeat(B, L, 1, 1) * ~visible_mask
        return self.embed_noisyobs(f_obs.view(B, L, -1))

    def _embed_obs_rays(self, obs_rays):
        obs_rays = self._require_condition("obs_rays", obs_rays)
        B, L, J, C = obs_rays.shape
        assert J == 17 and C == self.obs_rays_dim

        obs_rays = obs_rays.clone()
        visible_mask = obs_rays[..., [3]] > 0.5
        obs_rays[~visible_mask[..., 0]] = 0
        f_obs_rays = self.learned_ray_linear(obs_rays[..., :3])
        f_obs_rays = f_obs_rays * visible_mask + self.learned_ray_params.repeat(B, L, 1, 1) * ~visible_mask
        return self.embed_obsrays(f_obs_rays.view(B, L, -1))

    def _embed_condition_tokens(
        self,
        obs=None,
        obs_rays=None,
        f_cliffcam=None,
        f_cam_angvel=None,
        f_cam_t_vel=None,
        f_imgseq=None,
    ):
        f_to_add = []
        for k in self.in_attr:
            if k == "obs":
                f_to_add.append(self._embed_obs(obs))
            elif k == "obs_rays":
                f_to_add.append(self._embed_obs_rays(obs_rays))
            elif k == "f_cliffcam":
                f_to_add.append(self.cliffcam_embedder(self._require_condition(k, f_cliffcam)))
            elif k == "f_cam_angvel":
                f_to_add.append(self.cam_angvel_embedder(self._require_condition(k, f_cam_angvel)))
            elif k == "f_cam_t_vel":
                f_to_add.append(self.cam_t_vel_embedder(self._require_condition(k, f_cam_t_vel)))
            elif k == "f_imgseq":
                f_to_add.append(self.imgseq_embedder(self._require_condition(k, f_imgseq)))
            else:
                raise ValueError(
                    f"{self.__class__.__name__}: unknown in_attr '{k}'. "
                    "Supported keys are obs, obs_rays, f_cliffcam, f_cam_angvel, f_cam_t_vel, f_imgseq."
                )

        if not f_to_add:
            raise ValueError(f"{self.__class__.__name__}: in_attr must contain at least one condition key")

        x = f_to_add[0]
        for f_delta in f_to_add[1:]:
            x = x + f_delta
        B, L = x.shape[:2]
        return x, B, L

    def forward(self, length, obs=None, obs_rays=None, f_cliffcam=None, f_cam_angvel=None,
                f_cam_t_vel=None, f_imgseq=None,
                f_dino_imgseq=None, f_dino_frame=None):
        """
        Args:
            x: None we do not use it
            timesteps: (B,)
            length: (B), valid length of x, if None then use x.shape[2]
            f_imgseq: (B, L, C)
            f_cliffcam: (B, L, 3), CLIFF-Cam parameters (bbx-detection in the full-image)
            obs: (B, L, 17, 3), noisy pose observation
            obs_rays: (B, L, 17, 4), camera ray observation plus confidence
            f_cam_angvel: (B, L, 6), Camera angular velocity
            f_cam_t_vel: (B, L, 3), Camera translation velocity
        """
        x, B, L = self._embed_condition_tokens(
            obs=obs,
            obs_rays=obs_rays,
            f_cliffcam=f_cliffcam,
            f_cam_angvel=f_cam_angvel,
            f_cam_t_vel=f_cam_t_vel,
            f_imgseq=f_imgseq,
        )

        # Setup length and make padding mask
        assert B == length.size(0)
        pmask = ~length_to_mask(length, L)  # (B, L)

        if L > self.max_len:
            attnmask = torch.ones((L, L), device=x.device, dtype=torch.bool)
            for i in range(L):
                min_ind = max(0, i - self.max_len // 2)
                max_ind = min(L, i + self.max_len // 2)
                max_ind = max(self.max_len, max_ind)
                min_ind = min(L - self.max_len, min_ind)
                attnmask[i, min_ind:max_ind] = False
        else:
            attnmask = None

        # Transformer
        for block in self.blocks:
            x = block(x, attn_mask=attnmask, tgt_key_padding_mask=pmask)

        # Output
        sample = self.final_layer(x)  # (B, L, C)
        if self.avgbeta:
            beta_start = self.output_dim - self.beta_tail_dim
            beta_end = beta_start + 10
            if beta_start < 0 or beta_end > self.output_dim:
                raise ValueError(f"Unsupported output_dim={self.output_dim} for avgbeta")

            betas = (sample[..., beta_start:beta_end] * (~pmask[..., None])).sum(1) / length[:, None]
            betas = repeat(betas, "b c -> b l c", l=L)
            sample = torch.cat([sample[..., :beta_start], betas, sample[..., beta_end:]], dim=-1)

        # Output (extra)
        pred_cam = None
        if self.pred_cam_head:
            pred_cam = self.pred_cam_head(x)
            pred_cam = pred_cam * self.pred_cam_std + self.pred_cam_mean
            torch.clamp_min_(pred_cam[..., 0], 0.25)  # min_clamp s to 0.25 (prevent negative prediction)

        static_conf_logits = None
        if self.static_conf_head:
            static_conf_logits = self.static_conf_head(x)  # (B, L, C')

        output = {
            "pred_context": x,
            "pred_x": sample,
            "pred_cam": pred_cam,
            "static_conf_logits": static_conf_logits,
        }
        return output


class NetworkEncoderRoPEwithCA(NetworkEncoderRoPE):
    def __init__(
        self,
        # x
        output_dim=151,
        max_len=120,
        # condition
        cliffcam_dim=3,
        cam_angvel_dim=6,
        cam_t_vel_dim=3,
        imgseq_dim=1024,
        obs_rays_dim=4,
        in_attr=None,
        dino_imgseq_dim=1280,
        # intermediate
        latent_dim=512,
        num_layers=12,
        num_heads=8,
        mlp_ratio=4.0,
        # output
        pred_cam_dim=3,
        static_conf_dim=6,
        # training
        dropout=0.1,
        # other
        avgbeta=True,
    ):
        super().__init__(
            output_dim=output_dim,
            max_len=max_len,
            cliffcam_dim=cliffcam_dim,
            cam_angvel_dim=cam_angvel_dim,
            cam_t_vel_dim=cam_t_vel_dim,
            imgseq_dim=imgseq_dim,
            obs_rays_dim=obs_rays_dim,
            in_attr=in_attr,
            latent_dim=latent_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            pred_cam_dim=pred_cam_dim,
            static_conf_dim=static_conf_dim,
            dropout=dropout,
            avgbeta=avgbeta,
        )
        self.dino_imgseq_dim = dino_imgseq_dim
        self.blocks = nn.ModuleList(
            [
                EncoderRoPEwithCABlock(
                    self.latent_dim,
                    self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    dropout=self.dropout,
                    context_dim=self.dino_imgseq_dim,
                )
                for _ in range(self.num_layers)
            ]
        )

    def forward(self, length, obs=None, obs_rays=None, f_cliffcam=None, f_cam_angvel=None,
                f_cam_t_vel=None, f_imgseq=None, f_dino_imgseq=None, f_dino_frame=None):
        """
        Cross-attention variant:
        - self-attend on motion tokens x
        - cross-attend to image-sequence context tokens
        """
        x, B, L = self._embed_condition_tokens(
            obs=obs,
            obs_rays=obs_rays,
            f_cliffcam=f_cliffcam,
            f_cam_angvel=f_cam_angvel,
            f_cam_t_vel=f_cam_t_vel,
            f_imgseq=f_imgseq,
        )

        context = None
        context_shape = None
        context_frame_indices = None
        def _normalize_context_frame_indices(frame_idx, bsz, tlen, device):
            if frame_idx is None:
                return torch.arange(tlen, device=device).view(1, tlen).expand(bsz, -1)
            if frame_idx.dim() == 1:
                frame_idx = frame_idx[None].expand(bsz, -1)
            if frame_idx.shape[0] != bsz:
                raise ValueError(f"f_dino_frame batch mismatch: {frame_idx.shape[0]} vs {bsz}")
            if frame_idx.shape[1] != tlen:
                raise ValueError(f"f_dino_frame length mismatch: {frame_idx.shape[1]} vs {tlen}")
            return frame_idx.to(device=device, dtype=torch.long)
        if f_dino_imgseq is not None:
            # Accept (B, L, C) or patch map (B, L, C, H, W) from dino_pool='none'.
            if f_dino_imgseq.dim() == 5:
                B0, L0, C0, H0, W0 = f_dino_imgseq.shape
                context = f_dino_imgseq.permute(0, 1, 3, 4, 2).reshape(B0, L0 * H0 * W0, C0)
                context_shape = (L0, H0, W0)
                context_frame_indices = _normalize_context_frame_indices(f_dino_frame, B0, L0, context.device)
            elif f_dino_imgseq.dim() == 3:
                B0, L0, _ = f_dino_imgseq.shape
                context = f_dino_imgseq
                context_shape = (L0, 1, 1)
                context_frame_indices = _normalize_context_frame_indices(f_dino_frame, B0, L0, context.device)
        if context is None:
            # No dino context: use one zero token (with full padding) to keep tensor shapes valid.
            context = x.new_zeros((B, 1, self.dino_imgseq_dim))
            context_shape = (1, 1, 1)
            context_frame_indices = x.new_zeros((B, 1), dtype=torch.long)

        # Setup length and make padding mask
        assert B == length.size(0)
        pmask = ~length_to_mask(length, L)  # (B, L)
        L_ctx = context.shape[1]
        if L_ctx == 1 and (f_dino_imgseq is None):
            # Keep fallback memory token valid; masking all keys leads to softmax(-inf) -> NaN.
            pmask_ctx = torch.zeros((B, 1), dtype=torch.bool, device=x.device)
        else:
            if L > 0 and (L_ctx % L) == 0:
                ctx_factor = L_ctx // L
                ctx_length = torch.clamp(length * ctx_factor, max=L_ctx)
            else:
                ctx_length = torch.clamp(length, max=L_ctx)
            pmask_ctx = ~length_to_mask(ctx_length, L_ctx)

        if L > self.max_len:
            attnmask = torch.ones((L, L), device=x.device, dtype=torch.bool)
            for i in range(L):
                min_ind = max(0, i - self.max_len // 2)
                max_ind = min(L, i + self.max_len // 2)
                max_ind = max(self.max_len, max_ind)
                min_ind = min(L - self.max_len, min_ind)
                attnmask[i, min_ind:max_ind] = False
        else:
            attnmask = None

        # Let each query position see all valid image-context tokens by default.
        memory_mask = None

        # Transformer
        for block in self.blocks:
            x = block(
                x,
                context=context,
                attn_mask=attnmask,
                tgt_key_padding_mask=pmask,
                memory_mask=memory_mask,
                memory_key_padding_mask=pmask_ctx,
                memory_shape=context_shape,
                memory_frame_indices=context_frame_indices,
            )

        # Output
        sample = self.final_layer(x)  # (B, L, C)
        if self.avgbeta:
            betas = (sample[..., 126:136] * (~pmask[..., None])).sum(1) / length[:, None]  # (B, C)
            betas = repeat(betas, "b c -> b l c", l=L)
            sample = torch.cat([sample[..., :126], betas, sample[..., 136:]], dim=-1)

        # Output (extra)
        pred_cam = None
        if self.pred_cam_head:
            pred_cam = self.pred_cam_head(x)
            pred_cam = pred_cam * self.pred_cam_std + self.pred_cam_mean
            torch.clamp_min_(pred_cam[..., 0], 0.25)

        static_conf_logits = None
        if self.static_conf_head:
            static_conf_logits = self.static_conf_head(x)

        output = {
            "pred_context": x,
            "pred_x": sample,
            "pred_cam": pred_cam,
            "static_conf_logits": static_conf_logits,
        }
        return output
