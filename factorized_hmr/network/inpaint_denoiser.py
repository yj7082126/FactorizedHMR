import torch
import torch.nn as nn
from timm.models.vision_transformer import Mlp

from factorized_hmr.network.base_arch.embeddings.joint_embedding import JointEmbedding
from factorized_hmr.network.base_arch.embeddings.pe import PositionalEncoding
from factorized_hmr.network.base_arch.transformer.encoder_rope import EncoderRoPEBlock
from factorized_hmr.utils.net_utils import length_to_mask


class TimestepEmbedder(nn.Module):
    def __init__(self, latent_dim, sequence_pos_encoder):
        super().__init__()
        self.latent_dim = latent_dim
        self.sequence_pos_encoder = sequence_pos_encoder

        time_embed_dim = self.latent_dim
        self.time_embed = nn.Sequential(
            nn.Linear(self.latent_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

    def forward(self, timesteps):
        return self.time_embed(self.sequence_pos_encoder.pe[timesteps])


class InpaintDenoiserRoPE(nn.Module):
    """
    Diffusion denoiser for SMPLX body pose inpainting.

    Mirrors the NetworkEncoderRoPE / motion_mask_3d pattern from genmo_denoiser.py.
    Condition embedding (given_params, kp2d) is performed upstream and passed
    as a pre-computed `y["f_cond"]` tensor of shape (B, L, latent_dim).

    Inputs (denoiser forward):
        xt              : (B, L, 126)  body pose at diffusion step t
        timesteps       : (B,)         integer diffusion timesteps
        y               : dict with keys:
                            f_cond  (B, L, latent_dim)  pre-embedded condition
                            length  (B,)

    Output dict:
        pred_x        : (B, L, 126)  predicted clean body pose (all 21 joints)
        pred_x_start  : same as pred_x  (alias for diffusion compatibility)
        pred_context  : (B, L, D)    last transformer hidden state
    """

    def __init__(
        self,
        # output / input dims
        body_pose_dim: int = 126,   # 21 joints × 6D rotation  (rotation-only slice of xt)
        joint_pos_dim: int = 0,     # 21 joints × 3D position appended after rotations; 0 = disabled
        output_dim: int = 126,      # total output dim; must equal body_pose_dim + joint_pos_dim
        # transformer
        latent_dim: int = 512,
        num_layers: int = 12,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        pred_cam_dim: int = 0, 
        static_conf_dim: int = 6, 
        dropout: float = 0.1,
        max_len: int = 120,
        # Kept for backward compatibility with older configs; the current
        # inpainting-full path enforces fixed known values in the diffusion
        # wrapper via known_mask/known_x rather than inside this denoiser.
        soft_inpaint: bool = False,
        T_max: int = 1000,
        # Optional joint identity prior.
        # version0: learned (xt_dim,) bias added to xt (legacy behavior)
        # version1: per-joint latent identity added after projecting xt by joint
        # version2: per-joint multiplicative modulation on xt
        joint_id_emb: bool = False,
        joint_id_emb_version: str = "version0",
        **kwargs,
    ):
        super().__init__()

        self.body_pose_dim = body_pose_dim
        self.joint_pos_dim = joint_pos_dim
        self.xt_dim = body_pose_dim + joint_pos_dim   # total xt input width
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.max_len = max_len
        self.soft_inpaint = soft_inpaint
        self.T_max = T_max
        self.joint_id_emb = None
        if joint_id_emb:
            self.joint_id_emb = JointEmbedding(
                body_pose_dim=self.body_pose_dim,
                joint_pos_dim=self.joint_pos_dim,
                latent_dim=latent_dim,
                version=joint_id_emb_version,
            )

        # ------------------------------------------------------------------ #
        # Timestep embedding  (same as NetworkEncoderRoPE)
        # ------------------------------------------------------------------ #
        self.sequence_pos_encoder = PositionalEncoding(latent_dim, dropout=0)
        self.embed_timestep = TimestepEmbedder(latent_dim, self.sequence_pos_encoder)

        # ------------------------------------------------------------------ #
        # Merge: (f_cond + timestep_emb) + xt → latent_dim
        # xt_dim = body_pose_dim + joint_pos_dim (positions appended when enabled)
        # ------------------------------------------------------------------ #
        self.add_cond_linear = nn.Linear(latent_dim + self.xt_dim, latent_dim)

        # ------------------------------------------------------------------ #
        # Transformer backbone  (same block type as NetworkEncoderRoPE)
        # ------------------------------------------------------------------ #
        self.blocks = nn.ModuleList(
            [
                EncoderRoPEBlock(
                    latent_dim,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # ------------------------------------------------------------------ #
        # Output heads (same as NetworkEncoderRoPE)
        # ------------------------------------------------------------------ #
        self.final_layer = Mlp(latent_dim, out_features=output_dim)
        self.pred_cam_head = (
            pred_cam_dim > 0
        )  # keep extra_output for easy-loading old ckpt
        if self.pred_cam_head:
            self.pred_cam_head = Mlp(self.latent_dim, out_features=pred_cam_dim)
            self.register_buffer(
                "pred_cam_mean", torch.tensor([1.0606, -0.0027, 0.2702]), False
            )
            self.register_buffer(
                "pred_cam_std", torch.tensor([0.1784, 0.0956, 0.0764]), False
            )
            
        # Static contact confidence for 6 joints — used for BCE loss during
        # training and for pp_static_joint / process_ik during inference.
        self.static_conf_head = static_conf_dim > 0
        if self.static_conf_head:
            self.static_conf_head = Mlp(latent_dim, out_features=static_conf_dim)

    # ---------------------------------------------------------------------- #
    # Forward
    # ---------------------------------------------------------------------- #

    def forward(
        self,
        xt,
        timesteps,
        y=None,
        **kwargs,
    ):
        """
        Args:
            xt              : (B, L, 126)  body pose at diffusion step t
            timesteps       : (B,)         integer diffusion timesteps
            y               : dict with keys:
                                f_cond  (B, L, latent_dim)  pre-embedded condition
                                length  (B,)
        Returns:
            dict with pred_x, pred_x_start, pred_context
        """
        x = y["f_cond"]     # (B, L, D) — pre-embedded upstream
        length = y["length"]
        L = xt.size(1)
        B = xt.size(0)

        # ------------------------------------------------------------------ #
        # 1. Optional joint identity prior.
        # ------------------------------------------------------------------ #
        joint_latent = None
        if self.joint_id_emb is not None:
            xt, joint_latent = self.joint_id_emb(xt)

        # ------------------------------------------------------------------ #
        # 2. Add timestep embedding  (same as NetworkEncoderRoPE)
        # ------------------------------------------------------------------ #
        emb = self.embed_timestep(timesteps)  # (B, D)
        x = x + emb

        # ------------------------------------------------------------------ #
        # 3. Merge condition with noisy body pose → transformer input
        # ------------------------------------------------------------------ #
        x = self.add_cond_linear(torch.cat([x, xt], dim=-1))  # (B, L, D)
        if joint_latent is not None:
            x = x + joint_latent

        # ------------------------------------------------------------------ #
        # 4. Padding mask + optional local attention mask for long sequences
        # ------------------------------------------------------------------ #
        pmask = ~length_to_mask(length, L)  # (B, L), True = padding

        if L > self.max_len:
            attnmask = torch.ones((L, L), device=x.device, dtype=torch.bool)
            for i in range(L):
                min_ind = max(0, i - self.max_len // 2)
                max_ind = min(L, i + self.max_len // 2)
                eff_max_len = min(self.max_len, L)
                max_ind_exp = max(eff_max_len, max_ind)
                min_ind_exp = min(L - eff_max_len, min_ind)
                attnmask[i, min_ind_exp:max_ind_exp] = False
            attnmask = attnmask.unsqueeze(0)  # (1, L, L)
        else:
            attnmask = None

        # ------------------------------------------------------------------ #
        # 5. Transformer
        # ------------------------------------------------------------------ #
        for block in self.blocks:
            x = block(x, attn_mask=attnmask, tgt_key_padding_mask=pmask)

        # ------------------------------------------------------------------ #
        # 6. Output: predicted clean body pose
        # ------------------------------------------------------------------ #
        pred_body_pose = self.final_layer(x)  # (B, L, 126)

        pred_cam = None
        if self.pred_cam_head:
            pred_cam = self.pred_cam_head(x)
            pred_cam = pred_cam * self.pred_cam_std + self.pred_cam_mean
            torch.clamp_min_(
                pred_cam[..., 0], 0.25
            )  # min_clamp s to 0.25 (prevent negative prediction)

        static_conf_logits = None
        if self.static_conf_head:
            static_conf_logits = self.static_conf_head(x)  # (B, L, 6)

        return {
            "pred_x": pred_body_pose,
            "pred_x_start": pred_body_pose,
            "pred_context": x,
            "static_conf_logits": static_conf_logits,
            "pred_cam": pred_cam,
        }
