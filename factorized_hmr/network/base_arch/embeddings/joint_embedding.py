import torch
import torch.nn as nn


class JointEmbedding(nn.Module):
    def __init__(
        self,
        body_pose_dim: int,
        joint_pos_dim: int,
        latent_dim: int,
        version: str = "version0",
    ):
        super().__init__()
        self.body_pose_dim = body_pose_dim
        self.joint_pos_dim = joint_pos_dim
        self.version = version
        self.body_id_emb = None
        self.joint_id_emb = None
        self.body_joint_linear = None
        self.joint_joint_linear = None

        if version == "version0":
            self.joint_id_emb = nn.Parameter(torch.zeros(body_pose_dim + joint_pos_dim))
        elif version == "version1":
            self.body_id_emb = nn.Parameter(torch.zeros(body_pose_dim // 6, latent_dim))
            self.body_joint_linear = nn.Linear(6, latent_dim)
            if joint_pos_dim > 0:
                self.joint_id_emb = nn.Parameter(torch.zeros(joint_pos_dim // 3, latent_dim))
                self.joint_joint_linear = nn.Linear(3, latent_dim)
        elif version == "version2":
            self.body_id_emb = nn.Parameter(torch.zeros(body_pose_dim // 6))
            if joint_pos_dim > 0:
                self.joint_id_emb = nn.Parameter(torch.zeros(joint_pos_dim // 3))
        else:
            raise ValueError(f"Unknown joint_id_emb_version: {version}")

    def forward(self, xt):
        batch_size, seq_len = xt.shape[:2]
        joint_latent = None

        if self.version == "version0":
            xt = xt + self.joint_id_emb
        elif self.version == "version1":
            xt_body = xt[:, :, : self.body_pose_dim].view(
                batch_size, seq_len, self.body_pose_dim // 6, 6
            )
            joint_latent = self.body_joint_linear(xt_body) + self.body_id_emb[None, None]
            joint_latent = joint_latent.sum(dim=2)
            if self.joint_pos_dim > 0 and self.joint_id_emb is not None:
                xt_joint = xt[:, :, self.body_pose_dim : self.body_pose_dim + self.joint_pos_dim]
                xt_joint = xt_joint.view(batch_size, seq_len, self.joint_pos_dim // 3, 3)
                joint_latent = joint_latent + (
                    self.joint_joint_linear(xt_joint) + self.joint_id_emb[None, None]
                ).sum(dim=2)
        elif self.version == "version2":
            xt_body = xt[:, :, : self.body_pose_dim]
            xt_body = xt_body * (
                1 + self.body_id_emb.repeat_interleave(6).view(1, 1, self.body_pose_dim)
            )
            if self.joint_pos_dim > 0:
                xt_joint = xt[:, :, self.body_pose_dim : self.body_pose_dim + self.joint_pos_dim]
                if self.joint_id_emb is not None:
                    xt_joint = xt_joint * (
                        1
                        + self.joint_id_emb.repeat_interleave(3).view(
                            1, 1, self.joint_pos_dim
                        )
                    )
                xt = torch.cat([xt_body, xt_joint], dim=-1)
            else:
                xt = xt_body

        return xt, joint_latent
