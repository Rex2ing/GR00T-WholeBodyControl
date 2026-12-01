"""Torch-only trajectory and wrench operations for compliance motion tracking.

The A-B1-B2-C augmentation and force law follow Axellwppr/motion_tracking's
compliance branch (0526770). Curves are evaluated per environment rather than
overwriting SONIC's shared motion-library tensors.
"""

import torch


def clamp_norm(value: torch.Tensor, limit: torch.Tensor | float) -> torch.Tensor:
    limit = torch.as_tensor(limit, dtype=value.dtype, device=value.device)
    return value * (limit / value.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)


def evaluate_joint_curve(
    steps: torch.Tensor,
    original: torch.Tensor,
    knots: torch.Tensor,
    poses: torch.Tensor,
    joint_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate per-query smoothstep curves; all leading dimensions must match.

    ``knots`` ends in [A, B1, B2, C], ``poses`` in [q_A, q_B, q_C].
    The original pose is preserved outside the segment and on unselected joints.
    """
    a, b1, b2, c = knots.unbind(-1)
    q_a, q_b, q_c = poses.unbind(-2)
    s_ab = ((steps - a) / (b1 - a).clamp_min(1)).clamp(0.0, 1.0)
    s_bc = ((steps - b2) / (c - b2).clamp_min(1)).clamp(0.0, 1.0)
    s_ab = (s_ab.square() * (3 - 2 * s_ab)).unsqueeze(-1)
    s_bc = (s_bc.square() * (3 - 2 * s_bc)).unsqueeze(-1)
    q_ab = q_a + s_ab * (q_b - q_a)
    q_bc = q_b + s_bc * (q_c - q_b)
    target = torch.where((steps <= b1).unsqueeze(-1), q_ab, q_b)
    target = torch.where((steps >= b2).unsqueeze(-1), q_bc, target)
    active = (steps >= a) & (steps <= c) & joint_mask.any(-1)
    result = torch.where(active.unsqueeze(-1) & joint_mask, target, original)
    return result, active


def compliance_wrench(
    original_pos: torch.Tensor,
    target_pos: torch.Tensor,
    current_pos: torch.Tensor,
    torso_quat: torch.Tensor,
    lever_arms: torch.Tensor,
    threshold: torch.Tensor,
    stiffness: torch.Tensor,
    active: torch.Tensor,
    torque_offsets: torch.Tensor,
    net_force_limit: torch.Tensor | float,
    net_torque_limit: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return world-frame wrenches for the contact bodies followed by the torso.

    Positions for the force law are torso-local; lever arms and torque offsets
    are world-frame. Quaternion convention is wxyz. No simulator dependency.
    """
    force_local = clamp_norm((target_pos - original_pos) * stiffness[:, None], threshold[:, None])
    force_local += clamp_norm((target_pos - current_pos) * 100.0, 5.0)
    force_local = torch.where(active[:, None, None], force_local, 0.0)
    # Quaternion-vector rotation, allowing one torso orientation per environment.
    xyz = torso_quat[:, None, 1:]
    uv = torch.cross(xyz.expand_as(force_local), force_local, dim=-1)
    uuv = torch.cross(xyz.expand_as(force_local), uv, dim=-1)
    forces = force_local + 2 * (torso_quat[:, None, :1] * uv + uuv)
    torques = torch.cross(forces, torque_offsets, dim=-1)
    force_net = forces.sum(1)
    torque_net = (torch.cross(lever_arms, forces, dim=-1) + torques).sum(1)
    torso_force = clamp_norm(force_net, net_force_limit) - force_net
    torso_torque = clamp_norm(torque_net, net_torque_limit) - torque_net
    return (
        torch.cat((forces, torso_force[:, None]), dim=1),
        torch.cat((torques, torso_torque[:, None]), dim=1),
    )
