from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

Tensor = torch.Tensor
SCALES = ("coarse", "middle", "fine")


def _choose_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class SafeGroupNorm(nn.Module):
    def __init__(self, groups: int, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        if channels < 1 or groups < 1 or channels % groups != 0:
            raise ValueError("SafeGroupNorm requires positive divisible dimensions")
        self.groups = int(groups)
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("SafeGroupNorm expects configured BCHW channels")
        return F.group_norm(x, self.groups, self.weight, self.bias, self.eps)


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=groups,
            bias=False,
        )
        self.norm = SafeGroupNorm(_choose_groups(out_channels), out_channels)
        self.activation = nn.GELU() if activation else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.norm(self.conv(x)))


class ModalityAdapter(nn.Module):
    def __init__(self, in_channels: int, channels: int) -> None:
        super().__init__()
        self.input_projection = ConvNormAct(in_channels, channels)
        self.local_depthwise = ConvNormAct(
            channels, channels, kernel_size=3, groups=channels
        )
        self.local_projection = ConvNormAct(channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        projected = self.input_projection(x)
        local = self.local_projection(self.local_depthwise(projected))
        return projected + local


class ConvFFN(nn.Module):
    def __init__(self, channels: int, expansion: int = 5) -> None:
        super().__init__()
        hidden_channels = channels * expansion
        self.input_projection = nn.Conv2d(channels, hidden_channels, 1)
        self.depthwise = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            3,
            padding=1,
            groups=hidden_channels,
        )
        self.activation = nn.GELU()
        self.output_projection = nn.Conv2d(hidden_channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.input_projection(x)
        x = self.depthwise(x)
        return self.output_projection(self.activation(x))


class PartialLargeKernelBlock(nn.Module):
    def __init__(self, channels: int, ffn_expansion: int = 5) -> None:
        super().__init__()
        active_channels = max(channels // 4, 16)
        if active_channels >= channels:
            raise ValueError("PartialLargeKernelBlock requires bypass channels")
        self.active_channels = int(active_channels)
        self.input_norm = SafeGroupNorm(_choose_groups(channels), channels)
        self.channel_projection = nn.Conv2d(channels, channels, 1)
        self.local_depthwise = nn.Conv2d(
            active_channels,
            active_channels,
            3,
            padding=1,
            groups=active_channels,
        )
        self.large_depthwise = nn.Conv2d(
            active_channels,
            active_channels,
            7,
            padding=3,
            groups=active_channels,
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Conv2d(active_channels, active_channels, 1)
        self.active_activation = nn.GELU()
        self.output_projection = nn.Conv2d(channels, channels, 1)
        self.ffn_norm = SafeGroupNorm(_choose_groups(channels), channels)
        self.ffn = ConvFFN(channels, expansion=ffn_expansion)

    def forward(self, x: Tensor) -> Tensor:
        projected = self.channel_projection(self.input_norm(x))
        active = projected[:, : self.active_channels]
        bypass = projected[:, self.active_channels :]
        local_result = self.local_depthwise(active)
        large_result = self.large_depthwise(active)
        channel_gate = torch.sigmoid(self.channel_gate(self.global_pool(active)))
        active_result = self.active_activation(
            local_result + large_result + active * channel_gate
        )
        distilled = torch.cat((active_result, bypass), dim=1)
        first_residual = x + self.output_projection(distilled)
        return first_residual + self.ffn(self.ffn_norm(first_residual))


class PatchDownsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.downsample = ConvNormAct(
            in_channels, out_channels, kernel_size=3, stride=2
        )
        self.local_depthwise = ConvNormAct(
            out_channels, out_channels, kernel_size=3, groups=out_channels
        )
        self.local_projection = ConvNormAct(
            out_channels, out_channels, kernel_size=1
        )

    def forward(self, x: Tensor) -> Tensor:
        downsampled = self.downsample(x)
        local = self.local_projection(self.local_depthwise(downsampled))
        return downsampled + local


class SharedKernelPrivateNormDownsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.shared_conv = nn.Conv2d(
            in_channels, out_channels, 3, stride=2, padding=1, bias=False
        )
        groups = _choose_groups(out_channels)
        self.ir_norm = SafeGroupNorm(groups, out_channels)
        self.vis_norm = SafeGroupNorm(groups, out_channels)
        self.activation = nn.GELU()

    def forward(self, ir: Tensor, vis: Tensor) -> Tuple[Tensor, Tensor]:
        ir_downsampled = self.activation(self.ir_norm(self.shared_conv(ir)))
        vis_downsampled = self.activation(self.vis_norm(self.shared_conv(vis)))
        return ir_downsampled, vis_downsampled


class MultiScaleEncoder(nn.Module):
    def __init__(self, in_channels: int, base_dim: int, ffn_expansion: int = 2,
                 depths: Optional[Mapping[str, int]] = None) -> None:
        super().__init__()
        if type(ffn_expansion) is not int or ffn_expansion < 1:
            raise ValueError("encoder FFN expansion must be a positive integer")
        depths = _scale_parameters(depths, (4, 2, 2), "encoder_depths", 1)
        fine_channels = base_dim
        middle_channels = base_dim * 2
        coarse_channels = base_dim * 4

        self.ir_adapter = ModalityAdapter(in_channels, fine_channels)
        self.ir_fine_blocks = nn.ModuleList(
            PartialLargeKernelBlock(fine_channels, ffn_expansion) for _ in range(depths["fine"])
        )
        self.ir_downsample1 = PatchDownsample(fine_channels, middle_channels)
        self.ir_middle_blocks = nn.ModuleList(
            PartialLargeKernelBlock(middle_channels, ffn_expansion) for _ in range(depths["middle"])
        )

        self.vis_adapter = ModalityAdapter(in_channels, fine_channels)
        self.vis_fine_blocks = nn.ModuleList(
            PartialLargeKernelBlock(fine_channels, ffn_expansion) for _ in range(depths["fine"])
        )
        self.vis_downsample1 = PatchDownsample(fine_channels, middle_channels)
        self.vis_middle_blocks = nn.ModuleList(
            PartialLargeKernelBlock(middle_channels, ffn_expansion) for _ in range(depths["middle"])
        )

        self.shared_downsample2 = SharedKernelPrivateNormDownsample(
            middle_channels, coarse_channels
        )
        self.shared_coarse_blocks = nn.ModuleList(
            PartialLargeKernelBlock(coarse_channels, ffn_expansion) for _ in range(depths["coarse"])
        )

    @staticmethod
    def _apply_blocks(x: Tensor, blocks: nn.ModuleList) -> Tensor:
        for block in blocks:
            x = block(x)
        return x

    def forward(
        self, ir: Tensor, vis: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        ir_fine = self._apply_blocks(self.ir_adapter(ir), self.ir_fine_blocks)
        ir_middle = self._apply_blocks(
            self.ir_downsample1(ir_fine), self.ir_middle_blocks
        )
        vis_fine = self._apply_blocks(
            self.vis_adapter(vis), self.vis_fine_blocks
        )
        vis_middle = self._apply_blocks(
            self.vis_downsample1(vis_fine), self.vis_middle_blocks
        )
        ir_coarse, vis_coarse = self.shared_downsample2(ir_middle, vis_middle)
        for block in self.shared_coarse_blocks:
            ir_coarse = block(ir_coarse)
            vis_coarse = block(vis_coarse)
        return (
            ir_fine,
            vis_fine,
            ir_middle,
            vis_middle,
            ir_coarse,
            vis_coarse,
        )


def _safe_normalize(x: Tensor, fallback: Tensor, dim: int, eps: float) -> Tensor:
    magnitude = torch.linalg.vector_norm(x, ord=2, dim=dim, keepdim=True)
    normalized = x / magnitude.clamp_min(eps)
    return torch.where(magnitude < eps, fallback, normalized)


def _unit_direction(x: Tensor, eps: float) -> Tensor:
    fallback = x.new_zeros(1, x.shape[1], 1, 1)
    fallback[:, 0] = 1.0
    return _safe_normalize(x, fallback, dim=1, eps=eps)


def _scale_parameters(
    values: Optional[Mapping[str, int]],
    defaults: Tuple[int, int, int],
    parameter_name: str,
    minimum: int,
) -> Dict[str, int]:
    names = ("coarse", "middle", "fine")
    if values is None:
        values = dict(zip(names, defaults))
    if not isinstance(values, Mapping) or set(values) != set(names):
        raise ValueError(f"{parameter_name} must specify coarse, middle and fine")
    if any(type(values[name]) is not int or values[name] < minimum for name in names):
        raise ValueError(f"{parameter_name} values must be integers >= {minimum}")
    return {name: values[name] for name in names}


class ValueAdapter(nn.Module):
    def __init__(
        self, prototype_dim: int, residual_scale: float, hidden_multiplier: int
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        hidden = prototype_dim * hidden_multiplier
        self.adapter = nn.Sequential(
            nn.Conv2d(prototype_dim, hidden, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, prototype_dim, 1, bias=True),
        )

    def reset_output_projection(self) -> None:
        nn.init.normal_(self.adapter[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.residual_scale * self.adapter(x)


class UnifiedHypersphericalDecoupledEmbedding(nn.Module):
    def __init__(
        self,
        base_dim: int,
        prototype_dim: int,
        num_prototypes: int,
        feature_residual_scale: float,
        eps: float,
        value_hidden_multipliers: Mapping[str, int],
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.fine_projection = nn.Conv2d(base_dim, prototype_dim, 1, bias=False)
        self.middle_projection = nn.Conv2d(
            base_dim * 2, prototype_dim, 1, bias=False
        )
        self.coarse_projection = nn.Conv2d(
            base_dim * 4, prototype_dim, 1, bias=False
        )
        self.value_adapters = nn.ModuleDict({
            name: nn.ModuleDict({
                modality: ValueAdapter(
                    prototype_dim, feature_residual_scale, value_hidden_multipliers[name]
                )
                for modality in ("ir", "vis")
            })
            for name in ("coarse", "middle", "fine")
        })
        self.base_prototypes = nn.Parameter(
            torch.empty(num_prototypes, prototype_dim)
        )

    def reset_prototypes(self) -> None:
        with torch.no_grad():
            self.base_prototypes.normal_(0.0, 1.0)
            self.base_prototypes.copy_(
                F.normalize(self.base_prototypes, dim=-1, eps=self.eps)
            )

    def _project_pair(
        self, name: str, projection: nn.Conv2d, ir: Tensor, vis: Tensor
    ) -> Dict[str, Tensor]:
        x_ir, x_vis = projection(ir), projection(vis)
        return {
            "key_ir": _unit_direction(x_ir, self.eps),
            "key_vis": _unit_direction(x_vis, self.eps),
            "value_ir": self.value_adapters[name]["ir"](x_ir),
            "value_vis": self.value_adapters[name]["vis"](x_vis),
        }

    def forward(
        self,
        ir_fine: Tensor,
        vis_fine: Tensor,
        ir_middle: Tensor,
        vis_middle: Tensor,
        ir_coarse: Tensor,
        vis_coarse: Tensor,
    ) -> Tuple[Dict[str, Dict[str, Tensor]], Tensor]:
        scales = {
            "coarse": self._project_pair(
                "coarse", self.coarse_projection, ir_coarse, vis_coarse
            ),
            "middle": self._project_pair(
                "middle", self.middle_projection, ir_middle, vis_middle
            ),
            "fine": self._project_pair(
                "fine", self.fine_projection, ir_fine, vis_fine
            ),
        }
        fallback = self.base_prototypes.new_zeros(1, self.base_prototypes.shape[1])
        fallback[:, 0] = 1.0
        normalized_base = _safe_normalize(
            self.base_prototypes, fallback, dim=-1, eps=self.eps
        )
        prototypes = normalized_base.unsqueeze(0).expand(ir_fine.shape[0], -1, -1)
        return scales, prototypes


class PrototypeRefinementBlock(nn.Module):
    def __init__(
        self, prototype_dim: int, expansion: int, residual_scale: float
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.norm = nn.LayerNorm(prototype_dim, elementwise_affine=True)
        self.input_projection = nn.Linear(prototype_dim, expansion * prototype_dim, bias=True)
        self.activation = nn.GELU()
        self.output_projection = nn.Linear(expansion * prototype_dim, prototype_dim, bias=True)

    def reset_output_projection(self) -> None:
        nn.init.normal_(self.output_projection.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, prototypes: Tensor) -> Tensor:
        refined = self.output_projection(
            self.activation(self.input_projection(self.norm(prototypes)))
        )
        return prototypes + self.residual_scale * refined


class PrototypeUpdateBlock(nn.Module):
    def __init__(
        self,
        prototype_dim: int,
        route_tau: float,
        eps: float,
        refine_depth: int,
        ffn_expansion: int,
        refine_residual_scale: float,
    ) -> None:
        super().__init__()
        self.route_tau = float(route_tau)
        self.eps = float(eps)
        self.gru = nn.GRUCell(2 * prototype_dim, prototype_dim)
        self.read_softmax = nn.Softmax(dim=-1)
        self.refine_blocks = nn.ModuleList(
            PrototypeRefinementBlock(prototype_dim, ffn_expansion, refine_residual_scale)
            for _ in range(refine_depth)
        )

    def reset_gru(self) -> None:
        with torch.no_grad():
            for weight in self.gru.weight_ih.chunk(3, dim=0):
                nn.init.xavier_uniform_(weight)
            for weight in self.gru.weight_hh.chunk(3, dim=0):
                nn.init.orthogonal_(weight)
            nn.init.zeros_(self.gru.bias_ih)
            nn.init.zeros_(self.gru.bias_hh)
            dimension = self.gru.hidden_size
            self.gru.bias_ih[dimension:2 * dimension].fill_(0.5)

    def _read_direction(self, prototypes: Tensor, key: Tensor) -> Tensor:
        key_flat = key.flatten(2)
        logits = torch.matmul(prototypes, key_flat) / self.route_tau
        read_weights = self.read_softmax(logits)
        return torch.matmul(read_weights, key_flat.transpose(1, 2))

    def forward(self, previous: Tensor, key_ir: Tensor, key_vis: Tensor) -> Tensor:
        read_ir = self._read_direction(previous, key_ir)
        read_vis = self._read_direction(previous, key_vis)
        update_input = torch.cat((read_ir, read_vis), dim=-1)
        dimension = previous.shape[-1]
        updated = self.gru(
            update_input.reshape(-1, 2 * dimension), previous.reshape(-1, dimension)
        ).reshape_as(previous)
        p_gru = _safe_normalize(updated, previous, dim=-1, eps=self.eps)
        p_refined = p_gru
        for block in self.refine_blocks:
            p_refined = block(p_refined)
        return _safe_normalize(p_refined, p_gru, dim=-1, eps=self.eps)


class ScalePrototypeRouter(nn.Module):
    def __init__(self, route_tau: float) -> None:
        super().__init__()
        self.route_tau = float(route_tau)
        self.assignment_softmax = nn.Softmax(dim=1)
        self.read_softmax = nn.Softmax(dim=-1)

    def forward(
        self, key: Tensor, value: Tensor, prototypes: Tensor
    ) -> Tuple[Tensor, Tensor]:
        batch, _, height, width = key.shape
        logits = torch.matmul(prototypes, key.flatten(2)) / self.route_tau
        assignment = self.assignment_softmax(logits).reshape(
            batch, prototypes.shape[1], height, width
        )
        read_weights = self.read_softmax(logits)
        content_tokens = torch.matmul(read_weights, value.flatten(2).transpose(1, 2))
        return assignment, content_tokens


class HierarchicalPrototypeRouting(nn.Module):
    def __init__(
        self,
        prototype_dim: int,
        route_tau: float,
        eps: float,
        refine_depths: Mapping[str, int],
        ffn_expansion: int,
        refine_residual_scale: float,
    ) -> None:
        super().__init__()
        self.updates = nn.ModuleDict({
            name: PrototypeUpdateBlock(
                prototype_dim, route_tau, eps, refine_depths[name],
                ffn_expansion, refine_residual_scale,
            )
            for name in ("coarse", "middle", "fine")
        })
        self.routers = nn.ModuleDict({
            name: ScalePrototypeRouter(route_tau)
            for name in ("coarse", "middle", "fine")
        })

    def forward(
        self, prototypes: Tensor, scales: Mapping[str, Mapping[str, Tensor]]
    ) -> Dict[str, Dict[str, Tensor]]:
        routes = {}
        for name in ("coarse", "middle", "fine"):
            scale = scales[name]
            prototypes = self.updates[name](
                prototypes, scale["key_ir"], scale["key_vis"]
            )
            assignment_ir, tokens_ir = self.routers[name](
                scale["key_ir"], scale["value_ir"], prototypes
            )
            assignment_vis, tokens_vis = self.routers[name](
                scale["key_vis"], scale["value_vis"], prototypes
            )
            routes[name] = {
                "prototypes": prototypes,
                "assignments": {"ir": assignment_ir, "vis": assignment_vis},
                "content_tokens": {"ir": tokens_ir, "vis": tokens_vis},
            }
        return routes


class PrototypeContentModulator(nn.Module):
    def __init__(self, dimension: int, hidden_dim: int = 48,
                 conditioning: str = "prototype_content", eps: float = 1e-6) -> None:
        super().__init__()
        if conditioning not in {"prototype_content", "prototype"}:
            raise ValueError("conditioning must be prototype_content or prototype")
        self.conditioning = conditioning
        self.eps = float(eps)
        self.mlp = nn.Sequential(nn.Linear(3 * dimension, hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, 2))

    def reset_output_projection(self) -> None:
        nn.init.normal_(self.mlp[-1].weight, std=1e-3)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, prototypes: Tensor, tokens_ir: Tensor, tokens_vis: Tensor) -> Tensor:
        # FP32 统计避免半精度平方上溢。
        ir, vis = tokens_ir.float(), tokens_vis.float()
        rms = ((ir.square().mean(-1, keepdim=True)
                + vis.square().mean(-1, keepdim=True)) * 0.5 + self.eps).sqrt()
        ir, vis = (ir / rms).to(prototypes.dtype), (vis / rms).to(prototypes.dtype)
        if self.conditioning == "prototype":
            ir, vis = torch.zeros_like(ir), torch.zeros_like(vis)
        return self.mlp(torch.cat((prototypes, ir, vis), dim=-1)).sigmoid()


class FeatureRefinementBlock(nn.Module):
    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        self.norm = SafeGroupNorm(_choose_groups(channels), channels)
        self.ffn = ConvFFN(channels, expansion)

    def forward(self, features: Tensor) -> Tensor:
        return features + self.ffn(self.norm(features))


class ScaleFeatureReconstruction(nn.Module):
    def __init__(self, dimension: int, channels: int, hidden_dim: int,
                 expansion: int, content_mode: str, conditioning: str,
                 modulation_position: str, eps: float) -> None:
        super().__init__()
        self.content_mode = content_mode
        self.modulation_position = modulation_position
        self.local_projection = nn.Conv2d(2 * dimension, channels, 1)
        self.context_projection = (
            nn.Conv2d(2 * dimension, channels, 1, bias=False)
            if content_mode != "value_only" else None
        )
        self.modulator = (
            PrototypeContentModulator(dimension, hidden_dim, conditioning, eps)
            if content_mode == "modulated_read" else None
        )
        self.refine = FeatureRefinementBlock(channels, expansion)

    @staticmethod
    def read_context(assignment: Tensor, tokens: Tensor, gates: Tensor,
                     position: str = "before") -> Tensor:
        if position == "before":
            # 重新归一化会抵消门控的整体缩放。
            return torch.einsum("bkhw,bkd->bdhw", assignment, tokens * gates[..., None])
        context = torch.einsum("bkhw,bkd->bdhw", assignment, tokens)
        pixel_gate = torch.einsum("bkhw,bk->bhw", assignment, gates).unsqueeze(1)
        return context * pixel_gate

    def forward(self, scale: Mapping[str, Tensor], route: Mapping,
                previous: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        features = self.local_projection(torch.cat((scale["value_ir"], scale["value_vis"]), 1))
        gates = None
        if self.context_projection is not None:
            tokens = route["content_tokens"]
            if self.modulator is None:
                gates = tokens["ir"].new_ones((*tokens["ir"].shape[:2], 2))
            else:
                gates = self.modulator(route["prototypes"], tokens["ir"], tokens["vis"])
            assignments = route["assignments"]
            ir_from_vis = self.read_context(assignments["ir"], tokens["vis"],
                                            gates[..., 0], self.modulation_position)
            vis_from_ir = self.read_context(assignments["vis"], tokens["ir"],
                                            gates[..., 1], self.modulation_position)
            features = features + self.context_projection(torch.cat((ir_from_vis, vis_from_ir), 1))
        if previous is not None:
            features = features + previous
        return self.refine(features), gates


class PrototypeModulatedFeatureReconstruction(nn.Module):
    def __init__(self, dimension: int, channels: int = 96, hidden_dim: int = 48,
                 expansion: int = 2, content_mode: str = "modulated_read",
                 conditioning: str = "prototype_content", modulation_position: str = "before",
                 eps: float = 1e-6) -> None:
        super().__init__()
        if content_mode not in {"value_only", "plain_read", "modulated_read"}:
            raise ValueError("unknown PMFR content_mode")
        if conditioning not in {"prototype_content", "prototype"}:
            raise ValueError("unknown PMFR conditioning")
        if modulation_position not in {"before", "after"}:
            raise ValueError("modulation_position must be before or after")
        self.reconstructions = nn.ModuleDict({name: ScaleFeatureReconstruction(
            dimension, channels, hidden_dim, expansion, content_mode, conditioning,
            modulation_position, eps) for name in SCALES})
        self.upsample_projections = nn.ModuleDict({name: nn.Conv2d(channels, channels, 1)
                                                  for name in ("middle", "fine")})
        self.head = nn.Sequential(nn.Conv2d(channels, channels // 2, 3, padding=1),
                                  nn.GELU(), nn.Conv2d(channels // 2, 1, 1))

    def reset_output_head(self) -> None:
        nn.init.xavier_uniform_(self.head[0].weight)
        nn.init.zeros_(self.head[0].bias)
        nn.init.xavier_uniform_(self.head[-1].weight, gain=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, scales: Mapping, routes: Mapping, return_aux: bool = True):
        features = None
        gates = {}
        for name in SCALES:
            if features is not None:
                size = scales[name]["value_ir"].shape[-2:]
                features = self.upsample_projections[name](
                    F.interpolate(features, size=size, mode="bilinear", align_corners=False))
            features, scale_gates = self.reconstructions[name](scales[name], routes[name], features)
            if return_aux and scale_gates is not None:
                gates[name] = {"ir_from_vis": scale_gates[..., 0],
                               "vis_from_ir": scale_gates[..., 1]}
        return self.head(features).sigmoid(), gates


class PRUHFuse(nn.Module):
    def __init__(self, in_ch: int = 1, base_dim: int = 64, prototype_dim: int = 192,
                 num_prototypes: int = 16, route_tau: float = 0.25, eps: float = 1e-6,
                 uhde_content_residual_scale: float = 0.10,
                 uhde_value_hidden_multipliers: Optional[Mapping[str, int]] = None,
                 hpr_refine_depths: Optional[Mapping[str, int]] = None,
                 hpr_ffn_expansion: int = 4, hpr_refine_residual_scale: float = 0.10,
                 pmfr_channels: int = 96, pmfr_modulator_hidden_dim: int = 48,
                 pmfr_ffn_expansion: int = 2, pmfr_content_mode: str = "modulated_read",
                 pmfr_conditioning: str = "prototype_content",
                 pmfr_modulation_position: str = "before", encoder_ffn_expansion: int = 2,
                 encoder_depths: Optional[Mapping[str, int]] = None) -> None:
        super().__init__()
        if in_ch != 1:
            raise ValueError("PRUHFuse requires single-channel IR and VIS luminance")
        for name, value, minimum in (
            ("base_dim", base_dim, 17), ("prototype_dim", prototype_dim, 1),
            ("num_prototypes", num_prototypes, 2), ("pmfr_channels", pmfr_channels, 2),
            ("pmfr_modulator_hidden_dim", pmfr_modulator_hidden_dim, 1),
            ("hpr_ffn_expansion", hpr_ffn_expansion, 1), ("pmfr_ffn_expansion", pmfr_ffn_expansion, 1),
            ("encoder_ffn_expansion", encoder_ffn_expansion, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if any(not math.isfinite(x) or x <= 0 for x in (route_tau, eps)):
            raise ValueError("route_tau and eps must be finite and positive")
        if any(not math.isfinite(x) or x < 0 for x in (
                uhde_content_residual_scale, hpr_refine_residual_scale)):
            raise ValueError("residual scales must be finite and nonnegative")
        values = _scale_parameters(uhde_value_hidden_multipliers, (2, 2, 1),
                                   "uhde_value_hidden_multipliers", 1)
        depths = _scale_parameters(hpr_refine_depths, (2, 2, 1), "hpr_refine_depths", 0)
        self.encoder = MultiScaleEncoder(in_ch, base_dim, encoder_ffn_expansion, encoder_depths)
        self.uhde = UnifiedHypersphericalDecoupledEmbedding(
            base_dim, prototype_dim, num_prototypes, uhde_content_residual_scale, eps, values)
        self.hpr = HierarchicalPrototypeRouting(
            prototype_dim, route_tau, eps, depths, hpr_ffn_expansion, hpr_refine_residual_scale)
        self.pmfr = PrototypeModulatedFeatureReconstruction(
            prototype_dim, pmfr_channels, pmfr_modulator_hidden_dim, pmfr_ffn_expansion,
            pmfr_content_mode, pmfr_conditioning, pmfr_modulation_position, eps)
        self.eps = float(eps)
        self.apply(self._initialize_weights)
        self.uhde.reset_prototypes()
        for adapters in self.uhde.value_adapters.values():
            for adapter in adapters.values():
                adapter.reset_output_projection()
        for update in self.hpr.updates.values():
            update.reset_gru()
            for block in update.refine_blocks:
                block.reset_output_projection()
        for reconstruction in self.pmfr.reconstructions.values():
            if reconstruction.modulator is not None:
                reconstruction.modulator.reset_output_projection()
        self.pmfr.reset_output_head()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (SafeGroupNorm, nn.LayerNorm)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _assignment_concentration(self, assignment: Tensor) -> Tensor:
        entropy = -(assignment * assignment.clamp_min(self.eps).log()).sum(1, keepdim=True)
        return (1.0 - entropy / math.log(assignment.shape[1])).clamp(0.0, 1.0)

    def forward(self, ir: Tensor, vis: Tensor, return_aux: bool = True):
        if ir.ndim != 4 or ir.shape != vis.shape or ir.shape[1] != 1 or min(ir.shape[-2:]) < 4:
            raise ValueError("IR/VIS must have matching Bx1xHxW shapes, H/W >= 4")
        scales, prototypes = self.uhde(*self.encoder(ir, vis))
        routes = self.hpr(prototypes, scales)
        fused, gates = self.pmfr(scales, routes, return_aux)
        if not return_aux:
            return fused
        return fused, {
            "prototypes": {name: routes[name]["prototypes"] for name in SCALES},
            "assignments": {name: routes[name]["assignments"] for name in SCALES},
            "content_tokens": {name: routes[name]["content_tokens"] for name in SCALES},
            "prototype_gates": gates,
            "assignment_concentration": {
                name: {modality: self._assignment_concentration(assignment)
                       for modality, assignment in routes[name]["assignments"].items()}
                for name in SCALES},
        }

    def load_legacy_state_dict(self, state_dict: Mapping[str, Tensor]) -> Dict[str, object]:
        """加载旧版编码器、UHDE 和 HPR 的兼容权重，跳过 PMFR。"""
        current = self.state_dict()
        matched, skipped = {}, []
        for key, value in state_dict.items():
            key = key.removeprefix("module.")
            if key.startswith("uhps."):
                key = "uhde." + key[5:]
            elif key.startswith("pgpr."):
                key = "hpr." + key[5:]
            if key.startswith(("encoder.", "uhde.", "hpr.")) and key in current and value.shape == current[key].shape:
                matched[key] = value
            else:
                skipped.append(key)
        if not matched:
            raise ValueError("legacy checkpoint contains no matching encoder/UHDE/HPR tensors")
        self.load_state_dict(matched, strict=False)
        return {"loaded": sorted(matched), "skipped": sorted(skipped),
                "missing_backbone": sorted(k for k in current if not k.startswith("pmfr.") and k not in matched)}


__all__ = ["PRUHFuse", "MultiScaleEncoder", "UnifiedHypersphericalDecoupledEmbedding",
           "HierarchicalPrototypeRouting", "PrototypeContentModulator",
           "PrototypeModulatedFeatureReconstruction", "ScaleFeatureReconstruction"]
