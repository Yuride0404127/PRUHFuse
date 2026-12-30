import torch
from torch import nn
from torch.nn import functional as F

from .PRUHFuse import (
    PRUHFuse, UnifiedHypersphericalDecoupledEmbedding,
    ScaleFeatureReconstruction, SCALES,
)
VARIANTS = ('full', 'wo_uhde', 'wo_hpr', 'wo_pmfr')


class AdditiveEmbedding(UnifiedHypersphericalDecoupledEmbedding):
    def _project_pair(self, name, projection, ir, vis):
        summed = projection(ir + vis)
        return {key: summed for key in ('key_ir', 'key_vis', 'value_ir', 'value_vis')}


class AdditiveRouting(nn.Module):
    """Each pixel is its own prototype, so the assignment matrix is implicitly I."""

    def forward(self, prototypes, scales):
        return {name: {
            'dense_identity': True,
            'prototypes': (scale['key_ir'] + scale['key_vis']).flatten(2).transpose(1, 2),
            'content_tokens': {m: scale['value_' + m].flatten(2).transpose(1, 2)
                               for m in ('ir', 'vis')},
        } for name, scale in scales.items()}


class IdentityReadReconstruction(ScaleFeatureReconstruction):
    def forward(self, scale, route, previous=None):
        tokens = route['content_tokens']
        features = self.local_projection(torch.cat((scale['value_ir'], scale['value_vis']), 1))
        gates = self.modulator(route['prototypes'], tokens['ir'], tokens['vis'])
        batch, _, height, width = scale['value_ir'].shape
        ir_from_vis = scale['value_vis'] * gates[..., 0].reshape(batch, 1, height, width)
        vis_from_ir = scale['value_ir'] * gates[..., 1].reshape(batch, 1, height, width)
        features = features + self.context_projection(torch.cat((ir_from_vis, vis_from_ir), 1))
        if previous is not None:
            features = features + previous
        return self.refine(features), gates


class AdditiveReconstruction(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.output_projection = nn.Conv2d(dimension, 1, 1)
        nn.init.xavier_uniform_(self.output_projection.weight, gain=0.01)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, scales, routes, return_aux=True):
        features = None
        for name in SCALES:
            summed = scales[name]['value_ir'] + scales[name]['value_vis']
            if features is not None:
                summed = summed + F.interpolate(features, size=summed.shape[-2:],
                                                 mode='bilinear', align_corners=False)
            features = summed
        return self.output_projection(features).sigmoid(), {}


class PRUHFuseAblation(PRUHFuse):
    def __init__(self, variant='full', **params):
        if variant not in VARIANTS:
            raise ValueError(variant)
        super().__init__(**params)
        self.variant = variant
        if variant == 'wo_uhde':
            self.uhde.__class__ = AdditiveEmbedding
            del self.uhde.value_adapters
        elif variant == 'wo_hpr':
            self.hpr = AdditiveRouting()
            for reconstruction in self.pmfr.reconstructions.values():
                reconstruction.__class__ = IdentityReadReconstruction
        elif variant == 'wo_pmfr':
            self.pmfr = AdditiveReconstruction(params.get('prototype_dim', 192))

    def forward(self, ir, vis, return_aux=True):
        if self.variant != 'wo_hpr':
            return super().forward(ir, vis, return_aux)
        if ir.ndim != 4 or ir.shape != vis.shape or ir.shape[1] != 1 or min(ir.shape[-2:]) < 4:
            raise ValueError('IR/VIS must have matching Bx1xHxW shapes, H/W >= 4')
        scales, prototypes = self.uhde(*self.encoder(ir, vis))
        routes = self.hpr(prototypes, scales)
        fused, gates = self.pmfr(scales, routes, return_aux)
        if not return_aux:
            return fused
        return fused, {'prototypes': {}, 'assignments': {}, 'content_tokens': {},
                       'prototype_gates': gates, 'assignment_concentration': {},
                       'hpr_removed': True}
