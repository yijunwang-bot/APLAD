"""VAD-Tiny encoder only. Keep official B=1 and checkpoint layout unchanged."""
import torch
from projects.mmdet3d_plugin.VAD.modules.temporal_self_attention import (
    TemporalSelfAttention, MultiScaleDeformableAttnFunction_fp32,
    multi_scale_deformable_attn_pytorch)
from projects.mmdet3d_plugin.VAD.modules.spatial_cross_attention import SpatialCrossAttention


def install():
    native_time = TemporalSelfAttention.forward
    native_space = SpatialCrossAttention.forward

    def temporal(self, query, key=None, value=None, identity=None, query_pos=None,
                 key_padding_mask=None, reference_points=None, spatial_shapes=None,
                 level_start_index=None, **kwargs):
        b, q, c = query.shape
        if b == 1:
            return native_time(self, query, key, value, identity, query_pos, key_padding_mask,
                               reference_points, spatial_shapes, level_start_index, **kwargs)
        assert self.batch_first and self.num_bev_queue == 2 and reference_points.shape[-1] == 2
        if value is None:
            value = query.repeat_interleave(2, dim=0)
        assert value.shape == (2*b, q, c) and reference_points.shape[0] == 2*b
        skip = query if identity is None else identity
        if query_pos is not None:
            query = query + query_pos
        # Encoder stacks [history_0, current_0, history_1, current_1, ...].
        joint = torch.cat([value[::2], query], dim=-1)
        values = self.value_proj(value)
        if key_padding_mask is not None:
            values = values.masked_fill(key_padding_mask[..., None], 0)
        h, l, p = self.num_heads, self.num_levels, self.num_points
        values = values.reshape(2*b, q, h, -1)
        weights = self.attention_weights(joint).reshape(b, q, h, 2, l*p).softmax(-1)
        weights = weights.permute(0, 3, 1, 2, 4).reshape(2*b, q, h, l, p).contiguous()
        offsets = self.sampling_offsets(joint).reshape(b, q, h, 2, l, p, 2)
        offsets = offsets.permute(0, 3, 1, 2, 4, 5, 6).reshape(2*b, q, h, l, p, 2)
        locations = reference_points[:, :, None, :, None] + offsets / spatial_shapes.flip(1)[:, None, :]
        if values.is_cuda:
            out = MultiScaleDeformableAttnFunction_fp32.apply(
                values, spatial_shapes, level_start_index, locations, weights, self.im2col_step)
        else:
            out = multi_scale_deformable_attn_pytorch(values, spatial_shapes, locations, weights)
        return self.dropout(self.output_proj(out.reshape(b, 2, q, c).mean(1))) + skip

    def spatial(self, query, key, value, residual=None, query_pos=None, **kwargs):
        b, q, c = query.shape
        if b == 1:
            return native_space(self, query, key, value, residual, query_pos, **kwargs)
        skip = query if residual is None else residual
        if query_pos is not None:
            query = query + query_pos
        n = self.num_cams
        mask = kwargs["bev_mask"].any(-1).transpose(0, 1)
        assert mask.shape == (b, n, q)
        # Pack visible positions independently for each (sample, camera).
        bi, ci, qi = mask.nonzero(as_tuple=True)
        slots = query.new_zeros((b, q, c))
        if bi.numel():
            positions = mask.long().cumsum(-1)[bi, ci, qi] - 1
            m = int(positions.max().item()) + 1
            flat = bi*n + ci
            queries = query.new_zeros((b*n, m, c))
            queries[flat, positions] = query[bi, qi]
            refs = kwargs["reference_points_cam"]
            points = refs.new_zeros((b*n, m, refs.size(3), 2))
            points[flat, positions] = refs[ci, bi, qi]
            out = self.deformable_attention(
                query=queries, key=key.permute(2, 0, 1, 3).reshape(b*n, -1, c),
                value=value.permute(2, 0, 1, 3).reshape(b*n, -1, c),
                reference_points=points, spatial_shapes=kwargs["spatial_shapes"],
                level_start_index=kwargs["level_start_index"])
            slots.view(b*q, c).index_add_(0, bi*q + qi, out[flat, positions])
        slots = slots / mask.sum(1).clamp_min(1).unsqueeze(-1)
        return self.dropout(self.output_proj(slots)) + skip

    TemporalSelfAttention.forward = temporal
    SpatialCrossAttention.forward = spatial
