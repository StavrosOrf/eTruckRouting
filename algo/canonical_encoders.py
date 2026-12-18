"""Canonical state encoders: flat, DeepSets, and heterogeneous graph.

All three consume the identical :class:`CanonicalTensors` unpacked from the
environment's flat observation, and all three emit a fixed-width state
embedding for the approved action heads.  They differ only in inductive bias.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from algo.canonical_state import (
    ACTION_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    GLOBAL_FEATURE_DIM,
    NODE_FEATURE_DIMS,
    CanonicalTensors,
)
from EVRoutingEnv.state.features import (
    ACTION_FEATURES,
    CHARGER_FEATURES,
    CUSTOMER_FEATURES,
    GLOBAL_FEATURES,
    NODE_TYPES,
    RELATION_TYPES,
    TRUCK_FEATURES,
)
from EVRoutingEnv.state.representations import CanonicalShapeSpec


STATE_ENCODER_TYPES = ("flat", "deep_sets", "hetero_graph", "attention")
_CLIP = 10.0
_EPSILON = 1e-6

IDENTITY_EDGE_DIM = 4
RAW_ID_NODE_INDICES: dict[str, tuple[int, ...]] = {
    "truck": (
        TRUCK_FEATURES.index("current_node"),
        TRUCK_FEATURES.index("route_destination"),
    ),
    "customer": (
        CUSTOMER_FEATURES.index("task_id"),
        CUSTOMER_FEATURES.index("node_id"),
        CUSTOMER_FEATURES.index("claimed_by"),
        CUSTOMER_FEATURES.index("preassigned_to"),
        CUSTOMER_FEATURES.index("pickup_node"),
    ),
    "charger": (CHARGER_FEATURES.index("node_id"),),
}
RAW_ID_ACTION_INDICES: tuple[int, ...] = (ACTION_FEATURES.index("target_node"),)
RAW_ID_GLOBAL_INDICES: tuple[int, ...] = (GLOBAL_FEATURES.index("active_truck_id"),)
_TRUCK_CURR_COL = TRUCK_FEATURES.index("current_node")
_TRUCK_DEST_COL = TRUCK_FEATURES.index("route_destination")
_CUST_NODE_COL = CUSTOMER_FEATURES.index("node_id")
_CUST_CLAIMED_COL = CUSTOMER_FEATURES.index("claimed_by")
_CUST_PREASSIGN_COL = CUSTOMER_FEATURES.index("preassigned_to")
_CHG_NODE_COL = CHARGER_FEATURES.index("node_id")


def _zero_columns(tensor: torch.Tensor, indices: tuple[int, ...]) -> torch.Tensor:
    if not indices:
        return tensor
    out = tensor.clone()
    out[..., indices] = 0.0
    return out


def _identity_relation_edges(
    tensors: CanonicalTensors,
    dtype: torch.dtype,
) -> dict[tuple[str, str], torch.Tensor]:
    """Build 4 binary identity-relation channels from exact ID equality only."""
    truck_curr = tensors.nodes["truck"][..., _TRUCK_CURR_COL]
    truck_dest = tensors.nodes["truck"][..., _TRUCK_DEST_COL]
    cust_node = tensors.nodes["customer"][..., _CUST_NODE_COL]
    cust_claimed = tensors.nodes["customer"][..., _CUST_CLAIMED_COL]
    cust_preassign = tensors.nodes["customer"][..., _CUST_PREASSIGN_COL]
    chg_node = tensors.nodes["charger"][..., _CHG_NODE_COL]

    node_ids = {"truck": truck_curr, "customer": cust_node, "charger": chg_node}
    n_trucks = truck_curr.shape[1]
    truck_slots = torch.arange(n_trucks, device=truck_curr.device, dtype=truck_curr.dtype).view(
        1, n_trucks, 1
    )

    edges: dict[tuple[str, str], torch.Tensor] = {}
    for relation in RELATION_TYPES:
        source, target = relation
        src_id = node_ids[source].unsqueeze(2)
        dst_id = node_ids[target].unsqueeze(1)
        co_located = (src_id == dst_id) & (src_id >= 0.0) & (dst_id >= 0.0)

        zeros = torch.zeros_like(co_located, dtype=torch.bool)
        if relation in (("truck", "customer"), ("truck", "charger")):
            dest_col = truck_dest.unsqueeze(2)
            route_dest = (dest_col == dst_id) & (dest_col >= 0.0) & (dst_id >= 0.0)
        elif relation in (("customer", "truck"), ("charger", "truck")):
            dest_col = truck_dest.unsqueeze(1)
            route_dest = (src_id == dest_col) & (src_id >= 0.0) & (dest_col >= 0.0)
        else:
            route_dest = zeros

        if relation == ("truck", "customer"):
            c_claim = cust_claimed.unsqueeze(1)
            c_pre = cust_preassign.unsqueeze(1)
            claimed_by = (c_claim == truck_slots) & (c_claim >= 0.0)
            preassigned = (c_pre == truck_slots) & (c_pre >= 0.0)
        elif relation == ("customer", "truck"):
            c_claim = cust_claimed.unsqueeze(2)
            c_pre = cust_preassign.unsqueeze(2)
            t_slots = truck_slots.view(1, 1, n_trucks)
            claimed_by = (c_claim == t_slots) & (c_claim >= 0.0)
            preassigned = (c_pre == t_slots) & (c_pre >= 0.0)
        else:
            claimed_by = zeros
            preassigned = zeros

        stacked = torch.stack((co_located, route_dest, claimed_by, preassigned), dim=-1).to(
            dtype=dtype
        )
        edges[relation] = stacked * tensors.pairwise_mask[relation].unsqueeze(-1)
    return edges


def _apply_id_free(
    normalized: CanonicalTensors,
    raw: CanonicalTensors,
    *,
    append_identity_edges: bool = True,
) -> CanonicalTensors:
    """Zero raw integer ID columns and optionally append identity-relation edge flags."""
    nodes = {
        node_type: _zero_columns(normalized.nodes[node_type], RAW_ID_NODE_INDICES[node_type])
        * normalized.node_masks[node_type].unsqueeze(-1)
        for node_type in NODE_TYPES
    }
    action = _zero_columns(normalized.action, RAW_ID_ACTION_INDICES) * normalized.action_padding_mask.unsqueeze(-1)
    global_features = _zero_columns(normalized.global_features, RAW_ID_GLOBAL_INDICES)
    if append_identity_edges:
        id_edges = _identity_relation_edges(raw, dtype=normalized.action.dtype)
        pairwise = {
            relation: torch.cat((normalized.pairwise[relation], id_edges[relation]), dim=-1)
            * normalized.pairwise_mask[relation].unsqueeze(-1)
            for relation in RELATION_TYPES
        }
    else:
        pairwise = normalized.pairwise
    return CanonicalTensors(
        nodes=nodes,
        node_masks=normalized.node_masks,
        action=action,
        action_padding_mask=normalized.action_padding_mask,
        pairwise=pairwise,
        pairwise_mask=normalized.pairwise_mask,
        global_features=global_features,
    )


def _scale_invariant_global(tensors: CanonicalTensors) -> CanonicalTensors:
    """Convert fleet-size and horizon-dependent global counts into bounded ratios."""
    g = tensors.global_features.clone()
    # Indices follow EVRoutingEnv.state.features.GLOBAL_FEATURES.
    cust_total = g[:, 2].clamp_min(1.0)
    max_steps = g[:, 9].clamp_min(1.0)
    max_time = g[:, 15].clamp_min(1.0)
    req_rev = g[:, 17].clamp_min(1.0)

    g[:, 0] = g[:, 0] / max_time
    g[:, 2] = 0.0
    g[:, 3] = g[:, 3] / cust_total
    g[:, 4] = g[:, 4] / cust_total
    g[:, 5] = g[:, 5] / cust_total
    g[:, 6] = g[:, 6] / cust_total
    g[:, 8] = g[:, 8] / max_steps
    g[:, 9] = 0.0
    g[:, 10] = g[:, 10] / max_steps
    g[:, 11] = 0.0
    g[:, 12] = 0.0
    g[:, 13] = 0.0
    g[:, 14] = 0.0
    g[:, 15] = 0.0
    g[:, 16] = g[:, 16] / max_time
    g[:, 17] = 0.0
    g[:, 18] = g[:, 18] / req_rev
    g[:, 19] = g[:, 19] / req_rev
    g[:, 20] = g[:, 20] / req_rev
    return CanonicalTensors(
        nodes=tensors.nodes,
        node_masks=tensors.node_masks,
        action=tensors.action,
        action_padding_mask=tensors.action_padding_mask,
        pairwise=tensors.pairwise,
        pairwise_mask=tensors.pairwise_mask,
        global_features=g,
    )


class RunningStandardizer(nn.Module):
    """Running mean/variance per named feature block, updated from valid rows only."""

    def __init__(
        self, widths: dict[str, int], *, safe_constant_zero: bool = False
    ) -> None:
        super().__init__()
        for name, width in widths.items():
            self.register_buffer(f"{name}_mean", torch.zeros(width))
            self.register_buffer(f"{name}_var", torch.ones(width))
            self.register_buffer(f"{name}_count", torch.zeros(()))
        self._widths = dict(widths)
        self.safe_constant_zero = bool(safe_constant_zero)

    @torch.no_grad()
    def _update(self, name: str, values: torch.Tensor) -> None:
        if values.numel() == 0:
            return
        mean = getattr(self, f"{name}_mean")
        var = getattr(self, f"{name}_var")
        count = getattr(self, f"{name}_count")
        # The statistics live with the module; the rows may come from another device.
        values = values.reshape(-1, self._widths[name]).to(device=mean.device, dtype=torch.float32)
        batch_count = torch.tensor(
            float(values.shape[0]), device=values.device, dtype=torch.float32
        )
        batch_mean = values.mean(dim=0)
        batch_var = values.var(dim=0, unbiased=False)

        total = count + batch_count
        delta = batch_mean - mean
        new_mean = mean + delta * (batch_count / total)
        m_a = var * count
        m_b = batch_var * batch_count
        new_var = (m_a + m_b + delta.pow(2) * count * batch_count / total) / total

        mean.copy_(new_mean)
        var.copy_(torch.clamp(new_var, min=_EPSILON))
        count.copy_(total)

    def _standardize(self, name: str, values: torch.Tensor) -> torch.Tensor:
        count = getattr(self, f"{name}_count")
        if float(count.item()) < 2.0:
            return values
        mean = getattr(self, f"{name}_mean")
        var = getattr(self, f"{name}_var")
        out = torch.clamp((values - mean) / torch.sqrt(var + _EPSILON), -_CLIP, _CLIP)
        if self.safe_constant_zero:
            out = torch.where(var < 1e-4, torch.zeros_like(out), out)
        return out


class CanonicalNormalizer(RunningStandardizer):
    """Shared running standardization applied identically to every encoder.

    Statistics are accumulated only over unmasked entries so that padding never
    shifts the mean.  Because the module is shared by all encoders, feature
    scaling can never become a confound in the architecture comparison.
    """

    def __init__(self, *, safe_constant_zero: bool = False) -> None:
        super().__init__(
            {
                **{
                    f"node_{node_type}": NODE_FEATURE_DIMS[node_type]
                    for node_type in NODE_TYPES
                },
                "action": ACTION_FEATURE_DIM,
                "pairwise": EDGE_FEATURE_DIM,
                "global": GLOBAL_FEATURE_DIM,
            },
            safe_constant_zero=safe_constant_zero,
        )

    @torch.no_grad()
    def observe(self, tensors: CanonicalTensors) -> None:
        """Update running statistics from one batch of canonical tensors."""
        for node_type in NODE_TYPES:
            self._update(
                f"node_{node_type}",
                tensors.nodes[node_type][tensors.node_masks[node_type]],
            )
        self._update("action", tensors.action[tensors.action_padding_mask])
        pairwise_rows = [
            tensors.pairwise[relation][tensors.pairwise_mask[relation]]
            for relation in RELATION_TYPES
        ]
        self._update("pairwise", torch.cat(pairwise_rows, dim=0))
        self._update("global", tensors.global_features)

    def forward(self, tensors: CanonicalTensors) -> CanonicalTensors:
        """Return standardized tensors with masks and semantics untouched."""
        nodes = {
            node_type: self._standardize(f"node_{node_type}", tensors.nodes[node_type])
            * tensors.node_masks[node_type].unsqueeze(-1)
            for node_type in NODE_TYPES
        }
        pairwise = {
            relation: self._standardize("pairwise", tensors.pairwise[relation])
            * tensors.pairwise_mask[relation].unsqueeze(-1)
            for relation in RELATION_TYPES
        }
        return CanonicalTensors(
            nodes=nodes,
            node_masks=tensors.node_masks,
            action=self._standardize("action", tensors.action)
            * tensors.action_padding_mask.unsqueeze(-1),
            action_padding_mask=tensors.action_padding_mask,
            pairwise=pairwise,
            pairwise_mask=tensors.pairwise_mask,
            global_features=self._standardize("global", tensors.global_features),
        )


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
        nn.ReLU(),
    )


def _masked_pool(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Concatenate masked mean and masked max pooling over dimension one."""
    weights = mask.unsqueeze(-1).to(values.dtype)
    total = weights.sum(dim=1).clamp_min(1.0)
    mean = (values * weights).sum(dim=1) / total
    neutral = torch.finfo(values.dtype).min / 2
    maximum = torch.where(mask.unsqueeze(-1), values, torch.full_like(values, neutral))
    maximum = maximum.max(dim=1).values
    maximum = torch.where(
        mask.any(dim=1, keepdim=True), maximum, torch.zeros_like(maximum)
    )
    return torch.cat((mean, maximum), dim=-1)


class _BaseStateEncoder(nn.Module):
    """Shared normalization and output-dimension contract."""

    encoder_type: str

    def __init__(
        self,
        shape: CanonicalShapeSpec,
        hidden_dim: int,
        output_dim: int,
        *,
        id_free_features: bool = False,
        safe_constant_zero: bool = False,
    ):
        super().__init__()
        for name, value in (("hidden_dim", hidden_dim), ("output_dim", output_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.shape = shape
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.id_free_features = bool(id_free_features)
        self.normalizer = CanonicalNormalizer(safe_constant_zero=safe_constant_zero)

    def observe(self, tensors: CanonicalTensors) -> None:
        self.normalizer.observe(tensors)

    def forward(self, tensors: CanonicalTensors) -> torch.Tensor:
        raise NotImplementedError


class FlatStateEncoder(_BaseStateEncoder):
    """Multilayer perceptron over the whole canonical observation."""

    encoder_type = "flat"

    def __init__(
        self,
        shape: CanonicalShapeSpec,
        hidden_dim: int,
        output_dim: int,
        *,
        num_layers: int = 2,
        id_free_features: bool = False,
    ):
        super().__init__(shape, hidden_dim, output_dim, id_free_features=id_free_features)
        if (
            isinstance(num_layers, bool)
            or not isinstance(num_layers, int)
            or num_layers <= 0
        ):
            raise ValueError("num_layers must be a positive integer")
        layers: list[nn.Module] = [nn.Linear(shape.flat_size, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.extend((nn.Linear(hidden_dim, hidden_dim), nn.ReLU()))
        layers.extend((nn.Linear(hidden_dim, output_dim), nn.ReLU()))
        self.network = nn.Sequential(*layers)

    def forward(self, tensors: CanonicalTensors) -> torch.Tensor:
        normalized = self.normalizer(tensors)
        if self.id_free_features:
            normalized = _apply_id_free(normalized, tensors, append_identity_edges=False)
        batch = normalized.batch_size
        blocks = [
            normalized.nodes[node_type].reshape(batch, -1) for node_type in NODE_TYPES
        ]
        blocks.append(normalized.action.reshape(batch, -1))
        blocks.extend(
            normalized.node_masks[node_type]
            .reshape(batch, -1)
            .to(normalized.action.dtype)
            for node_type in NODE_TYPES
        )
        blocks.append(
            normalized.action_padding_mask.reshape(batch, -1).to(
                normalized.action.dtype
            )
        )
        blocks.extend(
            normalized.pairwise[relation].reshape(batch, -1)
            for relation in RELATION_TYPES
        )
        blocks.extend(
            normalized.pairwise_mask[relation]
            .reshape(batch, -1)
            .to(normalized.action.dtype)
            for relation in RELATION_TYPES
        )
        blocks.append(normalized.global_features)
        return self.network(torch.cat(blocks, dim=-1))


class DeepSetsStateEncoder(_BaseStateEncoder):
    """Permutation-invariant set encoder with a pairwise relation aggregator."""

    encoder_type = "deep_sets"

    def __init__(
        self,
        shape: CanonicalShapeSpec,
        hidden_dim: int,
        output_dim: int,
        *,
        num_layers: int = 2,
        id_free_features: bool = False,
    ):
        super().__init__(shape, hidden_dim, output_dim, id_free_features=id_free_features)
        if (
            isinstance(num_layers, bool)
            or not isinstance(num_layers, int)
            or num_layers <= 0
        ):
            raise ValueError("num_layers must be a positive integer")
        edge_dim = EDGE_FEATURE_DIM + (IDENTITY_EDGE_DIM if id_free_features else 0)
        self.node_encoders = nn.ModuleDict(
            {
                node_type: _mlp(NODE_FEATURE_DIMS[node_type], hidden_dim, hidden_dim)
                for node_type in NODE_TYPES
            }
        )
        # One aggregator per typed relation keeps relations distinguishable while
        # staying invariant to the order of sources and of targets. The pair
        # tensor is the dominant cost, so the aggregator runs at a reduced width
        # and its first layer is applied factorwise (see forward).
        relation_dim = max(8, hidden_dim // 4)
        self.relation_dim = relation_dim
        self.relation_source = nn.ModuleDict(
            {
                _relation_key(relation): nn.Linear(hidden_dim, relation_dim)
                for relation in RELATION_TYPES
            }
        )
        self.relation_target = nn.ModuleDict(
            {
                _relation_key(relation): nn.Linear(hidden_dim, relation_dim, bias=False)
                for relation in RELATION_TYPES
            }
        )
        self.relation_edge = nn.ModuleDict(
            {
                _relation_key(relation): nn.Linear(
                    edge_dim, relation_dim, bias=False
                )
                for relation in RELATION_TYPES
            }
        )
        self.relation_output = nn.ModuleDict(
            {
                _relation_key(relation): nn.Linear(relation_dim, relation_dim)
                for relation in RELATION_TYPES
            }
        )
        self.global_encoder = _mlp(GLOBAL_FEATURE_DIM, hidden_dim, hidden_dim)
        summary_dim = (
            2 * hidden_dim * len(NODE_TYPES)
            + 2 * relation_dim * len(RELATION_TYPES)
            + hidden_dim
        )
        layers: list[nn.Module] = [nn.Linear(summary_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.extend((nn.Linear(hidden_dim, hidden_dim), nn.ReLU()))
        layers.extend((nn.Linear(hidden_dim, output_dim), nn.ReLU()))
        self.readout = nn.Sequential(*layers)

    def forward(self, tensors: CanonicalTensors) -> torch.Tensor:
        normalized = self.normalizer(tensors)
        if self.id_free_features:
            normalized = _apply_id_free(normalized, tensors, append_identity_edges=True)
        node_embeddings = {
            node_type: self.node_encoders[node_type](normalized.nodes[node_type])
            * normalized.node_masks[node_type].unsqueeze(-1)
            for node_type in NODE_TYPES
        }
        summary = [
            _masked_pool(node_embeddings[node_type], normalized.node_masks[node_type])
            for node_type in NODE_TYPES
        ]
        for relation in RELATION_TYPES:
            key = _relation_key(relation)
            source, target = relation
            mask = normalized.pairwise_mask[relation]
            # phi([h_i, h_j, e_ij]) whose first layer is affine, so the three
            # terms are projected separately and broadcast together instead of
            # building the [batch, sources, targets, 2*hidden+3] concatenation.
            projected_source = self.relation_source[key](node_embeddings[source])
            projected_target = self.relation_target[key](node_embeddings[target])
            projected_edge = self.relation_edge[key](normalized.pairwise[relation])
            pairs = F.relu(
                projected_source.unsqueeze(2)
                + projected_target.unsqueeze(1)
                + projected_edge
            )
            messages = F.relu(self.relation_output[key](pairs)) * mask.unsqueeze(-1)
            summary.append(
                _masked_pool(
                    messages.reshape(messages.shape[0], -1, messages.shape[-1]),
                    mask.reshape(mask.shape[0], -1),
                )
            )
        summary.append(self.global_encoder(normalized.global_features))
        return self.readout(torch.cat(summary, dim=-1))


class _TypedMessagePassingLayer(nn.Module):
    """One round of dense typed message passing over all nine relations.

    By default messages are affine in the source embedding and edge
    features, and aggregation is a masked sum, so the sum is folded through
    the linear map instead of materializing a ``[batch, sources, targets,
    hidden]`` tensor.  The result is algebraically identical to scoring every
    edge and summing, but costs ``O(sources * targets)`` instead of
    ``O(sources * targets * hidden)``.

    The optional nonlinear variant applies ReLU to each source/edge pair
    before pooling. This preserves associations between a source's dynamic
    features and its transport costs to a particular target.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        nonlinear_edge_messages: bool = False,
        per_relation_attention: bool = False,
        edge_dim: int = EDGE_FEATURE_DIM,
        node_types: tuple[str, ...] = NODE_TYPES,
    ):
        super().__init__()
        self.nonlinear_edge_messages = nonlinear_edge_messages
        self.per_relation_attention = per_relation_attention
        self.relations = tuple(
            (source, target) for source in node_types for target in node_types
        )
        self.messages = nn.ModuleDict(
            {
                _relation_key(relation): nn.Linear(hidden_dim + edge_dim, hidden_dim)
                for relation in self.relations
            }
        )
        if per_relation_attention:
            self.edge_gates = nn.ModuleDict(
                {
                    _relation_key(relation): nn.Linear(edge_dim, 1)
                    for relation in self.relations
                }
            )
        else:
            self.edge_gates = None
        self.updates = nn.ModuleDict(
            {
                node_type: nn.Linear(2 * hidden_dim, hidden_dim)
                for node_type in node_types
            }
        )
        self.norms = nn.ModuleDict(
            {node_type: nn.LayerNorm(hidden_dim) for node_type in node_types}
        )

    def forward(
        self,
        node_embeddings: dict[str, torch.Tensor],
        pairwise: dict[tuple[str, str], torch.Tensor],
        pairwise_mask: dict[tuple[str, str], torch.Tensor],
        node_masks: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        aggregated = {
            node_type: torch.zeros_like(values)
            for node_type, values in node_embeddings.items()
        }
        counts = {
            node_type: torch.zeros(
                values.shape[0],
                values.shape[1],
                1,
                device=values.device,
                dtype=values.dtype,
            )
            for node_type, values in node_embeddings.items()
        }
        for relation in self.relations:
            source, target = relation
            source_embed = node_embeddings[source]
            mask = pairwise_mask[relation]
            key = _relation_key(relation)
            linear = self.messages[key]
            weight = linear.weight
            source_weight = weight[:, : source_embed.shape[-1]]
            edge_weight = weight[:, source_embed.shape[-1] :]

            if self.per_relation_attention:
                gate_logits = self.edge_gates[key](pairwise[relation]).squeeze(-1)
                gate_logits = gate_logits.masked_fill(~mask, -1e9)
                has_edge = mask.any(dim=1)
                alpha = torch.softmax(gate_logits, dim=1) * mask.to(source_embed.dtype)
                pooled_source = torch.einsum("bij,bih->bjh", alpha, source_embed)
                pooled_edge = torch.einsum("bij,bije->bje", alpha, pairwise[relation])
                summed = F.relu(
                    pooled_source @ source_weight.t()
                    + pooled_edge @ edge_weight.t()
                    + linear.bias
                ) * has_edge.unsqueeze(-1).to(source_embed.dtype)
                counted = has_edge.unsqueeze(-1).to(source_embed.dtype)
            elif self.nonlinear_edge_messages:
                counted = mask.sum(dim=1).unsqueeze(-1).to(source_embed.dtype)
                # Couple each source's state with its particular transport
                # edge before summing. Affine pooling loses this association
                # on dense relations: only source sums and edge sums survive.
                projected_source = F.linear(source_embed, source_weight)
                projected_edge = F.linear(
                    pairwise[relation], edge_weight, linear.bias
                )
                messages = F.relu(projected_source.unsqueeze(2) + projected_edge)
                summed = (messages * mask.unsqueeze(-1)).sum(dim=1)
            else:
                counted = mask.sum(dim=1).unsqueeze(-1).to(source_embed.dtype)
                # Sum source and edge features separately, then map once.
                pooled_source = torch.einsum(
                    "bij,bih->bjh", mask.to(source_embed.dtype), source_embed
                )
                pooled_edge = (pairwise[relation] * mask.unsqueeze(-1)).sum(dim=1)
                summed = (
                    pooled_source @ source_weight.t()
                    + pooled_edge @ edge_weight.t()
                    + linear.bias * counted
                )
            aggregated[target] = aggregated[target] + summed
            counts[target] = counts[target] + counted

        updated: dict[str, torch.Tensor] = {}
        for node_type, values in node_embeddings.items():
            neighborhood = aggregated[node_type] / counts[node_type].clamp_min(1.0)
            residual = F.relu(
                self.updates[node_type](torch.cat((values, neighborhood), dim=-1))
            )
            updated[node_type] = self.norms[node_type](values + residual) * node_masks[
                node_type
            ].unsqueeze(-1)
        return updated


class HeteroGraphStateEncoder(_BaseStateEncoder):
    """Typed message passing that uses the canonical pairwise values as edges."""

    encoder_type = "hetero_graph"

    def __init__(
        self,
        shape: CanonicalShapeSpec,
        hidden_dim: int,
        output_dim: int,
        *,
        num_layers: int = 2,
        nonlinear_edge_messages: bool = False,
        id_free_features: bool = False,
        scale_invariant_gnn: bool = False,
    ):
        super().__init__(
            shape,
            hidden_dim,
            output_dim,
            id_free_features=id_free_features,
            safe_constant_zero=scale_invariant_gnn,
        )
        if (
            isinstance(num_layers, bool)
            or not isinstance(num_layers, int)
            or num_layers <= 0
        ):
            raise ValueError("num_layers must be a positive integer")
        self.scale_invariant_gnn = bool(scale_invariant_gnn)
        edge_dim = EDGE_FEATURE_DIM + (IDENTITY_EDGE_DIM if id_free_features else 0)
        self.input_projections = nn.ModuleDict(
            {
                node_type: nn.Linear(NODE_FEATURE_DIMS[node_type], hidden_dim)
                for node_type in NODE_TYPES
            }
        )
        self.layers = nn.ModuleList(
            _TypedMessagePassingLayer(
                hidden_dim,
                nonlinear_edge_messages=nonlinear_edge_messages,
                per_relation_attention=self.scale_invariant_gnn,
                edge_dim=edge_dim,
            )
            for _ in range(num_layers)
        )
        self.global_encoder = _mlp(GLOBAL_FEATURE_DIM, hidden_dim, hidden_dim)
        summary_dim = 2 * hidden_dim * len(NODE_TYPES) + hidden_dim
        self.readout = nn.Sequential(
            nn.Linear(summary_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def observe(self, tensors: CanonicalTensors) -> None:
        if self.scale_invariant_gnn:
            tensors = _scale_invariant_global(tensors)
        super().observe(tensors)

    def forward(self, tensors: CanonicalTensors, *, return_nodes: bool = False):
        norm_input = _scale_invariant_global(tensors) if self.scale_invariant_gnn else tensors
        normalized = self.normalizer(norm_input)
        if self.id_free_features:
            normalized = _apply_id_free(normalized, tensors, append_identity_edges=True)
        node_embeddings = {
            node_type: F.relu(
                self.input_projections[node_type](normalized.nodes[node_type])
            )
            * normalized.node_masks[node_type].unsqueeze(-1)
            for node_type in NODE_TYPES
        }
        for layer in self.layers:
            node_embeddings = layer(
                node_embeddings,
                normalized.pairwise,
                normalized.pairwise_mask,
                normalized.node_masks,
            )
        summary = [
            _masked_pool(node_embeddings[node_type], normalized.node_masks[node_type])
            for node_type in NODE_TYPES
        ]
        summary.append(self.global_encoder(normalized.global_features))
        pooled = self.readout(torch.cat(summary, dim=-1))
        return (pooled, node_embeddings) if return_nodes else pooled


class _AttentionBlock(nn.Module):
    """Pre-norm transformer block over the concatenated node sequence."""

    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.feedforward_norm = nn.LayerNorm(hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.ReLU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

    def forward(
        self,
        sequence: torch.Tensor,
        attention_bias: torch.Tensor,
    ) -> torch.Tensor:
        """``attention_bias`` already carries the padded-key suppression."""
        normalized = self.attention_norm(sequence)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=attention_bias,
            need_weights=False,
        )
        sequence = sequence + attended
        return sequence + self.feedforward(self.feedforward_norm(sequence))


class AttentionStateEncoder(_BaseStateEncoder):
    """Transformer over the node set, in the style of the attention model.

    This is the constructive attention baseline (R1.6, R2.8).  Kool et al.
    encode a routing instance with multi-head self-attention over node
    embeddings and decode a tour autoregressively; that model assumes one
    vehicle, no charging, and no exogenous uncertainty, so it cannot be dropped
    into this problem unchanged.  What transfers is the architecture: node
    features are embedded, refined by stacked self-attention, and pooled into
    the context that scores the next stop.  Paired with the attention action
    head, the resulting policy is an attention-model-style constructive method
    on the joint fleet problem.

    The one deliberate deviation from a literal port is the attention bias.  A
    plain transformer would see node features but not the pairwise travel,
    energy, and reachability values the graph encoder consumes, which would make
    it a weaker baseline through missing information rather than through its
    architecture.  Each typed relation therefore projects its edge features to a
    per-head additive bias, so every encoder in the comparison reads the same
    canonical content and only the way it is combined differs.
    """

    encoder_type = "attention"

    def __init__(
        self,
        shape: CanonicalShapeSpec,
        hidden_dim: int,
        output_dim: int,
        *,
        num_layers: int = 2,
        num_heads: int = 4,
        id_free_features: bool = False,
    ):
        super().__init__(shape, hidden_dim, output_dim, id_free_features=id_free_features)
        if (
            isinstance(num_layers, bool)
            or not isinstance(num_layers, int)
            or num_layers <= 0
        ):
            raise ValueError("num_layers must be a positive integer")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        edge_dim = EDGE_FEATURE_DIM + (IDENTITY_EDGE_DIM if id_free_features else 0)
        self.num_heads = num_heads
        self.input_projections = nn.ModuleDict(
            {
                node_type: nn.Linear(NODE_FEATURE_DIMS[node_type], hidden_dim)
                for node_type in NODE_TYPES
            }
        )
        # A learned per-type embedding keeps trucks, customers, and chargers
        # distinguishable once they share one sequence.
        self.type_embedding = nn.Parameter(
            torch.zeros(len(NODE_TYPES), hidden_dim)
        )
        nn.init.normal_(self.type_embedding, std=0.02)
        self.relation_bias = nn.ModuleDict(
            {
                _relation_key(relation): nn.Linear(
                    edge_dim, num_heads, bias=False
                )
                for relation in RELATION_TYPES
            }
        )
        self.layers = nn.ModuleList(
            _AttentionBlock(hidden_dim, num_heads) for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.global_encoder = _mlp(GLOBAL_FEATURE_DIM, hidden_dim, hidden_dim)
        summary_dim = 2 * hidden_dim * len(NODE_TYPES) + hidden_dim
        self.readout = nn.Sequential(
            nn.Linear(summary_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def _offsets(self, tensors: CanonicalTensors) -> dict[str, tuple[int, int]]:
        offsets: dict[str, tuple[int, int]] = {}
        start = 0
        for node_type in NODE_TYPES:
            limit = int(tensors.nodes[node_type].shape[1])
            offsets[node_type] = (start, start + limit)
            start += limit
        return offsets

    def forward(self, tensors: CanonicalTensors) -> torch.Tensor:
        normalized = self.normalizer(tensors)
        if self.id_free_features:
            normalized = _apply_id_free(normalized, tensors, append_identity_edges=True)
        offsets = self._offsets(tensors)
        total = sum(int(tensors.nodes[node_type].shape[1]) for node_type in NODE_TYPES)
        batch = normalized.batch_size
        device = normalized.global_features.device

        embeddings = []
        masks = []
        for index, node_type in enumerate(NODE_TYPES):
            projected = self.input_projections[node_type](normalized.nodes[node_type])
            embeddings.append(projected + self.type_embedding[index])
            masks.append(normalized.node_masks[node_type])
        sequence = torch.cat(embeddings, dim=1)
        padding_mask = torch.cat(masks, dim=1)

        bias = torch.zeros(
            batch, self.num_heads, total, total, device=device, dtype=sequence.dtype
        )
        for relation in RELATION_TYPES:
            source, target = relation
            source_slice = slice(*offsets[source])
            target_slice = slice(*offsets[target])
            projected = self.relation_bias[_relation_key(relation)](
                normalized.pairwise[relation]
            )
            # [batch, sources, targets, heads] -> [batch, heads, sources, targets]
            projected = projected.permute(0, 3, 1, 2)
            edge_mask = normalized.pairwise_mask[relation].unsqueeze(1)
            bias[:, :, source_slice, target_slice] = projected * edge_mask

        # Padded keys are suppressed inside the same float mask rather than
        # through a separate boolean one: torch deprecates mixing the two, and
        # every query has at least the truck nodes to attend to, so no row can
        # end up attending to nothing.
        suppressed = torch.finfo(sequence.dtype).min / 2
        bias = bias + torch.where(
            padding_mask[:, None, None, :],
            torch.zeros((), device=device, dtype=sequence.dtype),
            torch.full((), suppressed, device=device, dtype=sequence.dtype),
        )
        # MultiheadAttention takes a float mask of shape [batch * heads, L, S].
        flat_bias = bias.reshape(batch * self.num_heads, total, total)

        for layer in self.layers:
            sequence = layer(sequence, flat_bias)
            sequence = sequence * padding_mask.unsqueeze(-1)
        sequence = self.output_norm(sequence) * padding_mask.unsqueeze(-1)

        summary = []
        for node_type in NODE_TYPES:
            start, end = offsets[node_type]
            summary.append(
                _masked_pool(
                    sequence[:, start:end], normalized.node_masks[node_type]
                )
            )
        summary.append(self.global_encoder(normalized.global_features))
        return self.readout(torch.cat(summary, dim=-1))


def _relation_key(relation: tuple[str, str]) -> str:
    return f"{relation[0]}__{relation[1]}"


def build_state_encoder(
    encoder_type: str,
    shape: CanonicalShapeSpec,
    hidden_dim: int,
    output_dim: int,
    *,
    num_layers: int = 2,
    nonlinear_edge_messages: bool = False,
    id_free_features: bool = False,
    scale_invariant_gnn: bool = False,
) -> _BaseStateEncoder:
    """Construct one of the three canonical state encoders."""
    if not isinstance(encoder_type, str):
        raise TypeError("encoder_type must be a string")
    normalized = encoder_type.strip().lower().replace("-", "_")
    builders = {
        "flat": FlatStateEncoder,
        "deep_sets": DeepSetsStateEncoder,
        "hetero_graph": HeteroGraphStateEncoder,
        "attention": AttentionStateEncoder,
    }
    if normalized not in builders:
        raise ValueError(
            f"unknown state encoder {encoder_type!r}; expected one of "
            f"{STATE_ENCODER_TYPES}"
        )
    options = {"num_layers": num_layers, "id_free_features": id_free_features}
    if normalized == "hetero_graph":
        options["nonlinear_edge_messages"] = nonlinear_edge_messages
        options["scale_invariant_gnn"] = scale_invariant_gnn
    else:
        if nonlinear_edge_messages:
            raise ValueError(
                "nonlinear edge messages require the heterogeneous graph encoder"
            )
        if scale_invariant_gnn:
            raise ValueError(
                "scale_invariant_gnn requires the heterogeneous graph encoder"
            )
    return builders[normalized](shape, hidden_dim, output_dim, **options)
