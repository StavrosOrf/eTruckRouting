"""Generalist GraphPPO actor-critic: no parameter depends on a problem's size.

The canonical actor-critic is built for one :class:`CanonicalShapeSpec`; its
flat observation fixes the fleet, task and charger envelopes, so a checkpoint
cannot even read another problem. Here every learned map acts on one row (a
truck, a task, a charger, an action) or one typed edge, and every aggregation
is a masked mean or max, so the same weights score a 3-truck, 25-charger state
and a 10-truck, 432-charger state. Batches are padded to their own largest
graph and padding never reaches a valid row.

Architecture (plan section 4, kept): typed message passing over the
heterogeneous state graph, a complete-graph GCN over the feasible actions, and
a masked categorical policy. Each action row is linked to the embedding of its
target task or charger and to the active truck's embedding, instead of a node
id, and every node is conditioned on the context row.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from algo.action_heads import CompleteGraphGCNActionHead
from algo.canonical_encoders import (
    RunningStandardizer,
    _masked_pool,
    _mlp,
    _TypedMessagePassingLayer,
)
from algo.canonical_policy import PolicyOutput
from algo.canonical_state import scatter_logits
from algo.generalist_observation import (
    CONTEXT_FEATURE_NAMES,
    GENERALIST_SCHEMA_VERSION,
    NODE_TYPES,
    RELATION_TYPES,
    GraphBatch,
    ObservationSpec,
    feature_dims,
)


CRITIC_HEADS = ("shared", "family")
CRITIC_FAMILIES = ("longhaul", "same_day", "drayage")
_FAMILY_COLUMNS = [CONTEXT_FEATURE_NAMES.index(name) for name in ("mode_static", "mode_same_day", "mode_drayage")]


def critic_family(context: torch.Tensor) -> torch.Tensor:
    """Each row's critic family from its mode flags: 0 long-haul (static), 1 same-day, 2 drayage."""
    return context[:, _FAMILY_COLUMNS].argmax(dim=-1)


def _critic(hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))


@dataclass(frozen=True)
class GeneralistPolicyConfig:
    """Everything needed to rebuild a generalist policy from disk."""

    hidden_dim: int = 128
    encoder_layers: int = 3
    action_head_layers: int = 2
    nonlinear_edge_messages: bool = True
    charger_budget: int = 32
    fleet_assignment: bool = False
    plan_conditioned: bool = False
    charge_plan: bool = False
    # "shared": one value head for every problem; "family": one per mechanism
    # family (long-haul, same-day, drayage), chosen from the observation's mode
    # flags, so an unseen problem routes itself. The actor is shared either way.
    critic_heads: str = "shared"
    # A learned margin for the planner's own action: the score of the candidate the observation marks
    # (``GraphObservation.plan_position``) is raised by ``margin(state)`` nats, a small head that starts
    # at ``plan_margin_init`` everywhere. The policy then follows the planner unless its other scores
    # beat that margin, and training moves the margin state by state.
    plan_default: bool = False
    plan_margin_init: float = 4.0
    feature_schema_version: str = GENERALIST_SCHEMA_VERSION
    # Above 0, the view and the simulator offer a wait of up to this many hours (amendment 61).
    long_wait_hours: float = 0.0

    def __post_init__(self) -> None:
        if self.critic_heads not in CRITIC_HEADS:
            raise ValueError(f"critic_heads must be one of {CRITIC_HEADS}, got {self.critic_heads!r}")
        if self.plan_default and not self.plan_conditioned:
            raise ValueError("plan_default needs plan_conditioned")
        if not math.isfinite(self.plan_margin_init):
            raise ValueError("plan_margin_init must be finite")
        for name in ("hidden_dim", "encoder_layers", "action_head_layers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        ObservationSpec(self.charger_budget, self.fleet_assignment, self.plan_conditioned, self.charge_plan,
                        self.long_wait_hours)
        if self.feature_schema_version != GENERALIST_SCHEMA_VERSION:
            raise ValueError(
                f"checkpoint feature schema {self.feature_schema_version!r} is incompatible "
                f"with {GENERALIST_SCHEMA_VERSION!r}; retrain using the current observation"
            )

    @property
    def observation_spec(self) -> ObservationSpec:
        return ObservationSpec(self.charger_budget, self.fleet_assignment, self.plan_conditioned, self.charge_plan,
                               self.long_wait_hours)

    def save(self, path: str | Path) -> None:
        from algo.checkpoint_io import write_text_atomic

        write_text_atomic(json.dumps(asdict(self), indent=2, sort_keys=True), path)

    @classmethod
    def load(cls, path: str | Path) -> GeneralistPolicyConfig:
        return cls(**json.loads(Path(path).read_text()))


class GeneralistGraphEncoder(nn.Module):
    """Context-conditioned typed message passing with a size-free readout."""

    def __init__(self, hidden_dim: int, num_layers: int, nonlinear_edge_messages: bool, dims: dict[str, int] | None = None):
        super().__init__()
        dims = dict(dims or feature_dims())
        self.normalizer = RunningStandardizer(dims)
        self.context_encoder = _mlp(dims["context"], hidden_dim, hidden_dim)
        self.input_projections = nn.ModuleDict(
            {node_type: nn.Linear(dims[node_type], hidden_dim) for node_type in NODE_TYPES}
        )
        self.context_projections = nn.ModuleDict(
            {node_type: nn.Linear(hidden_dim, hidden_dim, bias=False) for node_type in NODE_TYPES}
        )
        self.layers = nn.ModuleList(
            _TypedMessagePassingLayer(
                hidden_dim,
                nonlinear_edge_messages=nonlinear_edge_messages,
                edge_dim=dims["edge"],
                node_types=NODE_TYPES,
            )
            for _ in range(num_layers)
        )
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden_dim * len(NODE_TYPES) + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    @torch.no_grad()
    def observe(self, batch: GraphBatch) -> None:
        """Fold valid rows into the running statistics; padding never counts."""
        for node_type in NODE_TYPES:
            self.normalizer._update(node_type, batch.nodes[node_type][batch.node_masks[node_type]])
        self.normalizer._update("action", batch.actions[batch.action_mask])
        self.normalizer._update("context", batch.context)
        self.normalizer._update(
            "edge",
            torch.cat([
                batch.pairwise[relation][batch.pairwise_mask[relation]].float()
                for relation in RELATION_TYPES
            ]),
        )

    def standardized_actions(self, batch: GraphBatch) -> torch.Tensor:
        return self.normalizer._standardize("action", batch.actions) * batch.action_mask.unsqueeze(-1)

    def forward(self, batch: GraphBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        context = self.context_encoder(self.normalizer._standardize("context", batch.context))
        embeddings = {}
        for node_type in NODE_TYPES:
            mask = batch.node_masks[node_type].unsqueeze(-1)
            values = self.normalizer._standardize(node_type, batch.nodes[node_type]) * mask
            embeddings[node_type] = F.relu(
                self.input_projections[node_type](values)
                + self.context_projections[node_type](context).unsqueeze(1)
            ) * mask
        pairwise = {
            relation: self.normalizer._standardize("edge", batch.pairwise[relation].float())
            * batch.pairwise_mask[relation].unsqueeze(-1)
            for relation in RELATION_TYPES
        }
        for layer in self.layers:
            embeddings = layer(embeddings, pairwise, batch.pairwise_mask, batch.node_masks)
        summary = [
            _masked_pool(embeddings[node_type], batch.node_masks[node_type])
            for node_type in NODE_TYPES
        ]
        pooled = self.readout(torch.cat([*summary, context], dim=-1))
        return pooled, embeddings


def _gather_rows(embeddings: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``embeddings[b, rows[b, a]]``, with zeros wherever ``rows`` is -1."""
    valid = rows >= 0
    index = rows.clamp_min(0).unsqueeze(-1).expand(-1, -1, embeddings.shape[-1])
    return torch.gather(embeddings, 1, index) * valid.unsqueeze(-1)


class GeneralistActorCritic(nn.Module):
    """Shared-encoder actor-critic over variable state graphs and action sets."""

    def __init__(self, config: GeneralistPolicyConfig):
        super().__init__()
        self.config = config
        hidden = config.hidden_dim
        dims = feature_dims(config.observation_spec)
        self.encoder = GeneralistGraphEncoder(
            hidden, config.encoder_layers, config.nonlinear_edge_messages, dims
        )
        self.action_head = CompleteGraphGCNActionHead(
            hidden,
            hidden,
            dims["action"] + 2 * hidden,
            num_layers=config.action_head_layers,
        )
        if config.critic_heads == "family":
            self.value_heads = nn.ModuleDict({family: _critic(hidden) for family in CRITIC_FAMILIES})
        else:
            self.value_head = _critic(hidden)
        if config.plan_default:
            # Reads the state summary and the planner's candidate row; its last layer starts at zero
            # weights, so the margin is ``plan_margin_init`` in every state until training moves it.
            self.margin_head = nn.Sequential(
                nn.Linear(dims["action"] + 3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1),
            )
            nn.init.zeros_(self.margin_head[-1].weight)
            nn.init.constant_(self.margin_head[-1].bias, float(config.plan_margin_init))

    def _values(self, pooled: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
        if self.config.critic_heads != "family":
            return self.value_head(pooled).squeeze(-1)
        stacked = torch.stack([self.value_heads[family](pooled).squeeze(-1) for family in CRITIC_FAMILIES], dim=1)
        return stacked.gather(1, critic_family(batch.context).view(-1, 1)).squeeze(1)

    def adopt(self, state: dict) -> None:
        """Load a checkpoint; a shared critic seeds every family head of a family-critic policy.

        A checkpoint without a plan margin leaves this policy's margin head at its start.
        """
        if self.config.critic_heads == "family" and any(key.startswith("value_head.") for key in state):
            state = dict(state)
            for key in [key for key in state if key.startswith("value_head.")]:
                tensor = state.pop(key)
                for family in CRITIC_FAMILIES:
                    state[key.replace("value_head.", f"value_heads.{family}.", 1)] = tensor.clone()
        result = self.load_state_dict(state, strict=False)
        stray = [key for key in result.missing_keys if not key.startswith("margin_head.")] + list(result.unexpected_keys)
        if stray:
            raise RuntimeError(f"checkpoint does not fit this policy: {stray[:6]}")

    def _plan_margin(self, batch: GraphBatch, pooled: torch.Tensor, rows: torch.Tensor):
        """Per state: the margin of the planner's candidate, whether one is marked, and its position."""
        width = batch.action_mask.shape[1]
        plan = batch.plan_position
        if plan is None:
            plan = torch.full((batch.action_mask.shape[0],), -1, dtype=torch.long, device=pooled.device)
        held = plan.clamp(min=0, max=width - 1).view(-1, 1)
        marked = (plan >= 0) & (plan < width) & batch.action_mask.gather(1, held).squeeze(1)
        row = rows.gather(1, held.unsqueeze(-1).expand(-1, 1, rows.shape[-1])).squeeze(1)
        margin = self.margin_head(torch.cat((pooled, row), dim=-1)).squeeze(-1)
        return margin, marked, held

    def observe(self, batch: GraphBatch) -> None:
        self.encoder.observe(batch)

    def forward(self, batch: GraphBatch) -> PolicyOutput:
        mask = batch.action_mask
        counts = mask.sum(dim=1)
        if int(counts.min().item()) == 0:
            raise RuntimeError("a state has no selectable action; refusing to relax the hard mask")
        pooled, nodes = self.encoder(batch)
        targets = _gather_rows(nodes["task"], batch.action_task) + _gather_rows(
            nodes["charger"], batch.action_charger
        )
        active = _gather_rows(nodes["truck"], batch.active_truck.unsqueeze(1))
        rows = torch.cat(
            (
                self.encoder.standardized_actions(batch),
                targets,
                active.expand(-1, mask.shape[1], -1),
            ),
            dim=-1,
        )
        ptr = torch.zeros(mask.shape[0] + 1, dtype=torch.long, device=mask.device)
        torch.cumsum(counts, dim=0, out=ptr[1:])
        head = self.action_head(pooled, rows[mask], ptr)
        logits = scatter_logits(head.logits, head.ptr, mask)
        if self.config.plan_default:
            margin, marked, held = self._plan_margin(batch, pooled, rows)
            logits = logits + torch.zeros_like(logits).scatter(1, held, (margin * marked).view(-1, 1))
        return PolicyOutput(
            logits=logits,
            values=self._values(pooled, batch),
            feasible_mask=mask,
        )

    @torch.no_grad()
    def plan_margins(self, batch: GraphBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """The learned margin of the planner's candidate in each state, and whether one is marked."""
        if not self.config.plan_default:
            raise RuntimeError("this policy has no plan margin")
        pooled, nodes = self.encoder(batch)
        targets = _gather_rows(nodes["task"], batch.action_task) + _gather_rows(nodes["charger"], batch.action_charger)
        active = _gather_rows(nodes["truck"], batch.active_truck.unsqueeze(1))
        rows = torch.cat(
            (self.encoder.standardized_actions(batch), targets, active.expand(-1, batch.action_mask.shape[1], -1)), dim=-1,
        )
        margin, marked, _ = self._plan_margin(batch, pooled, rows)
        return margin, marked

    def predict_values(self, batch: GraphBatch) -> torch.Tensor:
        """Value estimate that never touches the action head (terminal states)."""
        pooled, _ = self.encoder(batch)
        return self._values(pooled, batch)

    @torch.no_grad()
    def act(self, batch: GraphBatch, deterministic: bool = False, uniform: torch.Tensor | None = None):
        """Candidate positions, their log probabilities, and state values.

        ``uniform`` (one number in [0, 1) per row) makes the sampled position of a row a function
        of that row alone: the inverse of its cumulative distribution at the row's number. Rows
        can then be acted on in any grouping and order and draw the same positions.
        """
        output = self(batch)
        distribution = Categorical(logits=output.logits)
        if deterministic:
            actions = output.logits.argmax(dim=-1)
        elif uniform is None:
            actions = distribution.sample()
        else:
            cumulative = distribution.probs.double().cumsum(dim=-1)
            target = uniform.to(cumulative).view(-1, 1) * cumulative[:, -1:]
            # A masked candidate has probability zero and adds nothing to the cumulative sum, so
            # the count below never lands on one; the clamp and the mask check guard the edges.
            actions = (cumulative <= target).sum(dim=-1).clamp(max=cumulative.shape[-1] - 1)
            allowed = output.feasible_mask.gather(1, actions.view(-1, 1)).squeeze(1)
            actions = torch.where(allowed, actions, output.logits.argmax(dim=-1))
        return actions, distribution.log_prob(actions), output.values

    def act_gated(
        self, batch: GraphBatch, plan: torch.Tensor, margin: float, deterministic: bool = True,
        uniform: torch.Tensor | None = None,
    ):
        """:meth:`act` behind the plan gate: positions, their log probabilities, values, and the ungated positions.

        ``plan`` holds, per row, the candidate position of the planner's own action (-1 for none). A row
        takes that position when it is selectable, unless the policy's own choice is at least ``margin``
        nats more likely: margin 0 leaves the policy alone, ``inf`` follows the planner wherever it can.
        Decision time only; nothing here is differentiated through.
        """
        own, _, values = self.act(batch, deterministic, uniform)
        output = self(batch)
        logp = torch.log_softmax(output.logits, dim=-1)
        width = output.feasible_mask.shape[1]
        plan = plan.to(own)
        held = plan.clamp(min=0, max=width - 1).view(-1, 1)
        selectable = (plan >= 0) & (plan < width) & output.feasible_mask.gather(1, held).squeeze(1)
        gap = logp.gather(1, own.view(-1, 1)).squeeze(1) - logp.gather(1, held).squeeze(1)
        actions = torch.where(selectable & (gap < margin), held.squeeze(1), own)
        return actions, logp.gather(1, actions.view(-1, 1)).squeeze(1), values, own

    def evaluate_actions(self, batch: GraphBatch, actions: torch.Tensor):
        """Score stored candidate positions; refuses any outside the mask."""
        output = self(batch)
        chosen = output.feasible_mask.gather(1, actions.view(-1, 1).long()).squeeze(1)
        if not bool(chosen.all().item()):
            offending = int(torch.nonzero(~chosen).view(-1)[0].item())
            raise ValueError(
                f"stored action {int(actions[offending].item())} is outside the "
                f"candidate set of batch element {offending}"
            )
        distribution = Categorical(logits=output.logits)
        return distribution.log_prob(actions), distribution.entropy(), output.values

    def save(self, directory: str | Path, prefix: str = "policy") -> None:
        from algo.checkpoint_io import save_torch_atomic

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_torch_atomic(self.state_dict(), directory / f"{prefix}.pt")
        self.config.save(directory / f"{prefix}_config.json")

    @classmethod
    def load(
        cls, directory: str | Path, prefix: str = "policy", map_location: str | torch.device = "cpu"
    ) -> GeneralistActorCritic:
        directory = Path(directory)
        policy = cls(GeneralistPolicyConfig.load(directory / f"{prefix}_config.json"))
        policy.load_state_dict(torch.load(directory / f"{prefix}.pt", map_location=map_location))
        return policy
