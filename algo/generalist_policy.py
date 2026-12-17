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


CRITIC_HEADS = ("shared", "family", "class")
ACTOR_HEADS = ("shared", "class")
CRITIC_FAMILIES = ("longhaul", "same_day", "drayage")
_FAMILY_COLUMNS = [CONTEXT_FEATURE_NAMES.index(name) for name in ("mode_static", "mode_same_day", "mode_drayage")]
# The five problem classes of the benchmark (suite_v13), in the order of ``problem_class``'s indices. The names
# are those of ``algo.generalist_ppo.problem_category``, which reads a problem's name for reports; this module
# reads the published parameters of the context row, so a held-out problem routes itself.
PROBLEM_CLASSES = ("lh_plain", "lh_congested", "lh_hos", "sameday", "drayage")
# A family critic's head seeds these class critics when a class-head policy adopts it.
_FAMILY_OF_CLASS = {"lh_plain": "longhaul", "lh_congested": "longhaul", "lh_hos": "longhaul",
                    "sameday": "same_day", "drayage": "drayage"}
_HOS_COLUMN = CONTEXT_FEATURE_NAMES.index("hos_enabled")
_PUBLIC_COLUMN = CONTEXT_FEATURE_NAMES.index("public_charging")


def critic_family(context: torch.Tensor) -> torch.Tensor:
    """Each row's critic family from its mode flags: 0 long-haul (static), 1 same-day, 2 drayage."""
    return context[:, _FAMILY_COLUMNS].argmax(dim=-1)


def problem_class(context: torch.Tensor) -> torch.Tensor:
    """Each row's problem class (an index into :data:`PROBLEM_CLASSES`) from the raw context row.

    Precedence: drayage, same-day, then a static problem with hours of service, a static problem with public
    charging (congested stations), and otherwise plain long haul. Only published parameters are read: the mode
    flags, ``hos_enabled`` and ``public_charging``. A row without exactly one mode flag is refused.
    """
    modes = context[:, _FAMILY_COLUMNS]
    if not bool((modes.sum(dim=-1) == 1).all().item()):
        raise ValueError("a context row does not carry exactly one mode flag; its problem class is undefined")
    static, same_day, drayage = (modes[:, index] > 0.5 for index in range(3))
    hos = context[:, _HOS_COLUMN] > 0.5
    public = context[:, _PUBLIC_COLUMN] > 0.5
    out = torch.zeros(context.shape[0], dtype=torch.long, device=context.device)
    out = torch.where(static & public, torch.ones_like(out), out)
    out = torch.where(static & hos, torch.full_like(out, 2), out)
    out = torch.where(same_day, torch.full_like(out, 3), out)
    return torch.where(drayage, torch.full_like(out, 4), out)


def observation_classes(contexts) -> "np.ndarray":
    """:func:`problem_class` of raw context rows (a sequence of 1-D arrays, or one 2-D array), as int64 numbers."""
    import numpy as np

    rows = np.asarray(contexts, dtype=np.float32).reshape(-1, len(CONTEXT_FEATURE_NAMES))
    return problem_class(torch.from_numpy(rows)).numpy().astype(np.int64)


def config_class(config: dict) -> str:
    """The class :func:`problem_class` gives a problem's states, read from its configuration.

    Mirrors the published columns of ``algo.generalist_observation._context_row``: the request mode (static
    without a ``requests`` block), ``hours_of_service.enabled`` and ``public_charging.enabled``.
    """
    mode = (config.get("requests") or {}).get("mode") if "requests" in config else "static"
    if mode == "drayage":
        return "drayage"
    if mode == "same_day":
        return "sameday"
    if mode != "static":
        raise ValueError(f"request mode {mode!r} has no problem class")
    if bool((config.get("hours_of_service") or {}).get("enabled")):
        return "lh_hos"
    if bool((config.get("public_charging") or {}).get("enabled")):
        return "lh_congested"
    return "lh_plain"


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
    # "shared": one action head for every problem; "class": one per problem class (``PROBLEM_CLASSES``), each
    # state scored by its own class's head only, routed by :func:`problem_class` (suite_v13). "class" critics
    # are routed the same way.
    actor_heads: str = "shared"
    # A learned margin for the planner's own action: the score of the candidate the observation marks
    # (``GraphObservation.plan_position``) is raised by ``margin(state)`` nats, a small head that starts
    # at ``plan_margin_init`` everywhere. The policy then follows the planner unless its other scores
    # beat that margin, and training moves the margin state by state.
    plan_default: bool = False
    plan_margin_init: float = 4.0
    feature_schema_version: str = GENERALIST_SCHEMA_VERSION
    # Above 0, the view and the simulator offer a wait of up to this many hours (amendment 61).
    long_wait_hours: float = 0.0
    # Long-haul classes deciding at the customer level (``ObservationSpec.customer_level``, suite_v13).
    customer_level: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "customer_level", tuple(str(entry) for entry in self.customer_level))
        if self.critic_heads not in CRITIC_HEADS:
            raise ValueError(f"critic_heads must be one of {CRITIC_HEADS}, got {self.critic_heads!r}")
        if self.actor_heads not in ACTOR_HEADS:
            raise ValueError(f"actor_heads must be one of {ACTOR_HEADS}, got {self.actor_heads!r}")
        if self.actor_heads == "class" and self.plan_default:
            raise ValueError("class actor heads do not support the plan margin (plan_default)")
        if self.plan_default and not self.plan_conditioned:
            raise ValueError("plan_default needs plan_conditioned")
        if not math.isfinite(self.plan_margin_init):
            raise ValueError("plan_margin_init must be finite")
        for name in ("hidden_dim", "encoder_layers", "action_head_layers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        ObservationSpec(self.charger_budget, self.fleet_assignment, self.plan_conditioned, self.charge_plan,
                        self.long_wait_hours, self.customer_level)
        if self.feature_schema_version != GENERALIST_SCHEMA_VERSION:
            raise ValueError(
                f"checkpoint feature schema {self.feature_schema_version!r} is incompatible "
                f"with {GENERALIST_SCHEMA_VERSION!r}; retrain using the current observation"
            )

    @property
    def observation_spec(self) -> ObservationSpec:
        return ObservationSpec(self.charger_budget, self.fleet_assignment, self.plan_conditioned, self.charge_plan,
                               self.long_wait_hours, self.customer_level)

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
        # Action columns whose statistics stay at mean 0, variance 1 (a class-head policy's long-wait flag: its
        # standardized value is then the flag itself, so a zero weight leaves every other candidate unchanged).
        self.fixed_action_columns: list[int] = []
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
        if self.fixed_action_columns:
            columns = torch.as_tensor(self.fixed_action_columns, device=self.normalizer.action_mean.device)
            self.normalizer.action_mean[columns] = 0.0
            self.normalizer.action_var[columns] = 1.0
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
        # Set by ``GeneralistPPO.freeze``: the encoder then runs without autograd (its weights never change).
        self.encoder_frozen = False
        hidden = config.hidden_dim
        dims = feature_dims(config.observation_spec)
        self.encoder = GeneralistGraphEncoder(
            hidden, config.encoder_layers, config.nonlinear_edge_messages, dims
        )
        def head() -> CompleteGraphGCNActionHead:
            return CompleteGraphGCNActionHead(hidden, hidden, dims["action"] + 2 * hidden,
                                              num_layers=config.action_head_layers)

        if config.actor_heads == "class":
            self.action_heads = nn.ModuleDict({name: head() for name in PROBLEM_CLASSES})
            if config.long_wait_hours > 0:
                # The long wait is offered from the first update (suite_v13), not widened in at a fork: its flag
                # column starts at zero weight (a long wait scores as the wait it flags, as after the widening of
                # amendment 61) and keeps fixed statistics; behaviour cloning never labels it (``imitation_view``).
                column = dims["action"] - 1
                self.encoder.fixed_action_columns = [column]
                with torch.no_grad():
                    for module in self.action_heads.values():
                        module.action_proj.weight[:, column] = 0.0
        else:
            self.action_head = head()
        if config.critic_heads == "family":
            self.value_heads = nn.ModuleDict({family: _critic(hidden) for family in CRITIC_FAMILIES})
        elif config.critic_heads == "class":
            self.value_heads = nn.ModuleDict({name: _critic(hidden) for name in PROBLEM_CLASSES})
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
        if self.config.critic_heads == "shared":
            return self.value_head(pooled).squeeze(-1)
        if self.config.critic_heads == "class":
            names, route = PROBLEM_CLASSES, problem_class(batch.context)
        else:
            names, route = CRITIC_FAMILIES, critic_family(batch.context)
        stacked = torch.stack([self.value_heads[name](pooled).squeeze(-1) for name in names], dim=1)
        return stacked.gather(1, route.view(-1, 1)).squeeze(1)

    def _score(self, pooled: torch.Tensor, flat: torch.Tensor, ptr: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
        """The flat candidate logits: one shared head, or each state's own class head on its rows only."""
        if self.config.actor_heads == "shared":
            return self.action_head(pooled, flat, ptr).logits
        counts = ptr[1:] - ptr[:-1]
        route = problem_class(batch.context)
        owner = torch.repeat_interleave(route, counts)
        logits = flat.new_empty(flat.shape[0])
        for index, name in enumerate(PROBLEM_CLASSES):
            states = torch.nonzero(route == index).view(-1)
            if not states.numel():
                continue
            if states.numel() == route.numel():
                return self.action_heads[name](pooled, flat, ptr).logits
            select = owner == index
            sub = torch.zeros(states.numel() + 1, dtype=ptr.dtype, device=ptr.device)
            torch.cumsum(counts[states], dim=0, out=sub[1:])
            logits[select] = self.action_heads[name](pooled[states], flat[select], sub).logits
        return logits

    def adopt(self, state: dict) -> None:
        """Load a checkpoint into this policy, widening its heads where this policy has more.

        A shared critic seeds every family or class critic; a family critic seeds the class critics of its
        family (long-haul -> the three long-haul classes); a shared action head seeds every class head. A
        checkpoint without a plan margin leaves this policy's margin head at its start. Nothing narrows: a
        class or family checkpoint does not load into a shared policy.
        """
        state = dict(state)

        def spread(old: str, new: list[str]) -> None:
            for key in [key for key in state if key.startswith(old)]:
                tensor = state.pop(key)
                for prefix in new:
                    state[key.replace(old, prefix, 1)] = tensor.clone()

        if self.config.critic_heads == "family" and any(key.startswith("value_head.") for key in state):
            spread("value_head.", [f"value_heads.{family}." for family in CRITIC_FAMILIES])
        if self.config.critic_heads == "class":
            if any(key.startswith("value_head.") for key in state):
                spread("value_head.", [f"value_heads.{name}." for name in PROBLEM_CLASSES])
            elif any(key.startswith("value_heads.longhaul.") for key in state):
                for family in CRITIC_FAMILIES:
                    spread(f"value_heads.{family}.",
                           [f"value_heads.{name}." for name in PROBLEM_CLASSES if _FAMILY_OF_CLASS[name] == family])
        if self.config.actor_heads == "class" and any(key.startswith("action_head.") for key in state):
            spread("action_head.", [f"action_heads.{name}." for name in PROBLEM_CLASSES])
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
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.encoder_frozen):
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
        logits = scatter_logits(self._score(pooled, rows[mask], ptr, batch), ptr, mask)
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
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.encoder_frozen):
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
