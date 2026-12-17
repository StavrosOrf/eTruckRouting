"""Customer-level long-haul decisions (suite_v13): the policy picks a truck's next customer, rules drive in between.

On static (long-haul) problems the primitive actions are hops to stations and customers, charge levels, queue
joins and rests. Two thirds of the teacher's primitive decisions are station waypoints of an energy path toward a
customer the policy cannot see (amendment 45), so a planner-free policy imitating them fails. Here the decision is
made where the planner's own choice is: which open customer the active truck serves next (or that it goes home and
retires). Between such decisions a :class:`CustomerLevelExecutor` drives the truck with the rules of
:class:`~EVRoutingEnv.baselines.optimization.longhaul.closure_executor.ClosureExecutor` (precomputed station
closure, rule-based charging, hours-of-service rests, queue joins), without any route search or time-0 plan: no
planner runs at decision time.

:class:`CustomerLevelDriver` holds each truck's reservation (its chosen next customer). The simulator claims a
customer only on the final hop, so a reservation is what keeps two trucks from heading to the same customer.
The driver is used two ways:

* by :class:`algo.generalist_observation.GeneralistEnv` when its view names the problem's class in
  ``ObservationSpec.customer_level``: one environment step is one customer decision, the executor's primitive
  steps run inside it, and the observation's candidates are the customers (plus the depot);
* by :class:`CustomerLevelController` (``env -> primitive action``), which asks a chooser for the customer, for the
  no-training oracles of the pre-registration (amendment 65, P0a) and for building demonstrations.

Customer actions keep the simulator's ids (``num_charging_nodes + slot``; the depot action), so the teacher's
labels and the policy's candidate positions use one id space.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from EVRoutingEnv.baselines.optimization.longhaul.closure_executor import CHARGE_RULES, ClosureExecutor
from EVRoutingEnv.baselines.optimization.longhaul.policy import LonghaulPlanPolicy, LonghaulSettings
from EVRoutingEnv.models.core.customer import TaskStatus

DEPOT = -1  # the reservation of a truck sent home to retire
CUSTOMER_LEVEL_FEATURE_NAMES = (
    "closure_hours", "closure_energy_fraction", "closure_stations", "closure_rests",
    "return_hours", "horizon_slack", "drive_allowance",
)
# One customer decision runs at most this many primitive steps (a guard against a stuck executor).
MAX_PRIMITIVE_STEPS = 20_000


def parse_customer_level(entries: Sequence[str]) -> dict[str, str]:
    """``{class: charge rule}`` from ``ObservationSpec.customer_level`` entries ``"CLASS"`` or ``"CLASS:RULE"``."""
    from algo.generalist_policy import PROBLEM_CLASSES

    out: dict[str, str] = {}
    for entry in entries:
        name, _, rule = str(entry).partition(":")
        rule = rule or "R2"
        if name not in PROBLEM_CLASSES[:3]:
            raise ValueError(f"customer-level decisions apply to the long-haul classes {PROBLEM_CLASSES[:3]}, not {name!r}")
        if rule not in CHARGE_RULES:
            raise ValueError(f"charge rule {rule!r} is not one of {CHARGE_RULES}")
        if name in out:
            raise ValueError(f"{name} is named twice in customer_level")
        out[name] = rule
    return out


class CustomerLevelExecutor(ClosureExecutor):
    """:class:`ClosureExecutor` without a time-0 plan: each truck's route is the customer the driver reserved."""

    def __init__(self, charge_rule: str = "R2", *, queue_limit_hours: float = 1.0, top_level: float = 0.8):
        super().__init__(LonghaulSettings(name="customer_level", replan="none"), None, charge_rule=charge_rule,
                         queue_limit_hours=queue_limit_hours, top_level=top_level)

    def _plan_initial(self, env) -> None:
        self.routes = {int(truck.truck_id): [] for truck in env.trucks}
        self.stats["plan"] = None

    def ensure(self, env) -> None:
        """Set up for ``env``'s episode (the base class does it lazily on its first call)."""
        key = (id(env), int(env.scenario_seed))
        if key != self._key:
            self._key = key
            self._setup(env)


class CustomerLevelDriver:
    """Reservations, candidates and features of customer-level decisions on one static environment."""

    def __init__(self, charge_rule: str = "R2"):
        self.executor = CustomerLevelExecutor(charge_rule)
        self.reservations: dict[int, int] = {}
        self.stats = {"decisions": 0, "primitive_steps": 0}

    # -- episode ------------------------------------------------------------
    def reset(self, env) -> None:
        self.executor._key = None
        self.executor.ensure(env)
        self.reservations = {}
        self.stats = {"decisions": 0, "primitive_steps": 0}

    def _truck(self, env):
        if env.active_truck_id is None:
            return None
        return env.trucks[env.active_truck_id]

    def _payload(self, truck) -> float:
        return float(truck.remaining_payload) if truck.remaining_payload is not None else math.inf

    # -- decisions ----------------------------------------------------------
    def needs_decision(self, env) -> bool:
        """Whether the active truck needs a new customer: no live reservation (none, served, taken, too heavy)."""
        truck = self._truck(env)
        if truck is None:
            return False
        target = self.reservations.get(int(truck.truck_id))
        if target is None:
            return True
        if target == DEPOT:
            return False
        task = env.task_registry.task_for_node(int(target))
        if task.status is TaskStatus.SERVED:
            return True
        if task.status in (TaskStatus.IN_SERVICE, TaskStatus.CLAIMED):
            return task.claimed_by is None or int(task.claimed_by) != int(truck.truck_id)
        return float(task.demand) > self._payload(truck) + 1e-9

    def candidates(self, env) -> list[int]:
        """The active truck's choices, as simulator action ids: open customers it can carry and reach, then the depot.

        A customer is open when it is not served, in service, claimed by another truck, or reserved by another
        truck; reachable when the station closure has a path to it from the truck's node.
        """
        executor = self.executor
        executor.ensure(env)
        truck = self._truck(env)
        if truck is None:
            return []
        me = int(truck.truck_id)
        taken = {int(node) for truck_id, node in self.reservations.items() if truck_id != me and node != DEPOT}
        payload = self._payload(truck)
        here = executor.net.position[int(truck.current_node)]
        out = []
        for slot, task in enumerate(executor.tasks):
            node = int(task.node_id)
            live = env.task_registry.task_for_node(node)
            if live.status in (TaskStatus.SERVED, TaskStatus.IN_SERVICE) or node in taken:
                continue
            if live.status is TaskStatus.CLAIMED and int(live.claimed_by) != me:
                continue
            if float(live.demand) > payload + 1e-9:
                continue
            target = executor.net.position[node]
            if target != here and not math.isfinite(float(executor.net.closure_hours[here, target])):
                continue
            out.append(executor.n_chargers + slot)
        out.append(executor.depot_action)
        return out

    def assign(self, env, action: int) -> None:
        """Reserve the customer (or the depot) of ``action`` for the active truck and count the decision."""
        executor = self.executor
        executor.ensure(env)
        truck = self._truck(env)
        if truck is None:
            raise RuntimeError("no active truck to assign a customer to")
        me = int(truck.truck_id)
        action = int(action)
        if action == executor.depot_action:
            self.reservations[me] = DEPOT
            executor.routes[me] = []
        elif executor.n_chargers <= action < executor.depot_action:
            node = int(executor.tasks[action - executor.n_chargers].node_id)
            if node in {n for t, n in self.reservations.items() if t != me}:
                raise ValueError(f"customer node {node} is reserved by another truck")
            self.reservations[me] = node
            executor.routes[me] = [node]
        else:
            raise ValueError(f"action {action} is not a customer-level choice (a customer or the depot)")
        self.stats["decisions"] += 1

    def primitive(self, env) -> int:
        """The executor's primitive action for the active truck, toward its reservation."""
        self.stats["primitive_steps"] += 1
        return int(self.executor(env))

    # -- features -----------------------------------------------------------
    def features(self, env, actions: Sequence[int], horizon: float, battery: float) -> np.ndarray:
        """``CUSTOMER_LEVEL_FEATURE_NAMES`` per candidate: the closure path's hours, worst-case energy to its first
        station (over the battery), stations on it, hours-of-service rests it needs, the hours home from the
        target, the horizon left after reaching it, serving it and returning, and the active truck's driving
        allowance. Hours are fractions of the horizon."""
        from EVRoutingEnv.models.core.hours_of_service import driving_allowance

        executor, net = self.executor, self.executor.net
        truck = self._truck(env)
        rows = np.zeros((len(actions), len(CUSTOMER_LEVEL_FEATURE_NAMES)), dtype=np.float32)
        if truck is None:
            return rows
        here = net.position[int(truck.current_node)]
        now, depot = float(env.global_clock), executor.depot
        allowance = 0.0
        limit = None
        hos = getattr(env, "hos", None)
        if hos is not None and executor.regime is not None:
            allowance = float(driving_allowance(executor.regime, hos.clock(int(truck.truck_id))))
            limit = float(executor.regime.driving_before_break)
        for position, action in enumerate(actions):
            if int(action) == executor.depot_action:
                target, service = depot, 0.0
            else:
                task = executor.tasks[int(action) - executor.n_chargers]
                target, service = net.position[int(task.node_id)], float(task.base_service_time)
            hours = float(net.closure_hours[here, target]) if target != here else 0.0
            home = float(net.closure_hours[target, depot]) if target != depot else 0.0
            path = net.path(here, target) if target != here else []
            stations = sum(node in executor._stations for node in path[:-1])
            first = executor._energy(here, path, to_station=True) if path else 0.0
            rests = math.floor(hours / limit) if limit and math.isfinite(hours) else 0
            finite = math.isfinite(hours) and math.isfinite(home)
            rows[position] = (
                min(hours / horizon, 2.0) if math.isfinite(hours) else 2.0,
                first / battery if math.isfinite(first) else 2.0,
                stations / 5.0,
                rests / 5.0,
                min(home / horizon, 2.0) if math.isfinite(home) else 2.0,
                (float(env.max_time) - now - hours - service - home) / horizon if finite else -2.0,
                allowance / horizon,
            )
        return rows


class CustomerLevelController:
    """``env -> primitive action`` on a primitive environment: a chooser picks the customer, the executor drives.

    ``choose(env, driver, candidates) -> action id`` is asked whenever the active truck needs a customer
    (the oracles' order rules, or a teacher building demonstrations). ``macro`` records the customer-level
    actions of the episode in order, so they can be replayed in the customer-level environment.
    """

    def __init__(self, choose: Callable, charge_rule: str = "R2", name: str = "customer_level"):
        self.choose = choose
        self.driver = CustomerLevelDriver(charge_rule)
        self.name = name
        self.macro: list[int] = []
        self._steps = -1
        self.stats: dict = {}

    def __call__(self, env, observation=None, info=None) -> int:
        if env.episode_steps <= self._steps or self._steps < 0:
            self.driver.reset(env)
            self.macro = []
        self._steps = int(env.episode_steps)
        while self.driver.needs_decision(env):
            options = self.driver.candidates(env)
            action = int(self.choose(env, self.driver, options))
            if action not in options:
                raise ValueError(f"the chooser picked {action}, not among the candidates {options[:8]}...")
            self.driver.assign(env, action)
            self.macro.append(action)
        action = self.driver.primitive(env)
        self.stats = {**self.driver.stats, **{key: self.driver.executor.stats.get(key, 0)
                                              for key in ("fallbacks", "rests", "charges", "closure_moves",
                                                          "detours", "queue_joined", "queue_left")}}
        return action


# -- order rules (oracles O2, O3) -----------------------------------------------


def plan_follower(routes: dict[int, list[int]], *, skip_infeasible: bool = False) -> Callable:
    """O2: each truck's next customer in a given route (the bank's time-0 plan), the depot when none is left.

    With ``skip_infeasible`` (O3a) a planned customer that is no longer a candidate is skipped, not ended on.
    """
    def choose(env, driver, options):
        executor = driver.executor
        truck = env.trucks[env.active_truck_id]
        allowed = set(options)
        for node in routes.get(int(truck.truck_id), []):
            live = env.task_registry.task_for_node(int(node))
            if live.status in (TaskStatus.SERVED, TaskStatus.IN_SERVICE):
                continue
            action = executor.n_chargers + executor.slot_of_node[int(node)]
            if action in allowed:
                return action
            if not skip_infeasible:
                break
        return executor.depot_action

    return choose


def nearest_feasible(env, driver, options):
    """O3c: the closest candidate by closure cost that still leaves time to serve it and get home."""
    executor, net = driver.executor, driver.executor.net
    truck = env.trucks[env.active_truck_id]
    here, depot = net.position[int(truck.current_node)], executor.depot
    now, end = float(env.global_clock), float(env.max_time) - 1.0
    best, best_cost = executor.depot_action, math.inf
    for action in options:
        if action == executor.depot_action:
            continue
        task = executor.tasks[action - executor.n_chargers]
        target = net.position[int(task.node_id)]
        hours = float(net.closure_hours[here, target]) + float(task.base_service_time) + float(net.closure_hours[target, depot])
        if now + hours > end:
            continue
        cost = float(net.closure_cost[here, target])
        if cost < best_cost:
            best, best_cost = action, cost
    return best


class LonghaulCustomerTeacher(LonghaulPlanPolicy):
    """The DAgger teacher of customer-level decisions: the long-haul planner's next customer for the active truck.

    The plan (the cached full-budget time-0 plan of the seed, as ``algo.generalist_experts.longhaul_cached``) is
    reconciled with the state and re-planned on deviations, without the per-decision continuation search
    (:meth:`planned_routes`); customers reserved by other trucks count as theirs. Returns a simulator action id:
    the customer's, or the depot's when the plan has nothing left for the truck.
    """

    def remaining(self, env, truck) -> list[int]:
        reserved = getattr(env, "customer_reservations", None) or {}
        others = {int(node) for truck_id, node in reserved.items() if int(truck_id) != int(truck.truck_id) and node != DEPOT}
        return [node for node in super().remaining(env, truck) if int(node) not in others]

    def __call__(self, env, observation=None, info=None) -> int:
        routes = self.planned_routes(env)
        nodes = routes.get(int(env.active_truck_id), [])
        if not nodes:
            return int(self.depot_action)
        return int(self.n_chargers + self.slot_of_node[int(nodes[0])])
