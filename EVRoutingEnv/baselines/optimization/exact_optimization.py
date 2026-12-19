"""Mathematical-programming baseline for the joint fleet-routing problem.

The stochastic, event-driven problem is not directly solvable to optimality, so
this baseline follows the standard deterministic-equivalent construction:

1. build the nominal capacitated routing model (assignment, sequencing, payload,
   energy-proportional recharge time, and the campaign objective -- either
   fleet makespan or total route time, see ``ExactPlannerParameters``);
2. solve it with CP-SAT to proven optimality (or to the best bound within a time
   limit) on the nominal instance;
3. execute the resulting visit order open-loop in the stochastic simulator,
   repairing only energy feasibility through the same safe-navigation routine
   the tuned heuristic uses.

Step 3 matters for fairness: an optimal nominal plan that is executed naively
would fail on the first adverse energy draw, which would understate the
baseline.  Giving the planner the heuristic's repair layer makes it strictly
stronger, so any remaining gap reflects the value of closed-loop decisions
rather than a missing implementation.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

from EVRoutingEnv.baselines.heuristics.canonical_baselines import (
    ActionKind,
    CandidateAction,
    GreedyHeuristicPolicy,
    HeuristicParameters,
    _energy,
    _travel_hours,
    decode_feasible_actions,
)
from EVRoutingEnv.baselines.heuristics.route_charging import (
    plan_route_charging_action,
)
from EVRoutingEnv.models.core.customer import TaskStatus


# CP-SAT is integral, so every duration is scaled and rounded. At 100 the grain
# was 0.01 h and rounding accumulated to ~0.02 h over a route, which is enough
# to blur a comparison against exhaustive enumeration; at 1000 the grain is 3.6
# seconds and costs the solver nothing at this instance size.
_TIME_SCALE = 1000.0


def refuse_unrevealed_requests(env, planner: str) -> None:
    """Day-ahead planning needs every request up front (plan section 7.5)."""
    if getattr(env, "request_engine", None) is not None:
        mode = env.request_mode
        block = "problem.loading=at_depot" if mode == "at_depot" else f"requests.mode={mode}"
        raise NotImplementedError(
            f"{planner} plans the whole day up front; it does not apply to {block}, "
            "where requests are revealed over time or loaded through depot manifests"
        )


def expected_station_wait(env) -> float:
    """Mean long-run Erlang C wait over the public stations (0 without traffic).

    At plan time nothing has been observed, so Kullman's memory-based estimate
    equals this long-run value; it is also what the shipped lookup tabulates.
    """
    stations = getattr(env, "public_stations", None)
    if stations is None:
        return 0.0
    waits = [stations.long_run_wait(node) for node in env.charging_nodes]
    return sum(waits) / len(waits) if waits else 0.0


@dataclass(frozen=True)
class ExactPlannerParameters:
    """Solver budget and nominal-model settings."""

    time_limit_seconds: float = 20.0
    workers: int = 4
    average_charging_power_kw: float = 300.0
    energy_safety_factor: float = 1.15
    target_soc: float = 0.8
    replan_on_completion: bool = True
    respect_planned_routes: bool = True
    use_route_charging_dp: bool = True
    # ``makespan`` minimizes the longest single route; ``total_time`` minimizes
    # the sum over trucks. They are different plans: makespan balances the two
    # routes even when that costs fleet hours. Whichever the campaign reports as
    # its objective is the one this baseline must be given, or the comparison
    # measures the objective mismatch rather than the method.
    objective: str = "makespan"
    # Price each charging stop at the stations' expected wait (Section 5.5).
    queue_aware: bool = False

    def __post_init__(self) -> None:
        if self.objective not in ("makespan", "total_time"):
            raise ValueError(
                f"objective must be 'makespan' or 'total_time', got {self.objective!r}"
            )

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PlanSolution:
    """Nominal plan plus the solver evidence needed to report it honestly."""

    routes: dict[int, list[int]]
    status: str
    objective_hours: float | None
    best_bound_hours: float | None
    wall_seconds: float

    @property
    def proven_optimal(self) -> bool:
        return self.status == "OPTIMAL"


def planned_route_can_return(env, plan: PlanSolution, truck) -> bool:
    """Finish an empty/exhausted route without taking another truck's work.

    An incomplete plan or an unserviceable task still on this route retains
    the existing recovery behavior. This is an execution option, not a bound.
    """
    if not plan.routes:
        return False
    covered = {node for route in plan.routes.values() for node in route}
    own_route = set(plan.routes.get(truck.truck_id, ()))
    for task in env.task_registry.tasks():
        if task.is_served:
            continue
        if task.node_id not in covered:
            return False
        if task.node_id in own_route and (
            task.claimed_by is None or task.claimed_by == truck.truck_id
        ):
            return False
    return True


def solve_nominal_plan(
    env,
    parameters: ExactPlannerParameters | None = None,
) -> PlanSolution:
    """Solve the nominal assignment and sequencing model under the chosen objective."""
    from ortools.sat.python import cp_model

    parameters = parameters or ExactPlannerParameters()
    refuse_unrevealed_requests(env, "day-ahead CP-SAT")
    depot = int(env.joint_instance.depot_node)
    wait_per_kwh = (
        expected_station_wait(env) / float(env.config["truck"]["battery_capacity"])
        if parameters.queue_aware
        else 0.0
    )
    tasks = [
        task
        for task in env.task_registry.tasks()
        if task.status in (TaskStatus.UNASSIGNED, TaskStatus.CLAIMED)
    ]
    trucks = [
        truck for truck in env.trucks if not truck.is_complete and not truck.failed
    ]
    if not tasks or not trucks:
        return PlanSolution({}, "EMPTY", None, None, 0.0)

    # Mode II (sequential preassigned): each truck's visit order is uniquely
    # fixed by (preassigned_to, sequence_position), so we construct the exact
    # fixed routes directly instead of building an O(N^2 K) MIP.
    if getattr(env, "sequential_routing", False):
        started = time.perf_counter()
        depot_node = int(env.joint_instance.depot_node)
        routes: dict[int, list[int]] = {}
        route_costs: list[float] = []
        for truck in trucks:
            seq = sorted(
                (task for task in tasks if task.preassigned_to == truck.truck_id),
                key=lambda task: (
                    task.sequence_position if task.sequence_position is not None else 0
                ),
            )
            order = [int(task.node_id) for task in seq]
            routes[truck.truck_id] = order
            if not order:
                route_costs.append(0.0)
                continue
            path = [depot_node, *order, depot_node]
            cost = 0.0
            for src, dst in zip(path, path[1:]):
                travel = _travel_hours(env, src, dst)
                energy = _energy(env, src, dst)
                if not math.isfinite(travel) or not math.isfinite(energy):
                    cost = math.inf
                    break
                recharge = energy / max(parameters.average_charging_power_kw, 1.0)
                cost += travel + recharge + energy * wait_per_kwh
            if math.isfinite(cost):
                cost += sum(float(task.base_service_time) for task in seq)
            route_costs.append(cost)
        if any(not math.isfinite(c) for c in route_costs):
            return PlanSolution({}, "INFEASIBLE", None, None, time.perf_counter() - started)
        objective_hours = (
            sum(route_costs)
            if parameters.objective == "total_time"
            else max(route_costs, default=0.0)
        )
        return PlanSolution(
            routes=routes,
            status="OPTIMAL",
            objective_hours=objective_hours,
            best_bound_hours=objective_hours,
            wall_seconds=time.perf_counter() - started,
        )

    nodes = [depot] + [int(task.node_id) for task in tasks]
    demands = [0.0] + [float(task.demand) for task in tasks]
    service = [0.0] + [float(task.base_service_time) for task in tasks]
    size = len(nodes)

    def arc_cost(source_index: int, target_index: int) -> int:
        """Nominal travel plus the recharge time that leg's energy implies."""
        travel = _travel_hours(env, nodes[source_index], nodes[target_index])
        energy = _energy(env, nodes[source_index], nodes[target_index])
        if not math.isfinite(travel) or not math.isfinite(energy):
            return -1
        recharge = energy / max(parameters.average_charging_power_kw, 1.0)
        return round((travel + recharge + energy * wait_per_kwh) * _TIME_SCALE)

    model = cp_model.CpModel()
    visit = {}
    arcs_by_truck: dict[int, dict[tuple[int, int], object]] = {}
    leg_costs = []

    for truck in trucks:
        truck_id = truck.truck_id
        arcs: list[tuple[int, int, object]] = []
        arc_literals: dict[tuple[int, int], object] = {}
        for node_index in range(size):
            literal = model.NewBoolVar(f"visit_t{truck_id}_n{node_index}")
            visit[(truck_id, node_index)] = literal
            # A self-loop marks a node this truck skips.  The depot needs one
            # too: without it the circuit is forced through the depot, which
            # forces the truck to serve at least one customer.  Under a
            # total-time objective the optimum often leaves a truck idle, so
            # that omission made the planner report a strictly worse plan and
            # still call it optimal -- exhaustive enumeration beat it on every
            # tiny instance until this was added.
            arcs.append((node_index, node_index, literal.Not()))

        # A circuit over customers alone would satisfy AddCircuit but describes
        # a route that never leaves the depot, so serving anything requires the
        # depot to be in this truck's circuit.
        for node_index in range(1, size):
            model.AddImplication(
                visit[(truck_id, node_index)], visit[(truck_id, 0)]
            )

        for source in range(size):
            for target in range(size):
                if source == target:
                    continue
                cost = arc_cost(source, target)
                if cost < 0:
                    continue
                literal = model.NewBoolVar(f"arc_t{truck_id}_{source}_{target}")
                arcs.append((source, target, literal))
                arc_literals[(source, target)] = literal
                model.AddImplication(literal, visit[(truck_id, source)])
                model.AddImplication(literal, visit[(truck_id, target)])
        model.AddCircuit(arcs)
        arcs_by_truck[truck_id] = arc_literals

        payload = round(float(truck.payload_capacity) * _TIME_SCALE)
        model.Add(
            sum(
                round(demands[index] * _TIME_SCALE) * visit[(truck_id, index)]
                for index in range(1, size)
            )
            <= payload
        )

        route_time = sum(
            arc_cost(source, target) * literal
            for (source, target), literal in arc_literals.items()
        ) + sum(
            round(service[index] * _TIME_SCALE) * visit[(truck_id, index)]
            for index in range(1, size)
        )
        leg_costs.append(route_time)

    for index in range(1, size):
        model.AddExactlyOne(visit[(truck.truck_id, index)] for truck in trucks)

    # eTFRP variant: a customer bound to one truck is not a decision variable of
    # the assignment problem at all, so fix it rather than leaving the solver to
    # rediscover it. Without this the planner would solve a strictly easier
    # problem than the policy is given, and the comparison would be meaningless.
    for index, task in enumerate(tasks, start=1):
        owner = getattr(task, "preassigned_to", None)
        if owner is None:
            continue
        for truck in trucks:
            model.Add(visit[(truck.truck_id, index)] == int(truck.truck_id == owner))

    if getattr(env, "sequential_routing", False):
        for truck in trucks:
            sequence = sorted(
                ((index, task) for index, task in enumerate(tasks, start=1)
                 if task.preassigned_to == truck.truck_id),
                key=lambda pair: pair[1].sequence_position,
            )
            path = [0, *(index for index, _ in sequence), 0]
            required = set(zip(path, path[1:])) if sequence else set()
            for arc, literal in arcs_by_truck[truck.truck_id].items():
                model.Add(literal == int(arc in required))

    # Exact lexicographic symmetry breaking over identical unencumbered trucks:
    # truck i may visit customer j only if truck i-1 visits some customer k < j.
    # This eliminates all K! truck-permutation symmetries without losing any
    # distinct solution under either total_time or makespan.
    if (
        len(trucks) > 1
        and not getattr(env, "sequential_routing", False)
        and all(
            getattr(task, "preassigned_to", None) is None
            and getattr(task, "claimed_by", None) is None
            for task in tasks
        )
        and len(
            {
                (
                    int(truck.current_node),
                    round(float(truck.current_battery), 3),
                    round(float(truck.payload_capacity), 6),
                    round(float(truck.remaining_payload), 6)
                    if truck.remaining_payload is not None
                    else -1.0,
                )
                for truck in trucks
            }
        )
        == 1
    ):
        for i in range(1, len(trucks)):
            prev_id = trucks[i - 1].truck_id
            curr_id = trucks[i].truck_id
            for j in range(1, size):
                model.AddBoolOr(
                    [visit[(curr_id, j)].Not()]
                    + [visit[(prev_id, k)] for k in range(1, j)]
                )

    if parameters.objective == "total_time":
        model.Minimize(sum(leg_costs))
    else:
        horizon = round(float(env.max_time) * _TIME_SCALE) * max(1, len(trucks))
        makespan = model.NewIntVar(0, horizon, "makespan")
        for route_time in leg_costs:
            model.Add(makespan >= route_time)
        model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(parameters.time_limit_seconds)
    solver.parameters.num_workers = int(parameters.workers)
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return PlanSolution({}, status_name, None, None, solver.WallTime())

    routes: dict[int, list[int]] = {}
    for truck in trucks:
        truck_id = truck.truck_id
        successor = {
            source: target
            for (source, target), literal in arcs_by_truck[truck_id].items()
            if solver.BooleanValue(literal)
        }
        order: list[int] = []
        current = 0
        seen = set()
        while current in successor and current not in seen:
            seen.add(current)
            current = successor[current]
            if current == 0:
                break
            order.append(int(nodes[current]))
        routes[truck_id] = order

    return PlanSolution(
        routes=routes,
        status=status_name,
        objective_hours=solver.ObjectiveValue() / _TIME_SCALE,
        best_bound_hours=solver.BestObjectiveBound() / _TIME_SCALE,
        wall_seconds=solver.WallTime(),
    )


class MathematicalProgrammingPolicy:
    """Execute a CP-SAT nominal plan with energy-safe repair."""

    name = "cpsat_plan"

    def __init__(
        self,
        parameters: ExactPlannerParameters | None = None,
        heuristic_parameters: HeuristicParameters | None = None,
    ):
        self.parameters = parameters or ExactPlannerParameters()
        self.navigator = GreedyHeuristicPolicy(
            heuristic_parameters
            or HeuristicParameters(
                energy_safety_factor=self.parameters.energy_safety_factor,
                target_soc=self.parameters.target_soc,
                demand_weight=2.0,
            )
        )
        self._plan: PlanSolution | None = None
        self._scenario_key: object = None
        self.last_plan: PlanSolution | None = None
        self._solves = 0
        self._fallbacks = 0
        self._decisions = 0

    def reset(self) -> None:
        self._plan = None
        self._scenario_key = None

    def _ensure_plan(self, env) -> PlanSolution:
        key = (id(env), env.scenario_seed)
        if self._plan is None or self._scenario_key != key:
            if self._scenario_key != key:
                # A new scenario: the per-episode counters describe this episode
                # only, so they restart with it.
                self._solves = 0
                self._fallbacks = 0
                self._decisions = 0
            self._plan = solve_nominal_plan(env, self.parameters)
            self._solves += 1
            self._scenario_key = key
            self.last_plan = self._plan
        return self._plan

    def diagnostics(self) -> dict:
        """Per-episode solver evidence published with the episode row.

        The gap is reported only when a bound exists and is meaningful; a run
        that proves nothing must not appear to have proven a gap of zero.
        """
        plan = self.last_plan
        if plan is None:
            return {"solver": "cpsat", "status": "NOT_RUN"}
        gap = None
        if (
            plan.objective_hours is not None
            and plan.best_bound_hours is not None
            and plan.objective_hours > 1e-9
        ):
            gap = (plan.objective_hours - plan.best_bound_hours) / plan.objective_hours
        return {
            "solver": "cpsat",
            "status": plan.status,
            "proven_optimal": plan.proven_optimal,
            "objective_hours": plan.objective_hours,
            "best_bound_hours": plan.best_bound_hours,
            "relative_gap": gap,
            "solver_wall_seconds": plan.wall_seconds,
            "solves": self._solves,
            "decisions": self._decisions,
            "plan_fallbacks": self._fallbacks,
        }

    def __call__(self, env, observation=None, info=None) -> int:
        plan = self._ensure_plan(env)
        candidates = decode_feasible_actions(env)
        truck = env.trucks[env.active_truck_id]
        by_kind: dict[ActionKind, list[CandidateAction]] = {}
        for candidate in candidates:
            by_kind.setdefault(candidate.kind, []).append(candidate)

        self._decisions += 1
        remaining = self._remaining_planned_stops(env, plan, truck)
        goal = remaining[0] if remaining else None
        depot_node = int(env.joint_instance.depot_node)
        if (
            goal is None
            and self.parameters.respect_planned_routes
            and planned_route_can_return(env, plan, truck)
        ):
            goal = depot_node
            route_for_dp = [depot_node]
        elif goal is not None:
            route_for_dp = remaining + [depot_node]
        else:
            self._fallbacks += 1
            goal = self.navigator._select_goal(
                env,
                truck,
                by_kind.get(ActionKind.CUSTOMER, []),
                by_kind.get(ActionKind.DEPOT, []),
            )
            route_for_dp = [int(goal)] if goal is not None else []

        if self.parameters.use_route_charging_dp and route_for_dp:
            dp_action = plan_route_charging_action(
                env,
                truck,
                route_for_dp,
                candidates,
                by_kind,
                energy_safety_factor=self.parameters.energy_safety_factor,
            )
            if dp_action is not None:
                return dp_action
        return self.navigator.navigate_toward(env, truck, goal, candidates, by_kind)

    def _remaining_planned_stops(self, env, plan: PlanSolution, truck) -> list[int]:
        """All stops still owed on this truck's route that fit remaining payload."""
        route = plan.routes.get(truck.truck_id, [])
        if not route:
            return []
        payload = (
            float(truck.remaining_payload)
            if truck.remaining_payload is not None
            else math.inf
        )
        stops: list[int] = []
        used_payload = 0.0
        for node in route:
            try:
                task = env.task_registry.task_for_node(int(node))
            except KeyError:
                continue
            if task.status is TaskStatus.SERVED or task.status is TaskStatus.IN_SERVICE:
                continue
            if task.status is TaskStatus.CLAIMED and task.claimed_by != truck.truck_id:
                continue
            demand = float(task.demand)
            if demand > payload + 1e-9:
                continue
            if used_payload + demand > payload + 1e-9:
                continue
            stops.append(int(node))
            used_payload += demand
        return stops

    def _next_planned_stop(self, env, plan: PlanSolution, truck) -> int | None:
        """First stop on this truck's route that the fleet still owes."""
        remaining = self._remaining_planned_stops(env, plan, truck)
        return remaining[0] if remaining else None
