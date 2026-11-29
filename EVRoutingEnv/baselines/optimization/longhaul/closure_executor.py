"""A plan executor without the per-decision route search (amendment 57: the closure-oracle gate).

:class:`~EVRoutingEnv.baselines.optimization.longhaul.policy.LonghaulPlanPolicy` re-solves the continuation label
search at every decision (charging levels, station waypoints, rests). On the hours-of-service problems that search
alone costs about as much as the cheapest gate-passing planner, so a learned policy that hands routing to it cannot
save computation there. This executor keeps the same customer order (the time-0 plan, from a plan cache or the ALNS)
and replaces the search with table look-ups and three rules:

* route: the precomputed waypoint closure (``LonghaulNetwork.path``) toward the truck's next planned customer, then
  the following ones and the depot;
* rests (hours of service, stops only): before a hop longer than the driving allowance, a break if one restores
  enough driving, else a daily rest (the simulator's own ``hours_of_service`` functions);
* public queues: join when the observed newcomer wait is at most ``queue_limit_hours`` or when the battery cannot
  reach the next station of the chain without charging here;
* detours: before a hop after which no station would be within worst-case reach (the closure only inserts a station
  where one leg exceeds the battery, not where consecutive legs add up), the reachable station with the least
  closure cost toward the next stop instead (not from a station the truck has just charged full at);
* charging, at a station only when the battery does not cover the chain up to the next station (worst-case energy):
  ``R1`` the smallest level that covers that segment; ``R2`` the smallest level that covers the rest of the route,
  else the top level; ``R3`` as ``R2`` with the top level capped at ``top_level``.

Anything the rules cannot answer goes to the base class's counted fallback (greedy navigation to the next stop).
It never calls :meth:`ContinuationSearch.solve` after the time-0 plan (whose route durations the base class verifies
with it, once per truck, when the plan is not cached).
"""

from __future__ import annotations

import numpy as np

from EVRoutingEnv.baselines.optimization.longhaul.policy import LonghaulPlanPolicy, LonghaulSettings
from EVRoutingEnv.models.core.hours_of_service import HosActivity, apply, driving_allowance, rest_hours
from EVRoutingEnv.state.feasibility import ActionKind, joint_action_feasibility

CHARGE_RULES = ("R1", "R2", "R3")


class ClosureExecutor(LonghaulPlanPolicy):
    """The time-0 plan executed along the waypoint closure, with rule-based charging, rests and queues."""

    def __init__(self, settings: LonghaulSettings | None = None, plan_cache: dict | None = None, *,
                 charge_rule: str = "R2", queue_limit_hours: float = 1.0, top_level: float = 0.8):
        super().__init__(settings, plan_cache)
        if charge_rule not in CHARGE_RULES:
            raise ValueError(f"charge_rule must be one of {CHARGE_RULES}")
        self.charge_rule = charge_rule
        self.queue_limit_hours = float(queue_limit_hours)
        self.top_level = float(top_level)

    # ------------------------------------------------------------------
    def chain(self, here: int, nodes: list[int]) -> list[int]:
        """Matrix indices to visit from ``here`` through the planned customers ``nodes`` and the depot."""
        out, current = [], int(here)
        for stop in [self.net.position[int(node)] for node in nodes] + [self.depot]:
            if stop == current:
                continue
            path = self.net.path(current, stop)
            if not path:
                break
            out += path
            current = stop
        return out

    def _energy(self, here: int, chain: list[int], *, to_station: bool) -> float:
        """Worst-case kWh along ``chain`` from ``here``: up to its first station, or to its end."""
        stations = self._stations
        total, previous = 0.0, int(here)
        for node in chain:
            total += self.net.margin * float(self.net.energy[previous, node])
            if to_station and node in stations:
                break
            previous = node
        return total

    def _first_need(self, here: int, chain: list[int]) -> float:
        """Worst-case kWh to make the chain's first hop and, if it ends at a customer, still reach a station."""
        if not chain:
            return 0.0
        first = chain[0]
        need = self.net.margin * float(self.net.energy[here, first])
        if first not in self._stations and first != self.depot:
            need += float(self._escape[first])
        return need

    def safe(self, here: int, battery: float, step: int) -> bool:
        """Whether driving to ``step`` keeps a station (or the depot) reachable at worst-case energy."""
        after = battery - self.net.margin * float(self.net.energy[here, step])
        if after < -1e-9:
            return False
        return step in self._stations or step == self.depot or after >= float(self._escape[step]) - 1e-9

    def charge_level(self, battery: float, here: int, chain: list[int]) -> float | None:
        """The level this rule charges to at a station, or ``None`` to drive on."""
        capacity = self.net.capacity
        segment = max(self._energy(here, chain, to_station=True), self._first_need(here, chain))
        if battery >= segment - 1e-9:
            return None
        top = max(self.levels) if self.charge_rule != "R3" else min(max(self.levels), self.top_level)
        need = segment if self.charge_rule == "R1" else self._energy(here, chain, to_station=False)
        if self.charge_rule != "R1" and need > top * capacity:
            need = max(segment, top * capacity)
        covering = [level for level in sorted(self.levels) if level * capacity >= need - 1e-9]
        level = covering[0] if covering else max(self.levels)
        return level if level * capacity > battery + 1.0 else None

    def detour(self, here: int, battery: float, chain: list[int]) -> int | None:
        """The station reachable on the battery now (worst-case energy, one hop) that costs least on the way to the
        chain's next stop that is not a station, or ``None``."""
        net, net_stations = self.net, self.net.chargers
        target = next((node for node in chain if node not in self._stations), chain[-1])
        energy, hours = net.energy[here, net_stations], net.hours[here, net_stations]
        reach = (np.isfinite(energy) & (net.margin * energy <= battery + 1e-9) & (hours <= net.max_hop_hours + 1e-9)
                 & (net_stations != here))
        if not reach.any():
            return None
        cost = np.where(reach, net.closure_cost[here, net_stations] + net.closure_cost[net_stations, target], np.inf)
        best = int(np.argmin(cost))
        return int(net_stations[best]) if np.isfinite(cost[best]) else None

    def _rest(self, clock, hop_hours: float) -> ActionKind | None:
        """The rest to take before a hop of ``hop_hours``, or ``None`` when the allowance covers it."""
        if self.regime is None or clock is None or hop_hours <= driving_allowance(self.regime, clock) + 1e-9:
            return None
        rested = apply(self.regime, clock, HosActivity.REST_BREAK, rest_hours(self.regime, clock, "break"))
        if hop_hours <= driving_allowance(self.regime, rested) + 1e-9:
            return ActionKind.REST_BREAK
        return ActionKind.REST_DAILY

    # ------------------------------------------------------------------
    def _setup(self, env) -> None:
        super()._setup(env)
        self._stations = {int(index) for index in self.net.chargers}
        net, stations = self.net, self.net.chargers
        energy = net.margin * net.energy[:, stations]
        usable = np.isfinite(energy) & (net.hours[:, stations] <= net.max_hop_hours + 1e-9)
        usable &= stations[None, :] != np.arange(len(net.nodes))[:, None]
        # Worst-case kWh from each node to its nearest other station: what a truck must keep on arrival.
        self._escape = np.where(usable, energy, np.inf).min(axis=1)
        for key in ("rests", "charges", "closure_moves", "detours"):
            self.stats[key] = 0

    def __call__(self, env, observation=None, info=None) -> int:
        key = (id(env), int(env.scenario_seed))
        if key != self._key:
            self._key = key
            self._setup(env)
        self.stats["decisions"] += 1
        truck = env.trucks[env.active_truck_id]
        if self.settings.replan != "none":
            self._reconcile(env, truck)
        feasible = [decision.feasible for decision in joint_action_feasibility(env)]
        nodes = self.remaining(env, truck)
        here = self.net.position[int(truck.current_node)]
        if not nodes and here == self.depot and feasible[self.depot_action]:
            return self.depot_action
        chain = self.chain(here, nodes)
        battery = float(truck.current_battery)
        charge_indices = [self.charge_offset + i for i in range(len(self.levels))]
        charge_ok = any(feasible[i] for i in charge_indices)
        queue_index = self.extra_index.get(ActionKind.QUEUE)
        navigation_ok = any(feasible[:self.depot_action + 1])

        if queue_index is not None and feasible[queue_index]:
            wait = self._observed_wait(env, truck)
            if wait <= self.queue_limit_hours or battery < self._energy(here, chain, to_station=True) - 1e-9:
                self.stats["queue_joined"] += 1
                return queue_index
            self.stats["queue_left"] += 1
            charge_ok = False
        if charge_ok:
            level = self.charge_level(battery, here, chain)
            if level is None and not navigation_ok:  # charge-only state (head of a queue): the smallest step up
                level = next((value for value in sorted(self.levels) if value * self.net.capacity > battery + 1.0), None)
            if level is not None:
                index = self.charge_offset + self.levels.index(level)
                if feasible[index]:
                    self.stats["charges"] += 1
                    return index
                fallback = [i for i in charge_indices if feasible[i]]
                if fallback and not navigation_ok:
                    self.stats["charges"] += 1
                    return fallback[-1]
        if chain:
            step = chain[0]
            full = here in self._stations and battery >= max(self.levels) * self.net.capacity - 1.0
            if not full and not self.safe(here, battery, step):
                # Arriving there would leave no station within reach (legs between stations add up): detour now.
                detour = self.detour(here, battery, chain)
                if detour is not None:
                    step = detour
                    self.stats["detours"] += 1
            hos = getattr(env, "hos", None)
            clock = hos.clock(int(truck.truck_id)) if hos is not None else None
            rest = self._rest(clock, float(self.net.hours[here, step]))
            if rest is not None:
                index = self.extra_index.get(rest)
                if index is not None and feasible[index]:
                    self.stats["rests"] += 1
                    return index
            index = self._action_index(env, ("go", step))
            if index is not None and feasible[index]:
                self.stats["closure_moves"] += 1
                return index
        return self._fallback(env, truck, nodes)
