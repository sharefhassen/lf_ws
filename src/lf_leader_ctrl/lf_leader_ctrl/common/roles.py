"""
roles.py -- role assignment for leader-follower formations under robot failure (Phase 2).

ROS-free and unit-testable. A *body* is a physical robot (0 = the original leader,
i = robot_i); a *rank* is a role (0 = leader, 1..n = the rows of the formation table).
`ranks` is a list of bodies in rank order: ranks[0] is the leader body.

Policies
  succession  Abdul-Razaq & Marquez (IJARS 2024): when a role is vacated, every robot
              below it moves up one rank (cascade). The leader's successor is rank 1.
  hungarian   minimum-cost reassignment: a new leader (the alive body nearest to the
              failed leader, or the current leader if it is alive), then every other
              body to a station of the (n-1)-follower table so that the summed squared
              distance to the stations is minimal.
  none        no reassignment (baseline): children of a dead robot keep its dead pose.

Degraded robots (alive but impaired, e.g. actuator fault) are demoted to the last
ranks instead of being removed.
"""
import itertools
import math

from lf_leader_ctrl.common.formation import formation_table, nominal_poses

POLICIES = ("succession", "hungarian", "none")


def table_for(shape, n_followers, spacing, topology):
    return formation_table(shape, n_followers, spacing, spacing, topology) if n_followers > 0 else []


def succession(ranks, failed):
    """Remove `failed` bodies; everyone below a vacated rank moves up one place."""
    failed = set(failed)
    return [b for b in ranks if b not in failed]


def demote(ranks, degraded):
    """Move degraded bodies to the tail, keeping the relative order of the rest."""
    degraded = [b for b in ranks if b in set(degraded)]
    return [b for b in ranks if b not in degraded] + degraded


def _assign_min_cost(bodies, stations, poses):
    """bodies -> station ids minimising the summed squared distance (exact up to 8, greedy beyond)."""
    sids = sorted(stations)
    cost = {(b, s): (poses[b][0] - stations[s][0]) ** 2 + (poses[b][1] - stations[s][1]) ** 2
            for b in bodies for s in sids}
    if len(bodies) <= 8:
        best, best_c = None, float("inf")
        for perm in itertools.permutations(bodies):
            c = sum(cost[(b, s)] for b, s in zip(perm, sids))
            if c < best_c:
                best, best_c = perm, c
        return dict(zip(sids, best))
    out, free = {}, set(bodies)
    for s in sids:                                   # greedy fallback for large teams
        b = min(free, key=lambda b: cost[(b, s)])
        out[s] = b
        free.discard(b)
    return out


def hungarian(ranks, failed, poses, shape, spacing, topology, degraded=()):
    """Minimum-cost reassignment. poses: body -> (x, y, theta) of every body (failed included)."""
    failed = set(failed)
    alive = [b for b in ranks if b not in failed]
    if not alive:
        return []
    old_leader = ranks[0]
    if old_leader in failed:
        lx, ly = poses[old_leader][:2]
        cands = [b for b in alive if b not in set(degraded)] or alive
        leader = min(cands, key=lambda b: math.hypot(poses[b][0] - lx, poses[b][1] - ly))
    else:
        leader = old_leader
    healthy = [b for b in alive if b != leader and b not in set(degraded)]
    tail = [b for b in alive if b != leader and b in set(degraded)]
    table = table_for(shape, len(healthy) + len(tail), spacing, topology)
    nominal = nominal_poses(table, poses[leader])
    head_ids = [r["id"] for r in table][:len(healthy)]
    assign = _assign_min_cost(healthy, {s: nominal[s] for s in head_ids}, poses) if healthy else {}
    return [leader] + [assign[s] for s in head_ids] + tail


def reassign(policy, ranks, failed=(), degraded=(), poses=None, shape="v", spacing=0.8, topology="chain"):
    if policy == "none":
        return list(ranks)
    if policy == "succession":
        return demote(succession(ranks, failed), degraded)
    if policy == "hungarian":
        return hungarian(ranks, failed, poses, shape, spacing, topology, degraded)
    raise ValueError(f"unknown policy {policy!r} (expected one of {POLICIES})")


def roles_from_ranks(ranks, shape, spacing, topology):
    """-> leader body, {body: {"rank", "parent_body", "d", "L", "side"}} for the followers."""
    table = table_for(shape, len(ranks) - 1, spacing, topology)
    out = {}
    for row in table:
        b = ranks[row["id"]]
        out[b] = {"rank": row["id"], "parent_body": ranks[row["parent"]],
                  "d": row["d"], "L": row["L"], "side": row["side"]}
    return ranks[0], out
