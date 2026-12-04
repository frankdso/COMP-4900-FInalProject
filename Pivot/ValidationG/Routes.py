"""Route estimates for the independent validation policies."""

from functools import lru_cache
import heapq
from math import dist

from Game.constants import PORTAL
from Source.Environment.Action import ACTION_ORDER


@lru_cache(maxsize=48)
def graph(connections, agentId, keepHeading=False):
    portals = {edge.origin: edge.destination for edge in connections if edge.direction == PORTAL}
    links = {}
    for edge in connections:
        if edge.direction != PORTAL and agentId in edge.allowedAgents:
            links.setdefault(edge.origin, {})[edge.direction] = (
                portals.get(edge.destination, edge.destination), dist(edge.origin, edge.destination))
    backward = {}
    headings = ACTION_ORDER if keepHeading else (0,)
    for source, routes in links.items():
        for heading in headings:
            available = {k: v for k, v in routes.items() if k != -heading} or routes
            for direction, (target, length) in available.items():
                backward.setdefault((target, direction if keepHeading else 0), []).append(((source, heading), length))
    return links, backward, headings


@lru_cache(maxsize=1024)
def routeCosts(connections, agentId, goal, keepHeading=False):
    _, backward, headings = graph(connections, agentId, keepHeading)
    best = {(goal, heading): 0.0 for heading in headings}
    queue = [(0.0, node) for node in best]
    while queue:
        cost, node = heapq.heappop(queue)
        if best[node] != cost:
            continue
        for source, length in backward.get(node, ()):
            value = cost + length
            if value < best.get(source, float('inf')):
                best[source] = value
                heapq.heappush(queue, (value, source))
    return best


def pathToward(connections, start, goal):
    links, _, _ = graph(connections, 'pacman')
    costs = routeCosts(connections, 'pacman', goal)
    node = start
    path = [start]
    while node != goal:
        candidates = [(length + costs.get((dest, 0), float('inf')), dest)
                      for dest, length in links.get(node, {}).values() if dest not in path]
        if not candidates:
            break
        value, node = min(candidates)
        if value == float('inf'):
            break
        path.append(node)
    return path


def clearance(start, end, point):
    dx, dy = (b-a for a, b in zip(start, end))
    px, py = (p-a for a, p in zip(start, point))
    span = dx*dx + dy*dy
    fraction = max(0., min(1., (dx*px+dy*py)/span)) if span else 0.0
    return dist((px, py), (fraction*dx, fraction*dy))
