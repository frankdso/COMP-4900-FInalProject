"""Independent greedy pursuit baseline; not the four classic personalities."""
import math
from Source.Environment.Action import Action, ACTION_ORDER
from Source.Environment.ObservationManager import AgentObservation


class PursuitGhostPolicy:
    def selectAction(self, observation: AgentObservation) -> Action:
        legalActions = [action for action, allowed in zip(ACTION_ORDER, observation.actionMask) if allowed]
        if not legalActions:
            raise ValueError("Observation has no legal action")
        if len(legalActions) == 1:
            return legalActions[0]
        ghost = next(agent for agent in observation.state.agents if agent.agentId == observation.agentId)
        target = observation.state.agents[0].position
        destinations = {Action(edge.direction): edge.destination for edge in observation.connections
                        if edge.origin == ghost.node and observation.agentId in edge.allowedAgents
                        and edge.direction in [int(action) for action in legalActions]}
        # Stable ties use canonical action order. Masks enforce house/reversal rules.
        return min(legalActions, key=lambda action: math.dist(destinations.get(action, ghost.position), target))
