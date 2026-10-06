"""Behavior accounting, matched comparisons, and independent replication units."""
from dataclasses import replace
import unittest

from Source.Environment.Action import Action
from Source.Environment.PacmanEnvironment import PacmanEnvironment
from Source.Evaluation.BaselineEvaluation import buildEpisodeSuite, runEpisode
from Source.Evaluation.BehaviorMetrics import BehaviorMetrics
from Source.Evaluation.ReplicationAnalysis import comparePolicies,summarizeReplications
from Source.Policies.LearnedGhostPolicy import LearnedGhostPolicy


class TestGhostReplication(unittest.TestCase):
    def testAuditDoesNotChangeEpisode(self):
        case=buildEpisodeSuite(2,42)[1]
        normal=runEpisode(case,"random",300)
        audited=runEpisode(case,"random",300,recordBehavior=True)
        metrics=audited.pop("behavior")
        self.assertEqual(normal,audited)
        self.assertGreater(metrics['traveledPixels'],0)
        self.assertLessEqual(metrics['traveledPixels'],300*100/30)

    def testMidCorridorStayMovesAndNodeStayWaits(self):
        env=PacmanEnvironment()
        observation=env.reset(42)[0]['pacman']
        pacman=replace(observation.state.agents[0],position=(8.0,0.0),node=(0.0,0.0),target=(16.0,0.0),direction=Action.RIGHT,decisionReady=False)
        observation=replace(observation,state=replace(observation.state,agents=(pacman,*observation.state.agents[1:])))
        metrics=BehaviorMetrics()
        metrics.recordAction(observation,Action.STAY,3)
        self.assertEqual(metrics.traveledPixels,3)
        self.assertEqual(metrics.stationarySteps,0)
        pacman=replace(pacman,decisionReady=True,node=(8.0,0.0),target=(8.0,0.0))
        metrics.recordAction(replace(observation,state=replace(observation.state,agents=(pacman,*observation.state.agents[1:]))),Action.STAY,3)
        self.assertEqual(metrics.stationarySteps,1)
        self.assertEqual(metrics.traveledPixels,3)
        env.close()

    def testArrivalCountsOnlyActualTravelNotRespawnOrPortalJump(self):
        env=PacmanEnvironment()
        observation=env.reset(42)[0]['pacman']
        pacman=replace(observation.state.agents[0],position=(2.0,0.0),node=(16.0,0.0),target=(0.0,0.0),direction=Action.LEFT,decisionReady=False)
        observation=replace(observation,state=replace(observation.state,agents=(pacman,*observation.state.agents[1:])))
        metrics=BehaviorMetrics()
        metrics.recordAction(observation,Action.LEFT,3)
        self.assertEqual(metrics.traveledPixels,2)
        self.assertEqual(metrics.reversals,0)
        metrics.recordAction(observation,Action.RIGHT,3)
        self.assertEqual(metrics.reversals,1)
        self.assertEqual(metrics.traveledPixels,5)
        env.close()

    def testMatchedComparisonAndConditionalCaptureFreeSubset(self):
        suite=buildEpisodeSuite(2,42)
        initial=[runEpisode(case,'untrained',300,LearnedGhostPolicy(case['ghostSeed']),True) for case in suite]
        comparison=comparePolicies(initial,initial)
        self.assertEqual(comparison['pairedMeanTeamScoreGainSeconds'],0)
        self.assertEqual(comparison['descriptiveEpisodeBootstrap95'],[0,0])
        changed=[dict(row) for row in initial]
        changed[0]['ghostSeed']+=1
        with self.assertRaises(ValueError): comparePolicies(initial,changed)
        with self.assertRaises(ValueError): comparePolicies(initial,[initial[0],initial[0]])

    def testTrainingSeedsAreUnitsNotEpisodeCount(self):
        result=summarizeReplications({'a':{'pairedMeanTeamScoreGainSeconds':0.2},'b':{'pairedMeanTeamScoreGainSeconds':-0.1}})
        self.assertEqual(result['trainingSeeds'],2)
        self.assertEqual(result['positiveGainSeeds'],1)
        self.assertAlmostEqual(result['meanSeedGainSeconds'],0.05)
        self.assertGreater(result['standardDeviationAcrossSeeds'],0)
