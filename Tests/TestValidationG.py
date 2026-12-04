from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from Pivot.ValidationG.Common import cases, play
from Pivot.ValidationG.GhostTeam import ValidationGhostTeam
from Pivot.ValidationG.PracticePacman import CALIBRATION, PRACTICE, CalibrationPacman, PracticePacman
from Pivot.ValidationG.Validate import checkApproval


class TestValidationG(TestCase):
    def testOnePracticeAndCalibrationGameCompleteWithLegalActions(self):
        parameters = (2, 3, 30, 2, 0, 0)
        plan = cases(649000000, 1, PRACTICE)
        for actor, style in ((PracticePacman, PRACTICE[0]), (CalibrationPacman, CALIBRATION[1])):
            row = play(plan[0], actor(style, 17), ValidationGhostTeam(parameters))
            self.assertIn(row['outcome'], ('escaped', 'lives_exhausted', 'timeout'))

    def testValidationStopsWhenApprovalIsMissing(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(PermissionError):
                checkApproval(root, root/'Approved.json')
