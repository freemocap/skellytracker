import json
from pathlib import Path
import tempfile
import unittest
from screening_dashboard import state,RUNS


class ScreeningDashboardTests(unittest.TestCase):
    def test_registry_excludes_old_runs_and_does_not_extrapolate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            history=[{'epoch':1,'elapsed_seconds':30,'training_loss':1.,'metrics':{'unfiltered':{'mean_pixels':20}}},
                     {'epoch':20,'elapsed_seconds':700,'training_loss':.1,'metrics':{'unfiltered':{'mean_pixels':5}}}]
            for name in RUNS.values():
                (root/name).mkdir();(root/name/'progress.json').write_text(json.dumps({'status':'completed','history':history,
                    'epoch':20,'elapsed_seconds':1200,'stop_reason':'budget'}))
            (root/'screening-raw-dlc').mkdir();(root/'screening-raw-dlc/progress.json').write_text('{"elapsed_seconds":10}')
            (root/'old-best').mkdir();(root/'old-best/progress.json').write_text('not valid JSON; must never be read')
            result=state(root)
            self.assertEqual(len(result['runs']),2)
            for row in result['runs']:
                self.assertEqual(row['milestones']['5']['error'],20)
                self.assertEqual(row['milestones']['15']['error'],5)
                self.assertIsNone(row['milestones']['30'])


if __name__=='__main__':unittest.main()
