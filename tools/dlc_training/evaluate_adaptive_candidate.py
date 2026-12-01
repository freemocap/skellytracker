"""Expose the best new candidate even when the controller retains its parent."""
import argparse
import json
from pathlib import Path
from evaluate_fixed_checkpoint import evaluate
from evaluate_bootstrap_round import promote_model
from project_store import atomic_json


def main(root,stage):
    run=stage/'training';trained=json.loads((run/'training-report.json').read_text())
    previous=json.loads((stage/'evaluation/evaluation-report.json').read_text())
    candidate=min(trained['history'],key=lambda row:row['mean_pixels']);epoch=candidate['epoch']
    folder=Path(json.loads((run/'run-plan.json').read_text())['pose_path']).parent
    choices=[folder/f'snapshot-{epoch:03d}.pt',folder/f'snapshot-best-{epoch:03d}.pt']
    available=[p for p in choices if p.exists()]
    if len(available)!=1:raise ValueError('Best new candidate checkpoint is unavailable')
    output=stage/'candidate-evaluation'
    result=evaluate(run,available[0],root/'datasets/training-inputs-v001',output,root/'working/challenge-inputs-v001')
    if abs(result['unfiltered']['mean_pixels']-candidate['mean_pixels'])>1e-8:raise ValueError('Candidate evaluation changed')
    result.update(status='completed',round=previous['round'],epoch=epoch,checkpoint=str(available[0]),
                  promote=bool(promote_model(result,previous['previous_mean_pixels'],.05)),
                  checkpoint_role='Best newly trained candidate; parent retention remains a separate decision',
                  previous_mean_pixels=previous['previous_mean_pixels'],stop_reason=trained['stop_reason'])
    atomic_json(output/'evaluation-report.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--stage',type=Path,required=True)
    a=p.parse_args();main(a.project,a.stage)
