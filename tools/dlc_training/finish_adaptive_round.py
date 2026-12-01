"""Evaluate the adaptive run's selected checkpoint on references and fixed footage."""
import argparse
import json
from pathlib import Path
from evaluate_fixed_checkpoint import evaluate
from evaluate_bootstrap_round import promote_model
from project_store import atomic_json


def main(root,stage,round_number,previous_error):
    run=stage/'training';trained=json.loads((run/'training-report.json').read_text())
    output=stage/'evaluation';checkpoint=Path(trained['checkpoint'])
    result=evaluate(run,checkpoint,root/'datasets/training-inputs-v001',output,root/'working/challenge-inputs-v001')
    if abs(result['unfiltered']['mean_pixels']-trained['best_mean_pixels'])>1e-8:raise ValueError('Selected checkpoint evaluation changed')
    result.update(status='completed',round=round_number,epoch=trained['selected_epoch'],finished_training_epoch=trained['terminal_epoch'],
                  checkpoint=str(checkpoint),promote=bool(promote_model(result,previous_error,.05)),previous_mean_pixels=previous_error,
                  stop_reason=trained['stop_reason'],selection_margin_pixels=.05,
                  reference_semantics='Automatic geometry agreement; development data, not independent ground truth')
    atomic_json(output/'evaluation-report.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--round',type=int,required=True);p.add_argument('--previous-error',type=float,required=True);a=p.parse_args()
    main(a.project,a.stage,a.round,a.previous_error)
