"""Post-run prompt/first-token diagnostic; no generation or relabeling."""
import argparse
from pathlib import Path
import time

import torch

from prompt_fragility.inference import _HFBackend
from prompt_fragility.io import write_json
from prompt_fragility.paired_pilot import inputs, completed_prefix


def check(root):
    root=Path(root)
    spec,configs,records,rows=inputs(root)
    if completed_prefix(spec['schedule'],rows)!=40:
        raise ValueError('Run this diagnostic only after all 40 planned generations')
    started=time.perf_counter()
    arm='answer_only_128'
    engine=_HFBackend(configs[arm])
    evidence=[]
    with torch.inference_mode():
        for row in rows[arm]:
            encoded=engine._inputs(row['prompt'])
            output=engine.model(**encoded,use_cache=False,return_dict=True)
            logits=output.logits[0,-1].float()
            top=int(logits.argmax().item())
            evidence.append({'record_id':row['record_id'],
                'input_tokens_match':encoded['input_ids'].shape[1]==row['input_tokens'],
                'saved_first_token':row['generated_token_ids'][0],
                'direct_first_token':top,'direct_token_text':engine._decode([top]),
                'match':top==row['generated_token_ids'][0],
                'all_logits_finite':bool(torch.isfinite(logits).all().item())})
    result={'passed':all(x['match'] and x['input_tokens_match'] and x['all_logits_finite'] for x in evidence),
        'checks':evidence,'wall_s':time.perf_counter()-started,'new_generations':0,
        'scope':'Standalone full prompt forward on MPS without KV cache; does not relax the parser, create eligibility or establish cross-device equivalence.'}
    write_json(root/'first_token_diagnostic.json',result)
    print({'passed':result['passed'],'records':len(evidence),'wall_s':result['wall_s']})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    check(parser.parse_args().run)
