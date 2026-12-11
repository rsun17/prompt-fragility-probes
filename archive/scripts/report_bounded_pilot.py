"""English report for the bounded-explanation development run; no inference."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np

from prompt_fragility.io import read_json,read_jsonl,write_json,file_digest
from run_bounded_pilot import inputs,old_hashes,BASELINE


def report(root):
    spec,config,records,rows=inputs(root)
    if len(rows)!=20: raise ValueError('Twenty completed originals are required')
    old_unchanged=old_hashes()==spec['old_result_hashes']
    if not old_unchanged: raise ValueError('A preserved previous-run file changed')
    annotations=read_json(root/'format_annotations.json')['annotations']
    if len(annotations)!=20: raise ValueError('Twenty format annotations are required')
    previous=read_jsonl(BASELINE/'explanation_512'/'responses.jsonl')
    old_summary=read_json(BASELINE/'summary.json')['metrics']['explanation_512']
    pairs=[]
    for i,(row,ann,before) in enumerate(zip(rows,annotations,previous),1):
        assert ann['record_id']==row['record_id']==before['record_id']
        assert ann['response_digest']==row['response_digest']
        labels=re.findall(r'(?m)^Answer: (YES|NO)\s*$',row['response'])
        label=labels[0] if len(labels)==1 else None
        explanation=re.sub(r'(?m)^Answer: (YES|NO)\s*$','',row['response']).strip()
        pairs.append({'case':i,'source_id':row['source_id'],'gold':row['gold'],
            'answer':row['answer'],'correct':row['correct'],'error_type':row['error_type'],
            'truncated':row['truncated'],'instruction_compliant':ann['instruction_compliant'],
            'explanation_sentences':ann['explanation_sentences'],'explanation_words':len(explanation.split()),
            'markdown_present':ann['markdown_present'],'answer_on_final_line':ann['answer_on_final_nonempty_line'],
            'diagnostic_label_anywhere':label,'diagnostic_content_correct':label==row['gold'],
            'output_tokens':row['output_tokens'],'generation_s':row['elapsed_s'],
            'previous_explanation_correct':before['correct'],'previous_explanation_tokens':before['output_tokens'],
            'previous_explanation_generation_s':before['elapsed_s']})
    valid=sum(r['answer'] is not None for r in rows)
    correct=sum(r['correct'] for r in rows)
    compliant=sum(p['instruction_compliant'] for p in pairs)
    generation=sum(r['elapsed_s'] for r in rows)
    feature=sum(r['feature_costs'][k] for r in rows for k in ('prompt_s','answer_s'))
    common=sum(r['feature_costs'][k] for r in rows for k in ('confidence_s','overhead_s'))
    labels_ok=all(any(r['correct'] and r['gold']==label for r in rows) for label in ('YES','NO'))
    checks=read_json(root/'direct_forward_checks.json')
    sessions=[read_json(p) for p in root.glob('session_from_*.json')]
    result={'status':'completed_development_revision','independent_structures':20,'new_generations':20,
        'valid_final_answers':valid,'strict_correct':correct,'valid_wrong':sum(r['answer'] is not None and not r['correct'] for r in rows),
        'truncated':sum(r['truncated'] for r in rows),'other_format_failures':sum(r['answer'] is None and not r['truncated'] for r in rows),
        'instruction_compliant':compliant,'markdown_free':sum(not p['markdown_present'] for p in pairs),
        'one_to_three_explanation_sentences':sum(1<=p['explanation_sentences']<=3 for p in pairs),
        'more_than_three_explanation_sentences':sum(p['explanation_sentences']>3 for p in pairs),
        'missing_explanation':sum(p['explanation_sentences']==0 for p in pairs),
        'explanation_sentence_counts':[p['explanation_sentences'] for p in pairs],
        'diagnostic_label_counts':{label:sum(p['diagnostic_label_anywhere']==label for p in pairs) for label in ('YES','NO')},
        'diagnostic_content_correct':sum(p['diagnostic_content_correct'] for p in pairs),
        'diagnostic_correct_by_gold':{label:{'correct':sum(p['diagnostic_content_correct'] for p in pairs if p['gold']==label),
            'total':sum(p['gold']==label for p in pairs)} for label in ('YES','NO')},
        'diagnostic_scope':'Unambiguous Answer label read anywhere for diagnosis only; parser, eligibility and feature positions are unchanged.',
        'generation_mean_s':generation/20,'generation_total_s':generation,'feature_total_s':feature,
        'common_processing_total_s':common,'all_measured_inference_s':generation+feature+common,
        'seconds_per_eligible_original':(generation+feature+common)/correct if correct else None,
        'output_tokens_total':sum(r['output_tokens'] for r in rows),'output_tokens_mean':float(np.mean([r['output_tokens'] for r in rows])),
        'output_tokens_max':max(r['output_tokens'] for r in rows),
        'session_wall_s':sum(s['invocation_wall_s'] for s in sessions),
        'gate_pass':valid>=18 and compliant>=18 and correct>=10 and labels_ok,
        'direct_forward_checks':{'no_discrepancies':checks['passed'],'valid_records_checked':checks['valid_records_checked'],
            'labels_verified':checks['labels_verified'],'scope':'The parsed records are valid wrong NO answers. No correct source or valid YES response was obtained.'},
        'old_files_preserved':old_unchanged,'old_files_checked':len(spec['old_result_hashes']),
        'confirmation_responses':0,'rewrite_responses':0,'extra_repeat_generations':0,'uploads':0,
        'next_decision':'Reject this response-protocol candidate; do not start confirmation or main.',
        'responses_sha256':file_digest(root/'responses.jsonl')}
    write_json(root/'summary.json',result)
    with (root/'case_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    text=['# Bounded-explanation pilot results','',
        'Ruihan Sun | November 14, 2026 (America/Chicago)','',
        '**Decision: this candidate does not pass development. Do not advance to the unused 80 cases or main.**','',
        'The author-approved rerun completed all 20 originals on the same development structures. The new instruction requests at most three short explanatory sentences, no Markdown, and a separate final Answer: YES or Answer: NO line. The output ceiling remains 512 tokens. Earlier runs are preserved.','',
        '## Results','',
        '| Measurement | Earlier explanation / 512 | Bounded explanation / 512 |','|---|---:|---:|',
        f"| Valid final answers | {old_summary['complete_valid']}/20 | {valid}/20 |",
        f"| Parser-valid and solver-correct | {old_summary['strict_correct']}/20 | {correct}/20 |",
        f"| Truncations | {old_summary['truncated']}/20 | {result['truncated']}/20 |",
        f"| Other format failures | {old_summary['format_invalid_not_truncated']}/20 | {result['other_format_failures']}/20 |",
        f"| Mean output tokens | {old_summary['output_tokens_mean']:.1f} | {result['output_tokens_mean']:.1f} |",
        f"| Mean generation time | {old_summary['generation_mean_s']:.3f} s | {result['generation_mean_s']:.3f} s |",'',
        'This comparison reuses adaptively inspected development cases and was not concurrently randomized. It is descriptive, not evidence of generalization or an H1/H2 result. Invalid formatting is not equivalent to a demonstrated logical error.','',
        '## Instruction compliance and answer content','',
        f"- All {result['markdown_free']}/20 outputs avoid Markdown, and none is truncated.",
        '- Eighteen responses put `Answer: NO` before the explanation. They fail the unchanged final-line parser.',
        '- Cases 7 and 17 output only `Answer: NO`. Both are parser-valid but have no explanation, and both gold labels are YES.',
        f"- {result['one_to_three_explanation_sentences']}/20 contain one to three explanatory sentences; {result['more_than_three_explanation_sentences']}/20 exceed three; {result['missing_explanation']}/20 provide no explanation.",
        f"- Complete instruction compliance is {compliant}/20. Shorter responses alone do not satisfy the development gate.",
        '- Reading the unique Answer marker anywhere, solely as a diagnostic, yields NO in all twenty cases. This matches 14/20 labels, exactly the always-NO baseline, and gets 0/6 gold-YES cases correct. No outcome is retroactively reclassified as eligible.',
        '- The earlier explanation/512 arm had four valid correct YES answers and four valid correct NO answers. The current bounded candidate supplies no eligible originals under the declared evaluator.','',
        '## Next decision','',
        'Reject the bounded candidate. The fixed development gate requires at least 18 valid outputs, 18 instruction-compliant outputs, ten correct originals and correct cases for both gold labels. This run fails all four requirements.','',
        'A parser relaxation alone cannot repair the all-NO answer distribution. A larger token ceiling alone does not fix answer placement in responses that already terminate naturally. Do not continue changing prompts without first deciding the answer-readout contract.','',
        'Recommended design discussion: return to the earlier unconstrained-explanation prompt, the tested candidate that produced correct answers for both labels. Decide whether a fixed, conservative normalization of a single explicit Answer marker (for example, Markdown wrapping) is appropriate for the scientific target, with output-format compliance reported separately. If adopted, record this evaluation change before a new development run; do not apply it retrospectively to declare an old run successful. Then consider a separately declared 1024-token feasibility check on these development cases. Neither normalization nor a larger-ceiling run has been implemented or executed here.','',
        'The unused 80-case confirmation set must remain untouched until a usable protocol and readout are frozen and same-case repeat/resume checks pass. The present result does not establish that the overall research question is infeasible.','',
        '## Verification, costs and boundaries','',
        'Qwen/Qwen2.5-3B-Instruct at revision aa8e72537993ba99e69dfaafa59ed015b17504d1, matching tokenizer, FP16, greedy decoding, eager attention, batch size one and the same M5 Pro MPS environment were retained. CPU fallback and fast math were disabled. Inference used cached weights offline. The source data, seed, and gold labels are unchanged.','',
        'Twenty-one targeted regression tests passed. Production structural validation and the standalone checker agree on all 260 manifest records. This is technical validation, not a new author manual-review attestation.','',
        f"Separate full-forward checks found no discrepancy in the {checks['valid_records_checked']} parsed NO responses. Those responses are logically wrong; this check establishes extraction correctness, not task accuracy. There is no new valid YES answer, no correct source, and no selected-protocol repeatability result. Invalid outputs retain marked-missing confidence and fallback states.", '',
        f"Generation time totals {generation:.3f} seconds; prompt/answer feature replay totals {feature:.3f} seconds; common processing totals {common:.3f} seconds. The measured inference total is {generation+feature+common:.3f} seconds. Paired-stage session accounting is not reused: this single-arm run has {result['session_wall_s']:.3f} seconds of recorded session wall time, including model loading and warmup but excluding separate verification and pauses between sessions. Seconds per eligible original is undefined because no eligible original was obtained.", '',
        f"All {result['old_files_checked']} previously recorded files in the old Colab and MPS paired-run directories match their pre-run hashes. No old output, report, configuration or snapshot was overwritten. Twenty new generated responses were collected; warmup and non-generative forward checks are separate. No rewrite, confirmation or extra repeat generation was run. No file was uploaded.", '',
        '## Local artifacts','',
        '- `summary.json` and `case_results.csv`: aggregate and per-case results.',
        '- `responses.jsonl`, `features/`, `runtime.json`: raw responses, features and environment provenance.',
        '- `development_spec.json`, `REVISION.md`, `config.json`, `manifest.jsonl`: frozen revision and settings.',
        '- `format_annotations.json`: complete-output sentence, Markdown and answer-placement inspection.',
        '- `direct_forward_checks.json`, `checker_validation.json`, `implementation_validation.json`: technical verification.',
        '- `source_snapshot/`: local implementation snapshot. Later reproduction can use this snapshot from its own working directory with its src folder on PYTHONPATH.', '']
    (root/'REPORT.md').write_text('\n'.join(text))
    print({k:v for k,v in result.items() if k not in ('diagnostic_correct_by_gold','explanation_sentence_counts')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True,type=Path)
    report(parser.parse_args().run)
