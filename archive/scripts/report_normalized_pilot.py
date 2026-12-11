"""Plain-English report of the twenty-question explanation/1024 check."""
import argparse
import csv
from pathlib import Path

from prompt_fragility import inference
from prompt_fragility.io import read_json, read_jsonl, write_json, file_digest
from run_normalized_pilot import inputs, old_hashes, BASELINE


def counts(rows, policy):
    scored = [inference.dual_readouts(r['response'], r['truncated'], r['gold'])[policy] for r in rows]
    return {
        'readable': sum(r['answer'] is not None for r in scored),
        'correct': sum(r['correct'] for r in scored),
        'readable_but_wrong': sum(r['error_type'] == 'semantic' for r in scored),
        'truncated': sum(r['error_type'] == 'truncated' for r in scored),
        'other_unreadable': sum(r['answer'] is None and r['error_type'] != 'truncated' for r in scored),
        'labels': {label: sum(r['answer'] == label for r in scored) for label in ('YES', 'NO')},
        'correct_by_gold': {label: {
            'correct': sum(s['correct'] for r, s in zip(rows, scored) if r['gold'] == label),
            'total': sum(r['gold'] == label for r in rows)} for label in ('YES', 'NO')},
    }


def report(root):
    spec, config, records, rows = inputs(root)
    if len(rows) != 20:
        raise ValueError('Twenty completed original responses are required')
    if old_hashes() != spec['old_result_hashes']:
        raise ValueError('A preserved old result changed')
    checks = read_json(root / 'direct_forward_checks.json')
    previous = read_jsonl(BASELINE / 'explanation_512' / 'responses.jsonl')
    strict, normalized = (counts(rows, p) for p in inference.POLICIES)
    old_strict, old_normalized = (counts(previous, p) for p in inference.POLICIES)
    requirements = {
        'at_least_18_readable': normalized['readable'] >= 18,
        'at_least_10_correct': normalized['correct'] >= 10,
        'correct_cases_for_both_labels': all(normalized['correct_by_gold'][x]['correct'] > 0 for x in ('YES', 'NO')),
        'answer_measurements_checked_for_both_labels': checks['passed'] and set(checks['labels_verified']) == {'YES', 'NO'},
        'all_readable_answers_checked': checks['valid_records_checked'] == normalized['readable'],
    }
    passed = all(requirements.values())
    generation = sum(r['elapsed_s'] for r in rows)
    features = sum(r['feature_costs'][k] for r in rows for k in ('prompt_s', 'answer_s'))
    processing = sum(r['feature_costs'][k] for r in rows for k in ('confidence_s', 'overhead_s'))
    sessions = [read_json(p) for p in root.glob('session_from_*.json')]
    paired = []
    for i, (row, old) in enumerate(zip(rows, previous), 1):
        if row['record_id'] != old['record_id'] or row['prompt'] != old['prompt']:
            raise ValueError('The twenty questions or their order changed')
        a, b = (row['readouts'][p] for p in inference.POLICIES)
        paired.append({'case': i, 'source_id': row['source_id'], 'gold': row['gold'],
            'strict_answer': a['answer'], 'strict_correct': a['correct'], 'strict_error': a['error_type'],
            'normalized_answer': b['answer'], 'normalized_correct': b['correct'], 'normalized_error': b['error_type'],
            'truncated': row['truncated'], 'output_tokens': row['output_tokens'], 'generation_s': row['elapsed_s'],
            'old_512_strict_correct': old['correct'],
            'old_512_normalized_correct_later_reanalysis': inference.dual_readouts(old['response'], old['truncated'], old['gold'])[inference.NORMALIZED]['correct'],
            'old_512_truncated': old['truncated'],
            'old_generated_tokens_are_prefix': row['generated_token_ids'][:len(old['generated_token_ids'])] == old['generated_token_ids'],
            'strict_and_normalized_disagree': a['answer'] != b['answer']})
    result = {
        'status': 'twenty_question_development_complete', 'date': spec['date'],
        'independent_structures': 20, 'new_experimental_generations': 20,
        'strict': strict, 'normalized': normalized,
        'previous_512_strict': old_strict,
        'previous_512_normalized_later_reanalysis': old_normalized,
        'old_reanalysis_scope': 'New reading rules applied later to saved text only. Original files, scores and features remain unchanged. Not a new generation or a newly selected successful old protocol.',
        'requirements': requirements, 'development_pass': passed,
        'generation_total_s': generation, 'generation_mean_s': generation / 20,
        'feature_total_s': features, 'common_processing_total_s': processing,
        'all_measured_inference_s': generation + features + processing,
        'seconds_per_correct_original': (generation + features + processing) / normalized['correct'] if normalized['correct'] else None,
        'session_wall_s': sum(s['invocation_wall_s'] for s in sessions),
        'model_load_s': sum(s['model_load_s'] for s in sessions),
        'output_tokens_total': sum(r['output_tokens'] for r in rows),
        'output_tokens_mean': sum(r['output_tokens'] for r in rows) / 20,
        'strict_normalized_disagreement_cases': [p['case'] for p in paired if p['strict_and_normalized_disagree']],
        'prefix_match_cases': sum(p['old_generated_tokens_are_prefix'] for p in paired),
        'verification': {k:v for k,v in checks.items() if k != 'checks'},
        'same_case_repeatability': 'not tested; no extra experimental generations authorized',
        'old_files_preserved': True, 'old_files_checked': len(spec['old_result_hashes']),
        'confirmation_responses': 0, 'rewrite_responses': 0, 'extra_repeat_generations': 0, 'uploads': 0,
        'responses_sha256': file_digest(root / 'responses.jsonl'),
        'next_decision': ('The twenty-question check passes. Review the result, then decide on repeatability checks before any unused questions.' if passed else
                          'The twenty-question check fails at least one requirement. Keep the unused eighty questions untouched; review the remaining errors before choosing a new direction.'),
    }
    write_json(root / 'summary.json', result)
    with (root / 'case_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    lines = ['# Twenty-question explanation check with a longer answer limit', '',
        'Ruihan Sun | November 20, 2026 (America/Chicago)', '',
        result['next_decision'], '',
        'The same twenty questions were run locally on the M5 Pro with the original explanation instruction. The output limit increased from 512 to 1024 tokens. A token is a piece of text, often part of a word. No new question or rewritten question was answered.', '',
        'The new standardized reader accepts one clear Answer: YES/NO field with limited spacing or bold formatting differences, even when explanation follows it. It rejects bare labels, multiple answers, quoted or code-block answers and responses cut off at the length limit. The strict reader keeps the previous final-line rule. Rules were recorded before this run.', '',
        '## What happened', '',
        '| Measurement | Strict reading | Standardized reading |', '|---|---:|---:|',
        f"| Readable answers | {strict['readable']}/20 | {normalized['readable']}/20 |",
        f"| Readable and correct | {strict['correct']}/20 | {normalized['correct']}/20 |",
        f"| Readable but wrong | {strict['readable_but_wrong']}/20 | {normalized['readable_but_wrong']}/20 |",
        f"| Cut off at the length limit | {strict['truncated']}/20 | {normalized['truncated']}/20 |",
        f"| Other unreadable answers | {strict['other_unreadable']}/20 | {normalized['other_unreadable']}/20 |", '',
        'Unreadable does not necessarily mean logically wrong: it means that the declared rules cannot assign a usable answer. Correct counts always use all twenty questions as the denominator.', '',
        f"Of the six questions whose correct answer is YES, standardized reading gives {normalized['correct_by_gold']['YES']['correct']}/6 correct. Of the fourteen NO questions, it gives {normalized['correct_by_gold']['NO']['correct']}/14 correct. Always answering NO would match 14/20 labels without solving the questions; report both label groups rather than relying only on the total.", '',
        '## What changed compared with the older 512-token run', '',
        '| Measurement | Older 512, strict | Older 512, later standardized reanalysis | New 1024, strict | New 1024, standardized |',
        '|---|---:|---:|---:|---:|',
        f"| Readable | {old_strict['readable']} | {old_normalized['readable']} | {strict['readable']} | {normalized['readable']} |",
        f"| Correct | {old_strict['correct']} | {old_normalized['correct']} | {strict['correct']} | {normalized['correct']} |",
        f"| Cut off | {old_strict['truncated']} | {old_normalized['truncated']} | {strict['truncated']} | {normalized['truncated']} |", '',
        'The later reanalysis is saved only here. It does not replace old scores or establish that the old run met its original requirements. These are repeatedly inspected development questions, so differences are descriptive and do not show how the approach will work on unseen questions.', '',
        f"In {result['prefix_match_cases']}/20 cases, the older generated text-piece sequence is an exact prefix of the new sequence. This is a check of the observed outputs, not a controlled repeated-run stability experiment.", '',
        '## Requirements and the next decision', '',
        '| Requirement | Result |', '|---|---|']
    names = {'at_least_18_readable': 'At least 18 readable answers', 'at_least_10_correct': 'At least 10 correct answers',
             'correct_cases_for_both_labels': 'At least one correct YES and one correct NO',
             'answer_measurements_checked_for_both_labels': 'Answer positions and measurements verified for YES and NO',
             'all_readable_answers_checked': 'Every readable answer checked'}
    lines += [f"| {names[k]} | {'Pass' if v else 'Fail'} |" for k,v in requirements.items()]
    lines += ['', result['next_decision'], '',
        'Even passing these requirements would only justify the next preparation step. It would not prove that internal model information predicts failures. No rewritten-question results, learned predictor comparisons or final research findings exist in this run. Repeated-answer stability still needs a separate check before the unused eighty questions.', '',
        '## Running time and checks', '',
        f"Generating the twenty answers took {generation:.1f} seconds ({generation/20:.1f} seconds per question on average). Collecting internal model measurements took another {features:.1f} seconds. Other measured processing took {processing:.1f} seconds. Their total was {generation+features+processing:.1f} seconds.", '',
        f"Recorded run sessions took {result['session_wall_s']:.1f} seconds, including model loading and short warmups. Separate verification, software testing and pauses between sessions are not included. Verification reuses saved answers and generates no new experimental answers. This local timing does not estimate cloud charges or guarantee full-study duration.", '',
        f"Independent calculations checked {checks['valid_records_checked']} readable answers; verified labels: {', '.join(checks['labels_verified']) or 'none'}. Checks compare the stored internal measurements and the location of the actual generated answer pieces. No discrepancy: {checks['passed']}. This checks measurement accuracy, not whether the model's reasoning is sound.", '',
        'The model remains Qwen/Qwen2.5-3B-Instruct at revision aa8e72537993ba99e69dfaafa59ed015b17504d1, with the same tokenizer, FP16 arithmetic, greedy decoding and one question at a time. Cached files were used offline. The new question file is byte-identical to the older explanation-run question file. The standalone checker agrees with all 260 stored original/rewritten question records; only the twenty originals were sent to the model. These checks are not a new human-review statement.', '',
        f"All {result['old_files_checked']} recorded files in the three older run directories are unchanged. No old response, score, report or configuration was overwritten. No file was uploaded. The unused eighty questions, rewritten questions and extra repeated answers were not run.", '',
        '## Per-question results', '',
        '| Question | Correct answer | Strict result | Standardized result | Cut off | Output tokens |', '|---|---|---|---|---|---:|']
    for p in paired:
        def readable(which):
            label = p[f'{which}_answer']
            return f"{label}, {'correct' if p[f'{which}_correct'] else 'wrong'}" if label else 'Unreadable'
        lines.append(f"| {p['case']} | {p['gold']} | {readable('strict')} | {readable('normalized')} | {'Yes' if p['truncated'] else 'No'} | {p['output_tokens']} |")
    lines += ['', 'Local files: `responses.jsonl` contains unchanged raw responses and both scores; `case_results.csv` gives per-question measurements; `summary.json` gives totals; `direct_forward_checks.json` records verification; `development_spec.json` and `source_snapshot/` preserve the rules and execution files used for this run.', '']
    (root / 'REPORT.md').write_text('\n'.join(lines))
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    report(parser.parse_args().run)
