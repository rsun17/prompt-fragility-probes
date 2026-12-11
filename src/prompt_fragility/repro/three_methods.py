"""Frozen exploratory three-response evaluation functions."""
from collections import Counter
from itertools import combinations
import numpy as np
FAMILIES = ("original", "reorder", "rename", "template")

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def interval(values, ix):
    values = np.asarray(values, dtype=float)
    return {'mean': float(values.mean()),
            'interval_95': np.quantile(values[ix].mean(axis=1), [.025, .975]).tolist()}


def measure(rows, ids, policy, n_per_family):
    result = []
    for sid in ids:
        rr = [r for r in rows if r['source_id'] == sid]
        assert Counter(r['family'] for r in rr) == {f:n_per_family for f in FAMILIES}
        assert all(r['role'] == 'measurement' for r in rr)
        acc = {f: np.mean([r['readouts'][policy]['correct'] for r in rr if r['family'] == f]) for f in FAMILIES}
        result.append(acc['original'] - np.mean([acc[f] for f in FAMILIES[1:]]))
    return np.asarray(result)


def compare(scores, y, ix):
    losses = {}; output = {}; gains = {}
    for method in ('single_primary', 'mean_of_three'):
        pred = {name: x[0] if method == 'single_primary' else x.mean(axis=0) for name,x in scores.items()}
        losses[method] = {name: (x-y)**2 for name,x in pred.items()}
        g = losses[method]['baseline'] - losses[method]['augmented']
        gains[method] = g
        output[method] = {
            'baseline_mse': float(losses[method]['baseline'].mean()),
            'augmented_mse': float(losses[method]['augmented'].mean()),
            'baseline_rmse_pp': float(100*np.sqrt(losses[method]['baseline'].mean())),
            'augmented_rmse_pp': float(100*np.sqrt(losses[method]['augmented'].mean())),
            'paired_gain': interval(g, ix), 'per_group_gain': g.tolist(),
            'positive_gain_groups': int((g>0).sum()), 'negative_gain_groups': int((g<0).sum())}
    benefit = {name: interval(losses['single_primary'][name]-losses['mean_of_three'][name],ix)
               for name in scores}
    interaction = gains['mean_of_three'] - gains['single_primary']
    close(interaction, (losses['single_primary']['augmented']-losses['mean_of_three']['augmented']) -
          (losses['single_primary']['baseline']-losses['mean_of_three']['baseline']))
    round_gains = (scores['baseline']-y)**2-(scores['augmented']-y)**2
    variances = {name: x.var(axis=0) for name,x in scores.items()}
    # Squared-error averaging identity: a generic variance reduction, not proof of extra information.
    close(gains['mean_of_three'], round_gains.mean(axis=0)+variances['augmented']-variances['baseline'])
    output.update(averaging_benefit_by_method=benefit,
        extra_benefit_from_averaging=interval(interaction,ix),
        gain_by_individual_response=[interval(g,ix) for g in round_gains],
        mean_loss_over_three_single_responses={name:float(np.mean((x-y)**2)) for name,x in scores.items()},
        squared_error_averaging_identity={
            'passed':True, 'mean_single_response_gain':float(round_gains.mean()),
            'baseline_prediction_variance':float(variances['baseline'].mean()),
            'augmented_prediction_variance':float(variances['augmented'].mean()),
            'variance_reduction_difference':float((variances['augmented']-variances['baseline']).mean())})
    return output


def influence(gains, ids):
    g = np.asarray(gains); n=len(g)
    loo = [{'excluded':[ids[i]], 'remaining_mean_gain':float((g.sum()-g[i])/(n-1))} for i in range(n)]
    pairs = [{'excluded':[ids[i],ids[j]], 'remaining_mean_gain':float((g.sum()-g[i]-g[j])/(n-2))}
             for i,j in combinations(range(n),2)]
    positive = [int(i) for i in np.argsort(g)[::-1] if g[i]>0]
    largest = []
    for k in (1,2):
        chosen = positive[:k]
        largest.append({'count':len(chosen), 'excluded':[ids[i] for i in chosen],
            'removed_sum_gain':float(g[chosen].sum()),
            'remaining_mean_gain':float((g.sum()-g[chosen].sum())/(n-len(chosen)))})
    return {'diagnostic_only_no_actual_exclusions':True, 'all_groups_mean_gain':float(g.mean()),
        'leave_one_out_range':[min(x['remaining_mean_gain'] for x in loo),max(x['remaining_mean_gain'] for x in loo)],
        'leave_two_out_range':[min(x['remaining_mean_gain'] for x in pairs),max(x['remaining_mean_gain'] for x in pairs)],
        'leave_one_out_positive':sum(x['remaining_mean_gain']>0 for x in loo),
        'leave_two_out_positive':sum(x['remaining_mean_gain']>0 for x in pairs),
        'positive_group_count':int((g>0).sum()), 'negative_group_count':int((g<0).sum()),
        'remove_largest_positive_contributors':largest, 'leave_one_out':loo, 'leave_two_out':pairs}

