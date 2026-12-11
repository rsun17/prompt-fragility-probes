"""Freeze the already searched baseline-class winners before test evaluation."""
import time
import numpy as np
import analyze as a

def run():
    assert not (a.OUT/'results.json').exists()
    a.write(a.OUT/'BASELINE_TRANSPARENCY_PLAN.json',{
        'timing':'After initial predictor freeze, before this diagnostic test evaluation',
        'purpose':'Expose performance of each already-searched baseline class, even when validation selects the mean',
        'selection':'Lowest recorded validation loss within each existing class; no new grid or test selection',
        'extra_fixed_reference':'For current correctness, training readable-response accuracy, zero on invalid outputs',
        'primary_comparison':'Unchanged frozen baseline versus augmented predictor',
        'interpretation':'A favorable comparison to the selected mean alone cannot establish superiority to answer-text or confidence methods',
        'script_sha256':a.file_digest(__file__)})
    rows=a.inputs();targets=a.development_targets(rows)
    features=a._Features(rows,a.MAIN,list(a.LAYERS))
    train=[r for r in rows if r['split']=='train'];valid=[r for r in rows if r['split']=='validation'];test=[r for r in rows if r['split']=='test']
    selections=a.read_json(a.OUT/'selection.json');out={}
    for task in a.TASKS:
        out[task]={};y=targets['train'][task];vy=targets['validation'][task];binary=task==a.TASKS[0]
        for kind in ('mean','z_ridge','z_trees','answer_text_ridge'):
            winner=min((x for x in selections[task]['baseline_candidates'] if x['spec']['kind']==kind),key=lambda x:x['validation_mse'])
            model=a._fit(winner['spec'],train,y,train,features,3,[],task)
            a.close(np.mean((a.adjusted(model(valid),valid,binary)-vy)**2),winner['validation_mse'])
            out[task][kind]={**winner,'predictions':a.adjusted(model(test),test,binary).tolist()}
        if binary:
            rate=float(y[np.array([r['readable'] for r in train])].mean())
            out[task]['readable_training_prior']={'spec':{'kind':'readable_training_prior','rate':rate},
                'validation_mse':float(np.mean((a.adjusted(np.full(len(valid),rate),valid,True)-vy)**2)),
                'predictions':a.adjusted(np.full(len(test),rate),test,True).tolist()}
    a.write(a.OUT/'baseline_class_predictions.json',out)
    a.write(a.OUT/'BASELINE_TRANSPARENCY_FREEZE.json',{'predictions_sha256':a.file_digest(a.OUT/'baseline_class_predictions.json'),
        'main_fit_receipt_sha256':a.file_digest(a.OUT/'FIT_RECEIPT.json'),'diagnostic_test_evaluation_not_yet_run':True})

if __name__=='__main__':
    with a.BudgetSession(a.lib.LEDGER,'analysis',300,'offline-diagnostics: baseline transparency before evaluation'),a.threadpool_limits(limits=1):
        run()
    a.write(a.OUT/'BUDGET_baseline_transparency.json',a.summary(a.lib.LEDGER))
