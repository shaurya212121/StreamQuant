"""Forensic replay of the saved holdout. No candidate selection."""
import json
import numpy as np
import pandas as pd
from research_direction.full import original, F, prepare_bars, direction, study
from research_direction.freeze import ROOT, SYMS, load


def main():
    b = load()
    output, diagnostics = [], []
    folder = ROOT.parents[1] / 'ml_models/backtest_results'
    for ticker in SYMS:
        meta = json.loads((folder/f'{ticker}_backtest_metrics.json').read_text())
        saved = pd.read_csv(folder/f'{ticker}_equity_curve.csv', parse_dates=['date'])
        start = b.index.get_loc(meta['train_period_start']) - 49
        stop = b.index.get_loc(meta['test_period_end']) + 2
        bars = b.xs(ticker,axis=1,level=1).iloc[start:stop]
        rows = direction.labeled(prepare_bars(bars.copy()))
        k = int(.70*len(rows))
        train, test = rows.iloc[:k], rows.iloc[k:].reset_index(drop=True)
        assert k == meta['train_days'] and test.date.equals(saved.date)
        model, trace = original(train)
        p = model.predict_proba(test[F])[:,1]
        pred = model.predict(test[F])
        np.testing.assert_array_equal(study.classify(p),pred)
        output.append(test.assign(ticker=ticker,prob=p,pred=pred,saved=saved.prediction,
                                  saved_close=saved.close))
        stats = dict(ticker=ticker,matched=int((pred==saved.prediction).sum()),
                     n=len(test),train_n=k,train_up=float(train.price_went_up.mean()),
                     min_p=float(p.min()),max_p=float(p.max()),distinct=len(np.unique(p)),
                     downs=int((pred==0).sum()),selected=trace['rounds'],
                     max_close_difference=float((test.close-saved.close).abs().max()),
                     changed_reconstructed_labels=int((test.price_went_up.iloc[:-1] !=
                         (saved.close.shift(-1)>saved.close).iloc[:-1]).sum()))
        print(stats)
        diagnostics.append(dict(**stats,**trace,feature_std=test[F].std().to_dict()))
    pd.concat(output).to_csv(ROOT/'reconstruction.csv',index=False)
    (ROOT/'reconstruction.json').write_text(json.dumps(diagnostics,indent=2))


if __name__ == '__main__':
    main()
