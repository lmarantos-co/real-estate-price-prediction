# Property prediction with an untouched holdout and baseline comparison.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parents[1]

def load_data():
    df=pd.read_csv(ROOT/'data/properties.csv')
    assert len(df)==900 and df['property_id'].is_unique
    assert not df.isna().any().any() and (df['price_eur']>0).all()
    return df

def run():
    df=load_data()
    out=ROOT/'visualizations';out.mkdir(exist_ok=True)
    X=pd.get_dummies(df.drop(columns=['property_id','price_eur']),columns=['neighborhood'],dtype=int)
    y=df.price_eur
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
    baseline=DummyRegressor(strategy='mean').fit(X_train,y_train)
    baseline_mae=mean_absolute_error(y_test,baseline.predict(X_test))
    model=RandomForestRegressor(n_estimators=35,min_samples_leaf=3,random_state=42,n_jobs=1).fit(X_train,y_train)
    pred=model.predict(X_test)
    cv_mae=-cross_val_score(model,X_train,y_train,cv=3,scoring='neg_mean_absolute_error',n_jobs=1).mean()
    metrics={'records':len(df),'test_records':len(y_test),'baseline_mae_eur':float(baseline_mae),'model_mae_eur':float(mean_absolute_error(y_test,pred)),'model_rmse_eur':float(np.sqrt(mean_squared_error(y_test,pred))),'model_r2':float(r2_score(y_test,pred)),'train_cv_mae_eur':float(cv_mae)}
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(y_test,pred,alpha=.5,s=24)
    lim=(min(y_test.min(),pred.min()),max(y_test.max(),pred.max()))
    ax.plot(lim,lim,'k--',lw=1);ax.set(title='Out-of-sample price predictions',xlabel='Actual price (€)',ylabel='Predicted price (€)');fig.tight_layout();fig.savefig(out/'actual_vs_predicted.png',dpi=150);plt.close(fig)
    importance=pd.Series(model.feature_importances_,index=X.columns).sort_values().tail(10)
    fig,ax=plt.subplots(figsize=(7,5));importance.plot.barh(ax=ax);ax.set(title='Model feature importances',xlabel='Relative importance');fig.tight_layout();fig.savefig(out/'feature_importance.png',dpi=150);plt.close(fig)
    med=df.groupby('neighborhood')['price_eur'].median().sort_values()
    fig,ax=plt.subplots(figsize=(7,4));med.plot.barh(ax=ax);ax.set(title='Median listing price by neighborhood',xlabel='Synthetic EUR');fig.tight_layout();fig.savefig(out/'neighborhood_prices.png',dpi=150);plt.close(fig)
    report=f'''# Real Estate — Results

**Synthetic dataset:** {len(df):,} properties. Not real transactions.

- Holdout: {len(y_test)} records (20%; random state 42).
- Mean-only baseline MAE: €{baseline_mae:,.0f}.
- Random forest holdout MAE: €{metrics['model_mae_eur']:,.0f}.
- Random forest holdout RMSE: €{metrics['model_rmse_eur']:,.0f}.
- Holdout R²: {metrics['model_r2']:.3f}.
- 3-fold training cross-validation MAE: €{cv_mae:,.0f}.

## Recommendation
Use the baseline comparison to decide whether modeling adds value; for an actual client pilot, validate against verified transactions and later time periods and monitor errors by geography and price band.

## Limitation
Synthetic performance is **not** an estimate of real-world valuation performance. Predictive feature importance does not imply causation.
'''
    (ROOT/'reports/results.md').write_text(report,encoding='utf-8')
    print(report)
    return metrics

if __name__=='__main__':run()
