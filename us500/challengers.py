"""Nonlinear candidates. Hyperparameters are immutable within a walk-forward stream."""
import numpy as np
from scipy.special import expit
from .models import ridge_logit

def predict(s,A,y,Q,ti,qi,ret,context):
    p=s['params'].copy()
    k=s['algo'];seed=s['seed']
    if k in ['rf','extra','hist','light','xgb','cat','adaboost']:
        depth=int(p.get('depth',3))
        leaf=int(p.get('leaf',20))
        n=int(p.get('n',60))
        lr=p.get('lr',.04)
        frac=p.get('frac',.72)
        reg=p.get('reg',3.)
        if k in ['rf','extra']:
            from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
            cls=RandomForestClassifier if k=='rf' else ExtraTreesClassifier
            clf=cls(n_estimators=n,max_depth=depth,min_samples_leaf=leaf,
                max_features=frac,random_state=seed,n_jobs=1)
        elif k=='hist':
            from sklearn.ensemble import HistGradientBoostingClassifier
            clf=HistGradientBoostingClassifier(max_depth=depth,max_iter=n,min_samples_leaf=leaf,
                learning_rate=lr,early_stopping=False,l2_regularization=reg,random_state=seed)
        elif k=='light':
            import lightgbm as lgb
            clf=lgb.LGBMClassifier(n_estimators=n,max_depth=depth,num_leaves=min(2**depth,15),min_child_samples=leaf,
                learning_rate=lr,colsample_bytree=frac,random_state=seed,n_jobs=1,verbosity=-1,reg_lambda=reg,
                deterministic=True,force_col_wise=True)
        elif k=='xgb':
            import xgboost as xgb
            clf=xgb.XGBClassifier(n_estimators=n,max_depth=depth,min_child_weight=max(.5,leaf/4),learning_rate=lr,
                  reg_lambda=reg,subsample=.9,colsample_bytree=frac,random_state=seed,tree_method='hist',n_jobs=1)
        elif k=='cat':
            from catboost import CatBoostClassifier
            clf=CatBoostClassifier(iterations=n,depth=depth,learning_rate=lr,
                l2_leaf_reg=reg,random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False,
                random_strength=.7,rsm=frac,has_time=True,boosting_type='Plain')
        else:
            from sklearn.ensemble import AdaBoostClassifier
            from sklearn.tree import DecisionTreeClassifier
            clf=AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf),n_estimators=n,
                learning_rate=lr,random_state=seed)
        clf.fit(A,y.astype(int))
        return clf.predict_proba(Q)[:,1]
    from .nonlinear import statistical
    return statistical(s,A,y,Q,ti,qi,ret,context)

