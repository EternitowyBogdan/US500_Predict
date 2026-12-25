"""Falsifiable, finite candidate sets. No filesystem access to the test sample."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .specs import spec,initial,FIX,SUPER
from .core import PLAN,require,SEED

def memory_trials():
    # Adaptive development stage. Include best legacy signals and two prior controls.
    base={s['id']:s for s in initial()}
    chosen=['PD19','E11','S17','PS26','T19','D05','E17','D22','S24','A1','A3','A4','A5','F502']
    specs=[]
    for k in chosen:
        old=base[k]
        for w in [3,6,12,24,36,0]:
            for step in (1,3):
                if w==6 and step==1:continue
                key=f'W_{k}_{w}_{step}'
                specs.append(dict(old,id=key,window=w,step=step,family='Okno '+k))
        if old['algo']=='ridge_logit':
            for penalty in [.005,.20,1.0,4.0]:
                for w in (6,12,0):
                    key=f'R_{k}_{w}_{int(1000*penalty)}'
                    specs.append(spec(key,old['algo'],k,w,1,family='Kara '+k,
                            title=old['title']+' · L2 '+str(penalty),penalty=penalty))
    return specs

def linear_trials():
    # Single blocks reveal whether the history/location/spread offers standalone information.
    groups=['pa','vol','trend','tec','stat','state','freq','res','intra','time','mom','cal','lag','pre',
        'vpre','mix','micro','liquidity','base','anchor','simple','compact','macro','direction',
        'risk','contrary','mark','tail','overnight','cross','rth','technical','timeaxes','price',
        'before','coreplus','quote_flow','context','x5','xpre','hybrid','statpack','multiscale','five',
        'PD19+E11','PD19+E11+S17','PD19+E11+compact','PD19+E11+PS26+T19','A6+overnight']
    a=[]
    for j,g in enumerate(groups):
        g='liq' if g=='liquidity' else g
        for wi,w in enumerate((6,12,0)):
            for pi,penalty in enumerate((.05,.75,3.)):
                a.append(spec(f'L{j:02d}_{wi}_{pi}','ridge_logit',g,w,1,
                              family='Logit L2',title=f'{g} · L2 {penalty}',penalty=penalty))
    return a

def enumerate_trials(series,folder,prior):
    if series=='adapt':
        from .adaptive import alternatives
        return alternatives()
    if series=='extremes':
        from .extremes import extras
        return extras(series)
    if series=='memory':
        return memory_trials(),'Czy czas pamięci i regularizacja zmieniają stabilność faworytów serii A? Lata rozwoju oglądane wcześniej.'
    if series=='linear':
        return linear_trials(),'Czy samo położenie przed otwarciem, ścieżka sesji lub kwotowania stron niosą przewidywalną informację?'
    from .space import extra_trials
    return extra_trials(series,folder,prior)

