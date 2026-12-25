"""Model tuning uses named development stages, deterministic budgets and explicit failure records."""
import numpy as np
from .core import SEED,require
from .specs import spec

def timing():
    # Fixed local grid around hypothesized interaction of memory and tails. Six months is the prior baseline.
    sets=['PD19+E11','PD19+E11+S17','PD19+E11+stat','PD19+E11+pre','PD19+E11+liq','PD19+E11+tail',
          'PD19+E11+T19','PD19+E11+PS08','PD19+E11+E17','PD19+D19','E11+PD19+cal','PD19+E11+timeaxes']
    a=[]
    for i,g in enumerate(sets):
        for j,win in enumerate([4,6,9,12,18]):
            for h,reg in enumerate([.02,.08,.2,.6]):
                a.append(spec(f'MEM_{i:02d}_{j}_{h}','ridge_logit',g,win,1,
                        family='Pamięć i ogon',penalty=reg))
    return a

def random_search():
    # Fixed seed, log-uniform penalty range. Every sample is evaluated, not only favorable ones.
    rng=np.random.default_rng(SEED)
    gs=['PD19+E11','E11','PD19','PD19+E11+S17','stat','coreplus','overnight','direction','rth','macro','anchor']
    a=[]
    for i in range(144):
        k=str(rng.choice(['xgb','extra','light','weighted','probit','dynlogit','ridge_logit','gam']))
        g=str(rng.choice(gs))
        win=int(rng.choice([4,6,9,12,18,24,0]))
        step=int(rng.choice([1,3]))
        if k in ['xgb','light','extra']:
            p=dict(n=int(rng.integers(22,75)),depth=int(rng.integers(1,5)),frac=float(rng.uniform(.35,1.)),
                   leaf=int(rng.integers(8,38)))
            if k!='extra':p.update(reg=float(np.exp(rng.uniform(-1.,3.))),lr=float(np.exp(rng.uniform(-4.2,-2.1))))
        elif k=='dynlogit':p=dict(decay=float(rng.uniform(.976,.9999)))
        else:
            p={'penalty' if k=='ridge_logit' else 'reg':float(np.exp(rng.uniform(-4.7,1.5)))}
            if k=='weighted':p.update(half=int(rng.integers(30,150)))
        a.append(spec(f'RAND_{i:03d}',k,g,win,step,family='Losowanie · '+k,**p))
    return a

def evolve():
    return [spec(f'EVO_{i}_{j}','symbol_evo',g,w,3,family='Ewolucja cech',reg=.4)
            for i,g in enumerate(['PD19+E11','anchor','stat','mix','compact','rth','macro','mom'])
            for j,w in enumerate([12,0])]

def propose(series,folder,prior):
    if series=='timing':return timing(),'Wewnętrzne strojenie pamięci nocnej i ryzyka ekstremów, po wyborze PD19 i E11 w serii liniowej.'
    if series=='random':return random_search(),'Czy rozproszenie hiperparametrów poza punktową siatką zmniejsza błąd? Pula walidacji rozwojowej.'
    if series=='evolution':return evolve(),'Programy symboliczne z karą za niestabilność i złożoność. Oceniane na nieznanej części każdego okna.'
    from .sequence import experiments
    return experiments(series,folder,prior)

