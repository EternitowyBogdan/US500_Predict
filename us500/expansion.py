from .specs import spec
from .core import require,SEED

def statistical_trials():
    a=[]
    for i,alg in enumerate(('probit','dynlogit','bayes','lda','qda','nb','elastic','lasso','mlp',
               'svm','knn','kernel','analog','cosine','gp','gam','random_fourier','product','symbolic',
               'weighted','robust_ret')):
        for j,g in enumerate(['PD19+E11','compact','rth','overnight','timeaxes','liq','direction','risk']):
            for u,(w,step) in enumerate([(6,1),(0,3)]):
                a.append(spec(f'ST{i:02d}_{j}_{u}',alg,g,w,step,family='Statystyka · '+alg))
    for alg in ['pca','clustercols','screen']:
        for j,g in enumerate(['statpack','allbase','context','price','all','hybrid']):
            for k,rank in enumerate([5,12]):
                a.append(spec(f'LAT_{alg}_{j}_{k}',alg,g,12,3,family='Redukcja wymiaru',rank=rank))
    return a
def switches():
    a=[]
    for alg in ['stress','markov','kmeans','gmm','hidden']:
        for j,g in enumerate(['PD19+E11','anchor','rth','macro','contrary']):
            if alg=='markov' and j>0:continue
            for wi,w in enumerate([12,0]):
                for st in ([3] if alg in ['stress','markov'] else [2,3]):
                    m=spec(f'ENV_{alg}_{j}_{wi}_{st}',alg,g,w,3,family='Reżimy · '+alg,states=st)
                    m['uses_context']=True
                    a.append(m)
    return a
def expanded(series,folder,prior):
    if series=='statistics':return statistical_trials(),'Modele probabilistyczne, analogi, jądra, małe sieci i transformacje uczone wewnątrz podziału.'
    if series=='regimes':return switches(),'Specjaliści reżimowi. EM w części treningowej. Filtrowanie przyczynowe wyłącznie do czasu prognozy.'
    from .optimize import propose
    return propose(series,folder,prior)

