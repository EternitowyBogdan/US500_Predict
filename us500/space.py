from .specs import spec
from .core import SEED

def trees():
    result=[]
    fieldsets=['anchor','PD19+E11','compact','overnight','rth','context','micro','time','coreplus','five','statpack','mix']
    for ai,algo in enumerate(('rf','extra','hist','light','xgb','cat','adaboost')):
        for gi,g in enumerate(fieldsets):
            for vi,(w,step,depth,n,lr,leaf) in enumerate([(6,1,2,38,.04,13),(12,3,3,64,.035,22),(0,3,4,70,.035,32)]):
                if algo=='adaboost':depth=1;lr=.15;n=28
                if algo=='cat':leaf=0
                result.append(spec(f'G{ai}_{gi:02d}_{vi}',algo,g,w,step,family='Drzewa '+algo,
                       depth=depth,n=n,lr=lr,leaf=leaf))
    return result

def extra_trials(series,folder,prior):
    if series=='trees':return trees(),'Czy podziały warunkowe i interakcje w danych US500 pozwalają odróżniać dni spadkowe?'
    from .expansion import expanded
    return expanded(series,folder,prior)

