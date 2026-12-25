"""Paired feature decomposition. Same estimator and clock when testing a removal."""
from .adaptive import gp_proposals
from .specs import spec

def ablations():
    point=next(x for x in gp_proposals(0,None,{}) if x['id']=='GPX_2_0001')['params']['point']
    sets=['PD19','E11','S17','PD19+E11','PD19+S17','E11+S17',
        'E11_0+E11_1','E11_2+E11_3','PD19_0','PD19_1+PD19_2',
        'S17_0+S17_2+S17_4+S17_6','S17_1+S17_3+S17_5+S17_7',
        'PD19_0+E11+S17','PD19+E11_0+E11_1+S17','PD19+E11_2+E11_3+S17',
        'PD19+E11+S17_0+S17_2+S17_4+S17_6','PD19+E11+S17_1+S17_3+S17_5+S17_7',
        'PD19+E11+S17+D22','PD19+E11+S17+S24','PD19+E11+S17+D16','PD19+E11+S17+S10',
        'PD19+E11+S17+A5','PD19+E11+S17+pa_obs','PD19+E11+S17+pre_gapscale',
        'PD19+E11+S17+lag_oc1','PD19+E11+S17+cal_short',
        'PD19+E11+S17+micro_end','E11+S17+pre_gapscale']
    out=[]
    for j,key in enumerate(sets):
        for i,(w,kind,par) in enumerate([(6,'structured',dict(point=point)),(12,'structured',dict(point=point)),
             (6,'ridge_logit',dict(penalty=.15)),(12,'ridge_logit',dict(penalty=.2)),
             (0,'ridge_logit',dict(penalty=.35))]):
            out.append(spec(f'ABL_{j:02d}_{i}',kind,key,w,1,family='Rozkład wyniku',**par))
    return out,'Zamknięcie eksploracji. Co wnoszą poszczególne składowe GPX i dodatkowe cechy kandydatów F5?'

