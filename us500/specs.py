"""Configuration-only registry. A recipe never receives market data during enumeration."""
from .core import SEED
from .legacy import catalogue

CORE=['A1','A2','A3','A4','A5','A6','A6_GB']
RULES={
    'UP':'Zawsze wzrost','DOWN':'Zawsze spadek','HIST':'Większość historyczna',
    'ROLL':'Większość 63 sesji','PREV':'Kierunek poprzedniego dnia','INV':'Odwrócenie poprzedniego dnia',
    'MOM':'Momentum 5 sesji','MR':'Powrót do średniej 5 sesji','MA':'Trend EMA20',
    'GAP':'Kontynuacja luki przed otwarciem','GAP_REV':'Odwrócenie luki przed otwarciem',
    'RANDOM':'Losowy kierunek z ustalonym ziarnem','NOISE':'Regresja na losowych cechach'
}
RULE_INPUT={'PREV':'pa_oc','INV':'pa_oc','MOM':'trend_roc5','MR':'trend_roc5','MA':'trend_ema20',
              'GAP':'pre_gap','GAP_REV':'pre_gap'}
TITLES={
 'A1':'Momentum i wybicie','A2':'Panic Recoil','A3':'Siła własna US500','A4':'Przejścia Markowa',
 'A5':'Rozszerzenie zmienności','A6':'Logit L2','A6_GB':'Gradient Boosting',
 'A7':'Adaptacyjne ważenie A1–A6','F501':'D22 i S24, średnia','F502':'Dwa klasyfikatory D22 i S24',
 'F502P':'Dwa klasyfikatory na danych nocnych','F5_SCALE':'D16 i zmienność bez VIX'
}
FIX={
 'base':'pa_ret pa_oc pa_body pa_width pa_rv pre_gap pre_gapscale trend_roc5 trend_t20 tec_rsi vol_sd20 mom_r60 cal_dow',
 'anchor':'pa_oc pa_ret pa_gap pa_width pa_close_loc intra_last30 trend_t20 vol_rv20 pre_gap pre_gapscale mom_z60 vpre_rv60 pre_spread cal_tom',
 'simple':'pa_oc pre_gap trend_t5 vol_rv20 mom_z30',
 'compact':'pre_gapscale pre_gap pa_oc trend_t20 tec_bb20 vol_squeeze mom_z60 time_r_data5 micro_mean30 cal_tom cal_dow_sin cal_dow_cos',
 'macro':'time_r_asia time_r_europe time_r_early time_r_data5 time_r_after time_r_auction vpre_rv60 pre_gap pre_spread pa_oc intra_last60',
 'direction':'pa_oc pa_body pa_asym pa_width pa_run pre_gap pre_pd_high pre_pd_low tec_rsi tec_adx trend_t20 trend_t5 intra_last60 mom_r15 mom_r60',
 'liq':'pre_spread micro_mean5 micro_mean30 micro_impulse60 micro_q90120 micro_sd60 micro_pressure30 micro_flat30 vpre_rv60 pre_gapscale',
 'risk':'pa_rv vol_expand vol_squeeze vol_gjr vol_rv20 vol_down20 vol_skew20 pre_abs vpre_rv120 vpre_rv30 vpre_pressure60 pre_gapscale',
 'contrary':'pa_oc pa_run pa_gap pre_gap pre_gapscale mix_gap_ret mix_sign mix_overnight mix_pos tec_bb20 trend_draw20 trend_t5',
 'mark':'pa_oc pa_ret pre_gap vol_squeeze trend_t20 pre_abs vpre_rv60',
 'f5context':'pre_gapscale pre_gap mom_z60 mom_r5 vpre_rv60 pa_rv pa_oc vol_rv20',
 'tail':'vol_down5 vol_up5 vol_tail20 vol_expand vol_gjr vol_skew20 mix_shock pre_gapscale pre_pd_low vpre_down60 vpre_range120',
 'overnight':'pre_gap pre_gapscale pre_pd_high pre_pd_low mom_r240 mom_z60 mom_z15 time_r_after time_r_asia time_r_europe vpre_rv60 time_r_data5',
 'cross':'mix_sign mix_recoil mix_tail mix_opex mix_tom mix_pos mix_gap_ret mix_impulse mix_age mix_reversal mix_jump mix_session',
 'rth':'pa_oc trend_roc5 trend_t20 pa_gap vol_rv20 intra_first30 intra_last30 intra_h4 pa_body pa_width',
 'technical':'tec_bb5 tec_bb20 tec_rsi tec_adx tec_di tec_macd tec_atr tec_cci tec_keltner tec_donch20 tec_stoch20',
 'timeaxes':'cal_dow_cos cal_dow_sin cal_tom cal_month_cos cal_month_sin cal_short cal_preholiday cal_since_break cal_expiry_proxy cal_month_left',
 'gates':'pre_gapscale vol_squeeze trend_t20 pre_abs vpre_rv60',
}
SUPER={
 'price':'pa trend intra tec','before':'pre mom vpre time','context':'pa vol pre time mix',
 'statpack':'stat state freq res','coreplus':'anchor contrary macro risk timeaxes',
 'hybrid':'compact stat freq macro intra mix', 'x5':'D22 S24 S10 S17 D16',
 'xpre':'PD22 PS24 PS10 PS17 PD16','quote_flow':'micro quote vpre',
 'dailywide':'pa vol trend intra mix tec pre lag cal', 'latent':'res freq state stat',
 'allbase':'pa vol trend intra mix tec pre lag cal time mom micro vpre stat state freq res',
 'all':'allbase x5 xpre quote A6', 'short':'mom time micro pre',
 'data830':'time_r_data5 time_r_data15 time_r_early time_r_after time_r_auction time_imb_data5 time_imb_after time_rv_data5 pre_gapscale',
 'five':'D22 S24 S10 S17 D16 PD22 PS24 PS10 PS17 PD16 anchor',
 'multiscale':'anchor mom time trend stat',
}
def columns(group,names):
    def one(name):
        if name in FIX:return FIX[name].split()
        if name in SUPER:return [v for k in SUPER[name].split() for v in one(k)]
        if name in names:return [name]
        cand=[k for k in names if k.startswith(name+'_')]
        if not cand and name!='quote':raise KeyError(name)
        return cand
    return list(dict.fromkeys(c for k in group.split('+') for c in one(k)))

def spec(key,model,group='base',window=0,step=1,title='',family='',**kwargs):
    return dict(id=key,algo=model,group=group,window=window,step=step,seed=SEED,
                title=title or TITLES.get(key,model+' · '+group),family=family or model,params=kwargs)

def initial():
    a=[spec(k,'rule',RULE_INPUT.get(k,'base'),3 if k=='ROLL' else 0,
            title=v,family='Baza') for k,v in RULES.items()]
    for k in CORE[:5]:a.append(spec(k,'state',k,6,family='A1–A7'))
    a.extend([spec('A6','logit','A6',6,C=1.,family='A1–A7'),
              spec('A6_GB','gb','A6',6,family='A1–A7',n=50,lr=.05,depth=2,leaf=15),
              spec('LR','logit','base',C=1e5,title='Regresja logistyczna',family='Baza'),
              spec('REG','logit','base',C=.025,title='Regresja L2',family='Baza'),
              spec('TREE','tree','base',depth=3,leaf=35,title='Drzewo decyzyjne',family='Baza')])
    cat=catalogue()
    for k,v in sorted(cat.items()):
        a.append(spec(k,'ridge_logit',k,6,family='XLAB '+k[0],title=v['name'],penalty=.05))
        if k[0] in 'SD':
            a.append(spec('P'+k,'ridge_logit','P'+k,6,family='XLAB noc',title=v['name']+' · noc',penalty=.05))
    a.append(spec('F502','fusion','D22+S24+f5context',6,family='F5',penalty=.025))
    a.append(spec('F502P','fusion','PD22+PS24+f5context',6,family='F5',penalty=.025))
    return a

