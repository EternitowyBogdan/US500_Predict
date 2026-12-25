"""Research cards, target definitions and stopping rules, independent of realized scores."""
from us500.core import require, SEED
from scripts.vol_conditional import CONDITIONAL

CONTROL = {'PERSIST': 'Ostatni blok tej samej długości', 'EWMA': 'EWMA · wygładzenie 0,06',
           'VIX': 'Poprzednie zamknięcie VIX · bez korekty premii', 'VIX_FIT': 'VIX · dopasowanie skali z treningu',
           'SEASON': 'Mediana historyczna według dnia tygodnia', 'FLAT': 'Średnia z okresu treningowego'}
ARCH_NAMES = dict(ARCH5='ARCH(5)', G11='GARCH(1,1)', G22='GARCH(2,2)', GJR='GJR-GARCH(1,1,1)',
    EGARCH='EGARCH z asymetrią', ZARCH='ZARCH · potęga 1', APARCH='APARCH z estymowaną potęgą',
    FIGARCH='FIGARCH · 100 wag', GT='GARCH · Student', GSKEW='GARCH · skośny Student',
    GGED='GARCH · GED', GJRT='GJR-GARCH · Student', HARCH='HARCH · 1, 5, 22',
    MIDAD='Asymetryczny MIDAS · wagi hiperboliczne', IGARCH='Zintegrowany GARCH', GAS='GAS · wynik Studenta',
    NAGARCH='NAGARCH z asymetrią', HEAVY='HEAVY-R i HEAVY-M', REALG='Realized GARCH · logarytmiczny',
    GMIDAS='GARCH-MIDAS · miesięczna RV', YMIDAS='GARCH-MIDAS · nachylenie krzywej USA',
    RFSV='Dyskretny RFSV · wykładnik Hursta z treningu', SV='Heteroskedastyczność latentna · filtr Kalmana')
require(list(ARCH_NAMES) == CONDITIONAL, 'VOLATILITY_METHODS')
HAR_NAMES = dict(HAR='HAR-RV', LOGHAR='HAR log-RV', SHAR='HAR pierwiastka RV',
    HARQ='HARQ · interakcja ze zmiennością pomiaru', HARJ='HAR-J · skoki', HARCJ='HAR-CJ · część ciągła i skoki',
    HARLEV='HAR z ujemnymi zwrotami', HARSEM='HAR dwóch semiwariancji',
    HARQT='HAR z kwartyką na trzech skalach', HARTH='Progowy HAR · wysoki i niski poziom',
    HARSTAR='Łagodne przejście między stanami HAR', HARMK='HAR · ukryta zmiana stanu',
    HARLONG='HAR · wolna składowa 66 i 125 sesji', HARTAIL='HAR · ogon rozkładu',
    HARBIAS='HAR · poziom względem poprzedniego bloku', HARQJ='HARQ z udziałem skoków')
MEASURES = dict(rv1='RV z minut', subrv='Średnia z przesuniętych siatek', tsrv='Dwie skale RV',
    msrv='Wiele skal RV', kernel='Jądro Parzena', preavg='Wstępne uśrednianie',
    bpv='Bipower variation', tpq='Tripower quarticity', medrv='MedRV', minrv='MinRV',
    rr='Zrealizowany zakres', park='Parkinson', gk='Garman–Klass', rs='Rogers–Satchell',
    yz='Yang–Zhang z sesji dziennych')
CORE = ('har', 'history', 'clock', 'pre', 'regimes')
RV_BLOCKS = ('noise', 'ranges', 'quality', 'jumps', 'micro')
SPECTRA = ('dwt', 'cwt', 'packet', 'fourier', 'rough', 'recurrence', 'ssa')
EXTERNAL = ('term', 'implied', 'short', 'cross', 'correlations', 'network', 'rates', 'event')
ALL = CORE+RV_BLOCKS+SPECTRA+EXTERNAL
BLOCKS = dict(har='Trzy skale HAR', history='Historia zmienności', clock='Sezonowość i profil sesji',
    pre='Dane sprzed otwarcia', regimes='Reżimy i skupianie skoków', noise='Estymatory odporne na szum',
    ranges='Estymatory zakresu', quality='Jakość estymacji', jumps='Skoki i asymetria',
    micro='Spread i miary pośrednie', dwt='Dyskretne falki Haara', cwt='Ciągła falka Morleta',
    packet='Pakiety falkowe', fourier='Fourier, STFT i obwiednia', rough='Hurst i chropowatość',
    recurrence='Analiza rekurencji', ssa='Analiza widma osobliwego', term='Poziom i kształt krzywej VIX',
    implied='Luka implikowana, VVIX i SKEW', short='VIX1D od uruchomienia', cross='Inne indeksy zmienności',
    correlations='Korelacje zmian implikowanej zmienności', network='VAR, PCA i powiązania między indeksami IV',
    rates='Krzywa dochodowości USA', event='Znane publikacje BLS i Fed')
ML = dict(RIDGE='Ridge · wewnętrzny dobór kary', LASSO='LASSO', ENET='Elastic Net',
    ALASSO='Adaptacyjny LASSO', GROUP='Group LASSO', SGROUP='Sparse Group LASSO',
    HUBER='Odporna regresja Hubera', QRFOREST='Kwantylowy las regresyjny · mediana',
    RF='Las losowy', EXTRA='Ekstremalnie losowe drzewa', GB='Gradient boosting',
    XGB='XGBoost', LGB='LightGBM', CAT='CatBoost', KNN='Lokalni sąsiedzi',
    SVR='SVR · jądro radialne', LSVR='Liniowa SVR', GP='Proces Gaussa · Matérn',
    KRIDGE='Ridge z jądrem radialnym', PLS='Częściowe najmniejsze kwadraty', GAM='Addytywna regresja splajnowa',
    PCR='Regresja na składowych głównych', MEDIAN='Regresja medianowa',
    Q90='Kwantyl 0,9 przeskalowany na średnią z reszt treningu',
    TVP='Regresja ze współczynnikami zależnymi od czasu w treningu')
CLS = dict(CLIM='Częstość wzrostu z treningu', LOGIT='Logit · ostatni blok i HAR',
    D_EN='Logit Elastic Net', D_RF='Las klasyfikacyjny', D_XGB='Klasyfikacja XGBoost',
    D_LGB='Klasyfikacja LightGBM', D_CAT='Klasyfikacja CatBoost',
    D_HAR='Logit · skala względem historii i asymetria', D_IV='Logit · wariancja implikowana i zrealizowana',
    D_LOC='Logit · wyłącznie cechy CFD', D_KNN='Najbliżsi sąsiedzi · klasyfikacja')
ENSEMBLE = dict(AVG='Równe wagi', INV='Odwrotność straty', MED='Mediana prognoz', TRIM='Średnia obcięta',
    STACK='Nieujemny stacking poza próbą', HEDGE='Wagi wykładnicze zamrożone po treningu',
    DMA='Wagi z dyskontowaniem strat do końca treningu', OGRAD='Gradient na sympleksie wyłącznie w treningu',
    GATE='Wagi zależne od stanu', MIX='Miękka mieszanina ekspertów')
CLASS_AGG = dict(P_AVG='Uśrednienie prawdopodobieństw', P_STACK='Logit drugiego poziomu',
                 PLATT='Kalibracja Platta na predykcjach chronologicznych', ISO='Kalibracja izotoniczna',
                 P_GATE='Klasyfikator zależny od poziomu ryzyka')
BASES = ('HAR', 'LOGHAR', 'HARQ', 'HARCJ', 'M_KERNEL', 'G11', 'GJR', 'REALG', 'HEAVY', 'SV', 'RFSV',
         'VIX_FIT', 'RIDGE', 'ENET', 'XGB', 'LGB', 'RF', 'EXTRA', 'B_ALL', 'B_CFD')
CLASSES = ('LOGIT', 'D_HAR', 'D_IV', 'D_EN', 'D_RF', 'D_LOC', 'D_XGB', 'D_LGB')
LEVEL_REFS = ['PERSIST', 'EWMA', 'HAR', 'G11', 'GJR', 'VIX']
SIGN_REFS = ['CLIM', 'LOGIT', 'HAR', 'G11', 'VIX']


def block_models():
    groups = {'B_ALL': (ALL, 'Pełny zestaw'), 'B_CFD': (CORE+RV_BLOCKS+SPECTRA, 'Wyłącznie CFD'),
              'B_CORE': (('har', 'history'), 'Podstawowe opóźnienia'),
              'B_STATE': (CORE, 'CFD i reżimy'), 'B_CLEAN': (CORE+RV_BLOCKS, 'CFD i estymatory'),
              'B_VIX': (CORE+('term', 'implied'), 'CFD i VIX'),
              'B_MULTI': (CORE+('cross', 'correlations', 'network'), 'CFD i inne rynki IV')}
    for k in ALL[2:]:
        groups['PLUS_'+k.upper()] = (('har', 'history', k), 'Dodano · '+BLOCKS[k])
        groups['DROP_'+k.upper()] = (tuple(c for c in ALL if c != k), 'Usunięto · '+BLOCKS[k])
    return groups


def cards():
    items = {}
    for family, ids in [('Kontrola', CONTROL), ('Warunkowa', ARCH_NAMES), ('HAR', HAR_NAMES),
                        ('Pomiar', {'M_'+k.upper(): 'HAR · '+v for k, v in MEASURES.items()}),
                        ('Cechy', {k: v[1] for k, v in block_models().items()}),
                        ('Uczenie', ML), ('Klasyfikacja', CLS), ('Zespół', ENSEMBLE), ('Kalibracja', CLASS_AGG)]:
        for key, name in ids.items():
            require(key not in items, 'MODEL_COLLISION')
            if family == 'Cechy':
                ext = bool(set(block_models()[key][0]) & set(EXTERNAL))
            elif family == 'Uczenie':
                ext = True
            else:
                ext = (key in ('VIX', 'VIX_FIT', 'YMIDAS') or family in ('Zespół', 'Kalibracja') or
                       (family == 'Klasyfikacja' and key not in ('CLIM', 'LOGIT', 'D_HAR', 'D_LOC')))
            only = key in CLS or key in CLASS_AGG
            items[key] = dict(id=key, title=name, group=family, use='direction' if only else 'both',
                              external=ext, level_control=key in LEVEL_REFS, class_control=key in SIGN_REFS)
    return items


CATALOG = cards()
LEVEL = [k for k, v in CATALOG.items() if v['use'] == 'both']
RAW_LEVEL = [k for k in LEVEL if k not in ENSEMBLE]
RAW_SIGN = list(CLS)
SIGN = list(CATALOG)
ALPHA = .05
PARAMS = dict(seed=int(SEED), bootstrap=5000, interval=.90, primary='D1', alpha=ALPHA,
              score='QLIKE', classifier='correct growth signs and balanced accuracy', target=.75,
              controls=LEVEL_REFS, class_references=SIGN_REFS, embargo=1, initial_sessions=22,
              walk='2022-24 expanding and 756-session lookback. OOF half-years, choose only on 2023+2024.',
              direction='Future mean RV strictly higher than previous complete equal block, else 0.',
              price='USA500IDXUSD CFD midpoint. M5 exact endpoints. Opening boundary at the RTH open.',
              unit='RV in squared percentage points per session. Intraday RV from 10:30 to 11:30 ET.',
              variance='Future H-session average realized variance. No overnight returns, no interpolation.',
              calendar='XNYS in New York. Period by origin date. D1, D5, D20 before open, I60 after 1 hour.',
              causal='All model selection and calibration end before 2025. Only filter states may change in test.',
              external='Previous dated EOD and events only. Publication timestamps and revisions unknown.',
              status='EXPLORATORY. Dates observed earlier in price research. No live or paper promotion.')
