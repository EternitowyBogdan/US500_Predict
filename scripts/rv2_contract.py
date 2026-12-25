"""Independent protocol for the deferred, single-feed methods. Never changes the earlier selection."""
from scripts.vol_catalog import catalogue
from us500.core import require, SEED

ARCH = (10, 11, 12, 13, 15, 19, 20, 71, 75)
SV = (52, 53, 54, 55, 58, 59, 60, 62, 63, 66, 67, 68, 69, 70, 74)
RISK = (79, 80, 81, 82, 83, 85, 86, 87)
SIGNAL = (209, 210, 211, 213, 220)
DIRECT = (89, 90, 140, 161, 163, 164, 191, 194, 196, 197, 226)
NUMBERS = sorted(ARCH+SV+RISK+SIGNAL+DIRECT)
DEF = {
    0: 'Ridge dla log RV, średnie kroczące 1/5/22, poprzedni blok i dla I60 dostępna godzina otwarcia.',
    10: 'Filtr FIEGARCH, log wariancji, innowacja asymetryczna, splot ułamkowy obcięty po 80 opóźnieniach.',
    11: 'HYGARCH jako kombinacja filtra GARCH i FIGARCH z pamięcią ograniczoną do 80 wag.',
    12: 'GARCH ze składnikiem trwałym Engle’a i Lee oraz szybko gasnącym odchyleniem.',
    13: 'NGARCH o nieliniowej potędze szoków i odchylenia. Bez przesunięcia NAGARCH.',
    15: 'GARCH-M z warunkowym odchyleniem w równaniu średniej.',
    19: 'GARCH z gęstością uogólnioną hiperboliczną. Symetryczna rodzina ze standaryzacją wariancji.',
    20: 'GARCH z wrażliwością szokową zależną od wcześniejszej zmienności. Funkcja współczynnika zamrożona.',
    52: 'Latentna log RV z wpływem standaryzowanego zwrotu na stan kolejnej sesji.',
    53: 'SV z szumem pomiarowym Studenta. Przybliżenie przez ważenie innowacji w filtrze.',
    54: 'Skoki ukrytej log wariancji. Dwie gałęzie rozkładu predykcyjnego i łączenie momentami.',
    55: 'Dwa ukryte stany. Średnia i wariancja zwrotów z aktualizacją przez log RV.',
    58: 'Długoterminowy poziom log SV wyznaczony wagami MIDAS z sześciu miesięcznych bloków.',
    59: 'Wolno zanikające składowe SV. Liniowy filtr trzech czynników o różnych czasach relaksacji.',
    60: 'Ułamkowy SV przez obcięte rozwinięcie AR ułamkowej różnicy log RV w przestrzeni stanów.',
    62: 'Hipoteza rough Bergomi. Jednostronny dyskretny splot Volterry i wykładnicza poprawka wariancji.',
    63: 'Heston. Przybliżony filtr momentów wariancji CIR z korelacją innowacji zwrotu. Bez wyceny opcji.',
    66: 'Bootstrapowy filtr cząsteczkowy SV. Resampling systematyczny, 128 cząstek.',
    67: 'UKF dla log stanu i obserwacji RV w skali liniowej, trzy punkty sigma.',
    68: 'EKF dla tego samego nieliniowego pomiaru, lokalna pochodna funkcji wykładniczej.',
    69: 'Log SV. Dwa łańcuchy Gibbsa, pasmowa precyzja ukrytego stanu, wariancje z rozkładami odwrotnymi gamma.',
    70: 'Pomocniczy filtr SMC dla SV. Wyprzedzające wagi oparte na bieżącym pomiarze i poprawka ilorazem.',
    71: 'MS-GARCH o dwóch reżimach, filtr Hamiltona i redukcja historii przez dopasowanie momentów.',
    74: 'Ukryty model semi-Markowa. Rozkład czasu trwania z empirycznych serii treningowych, 25 stanów wieku.',
    75: 'GARCH z gładkim logistycznym przejściem pomiędzy dodatnimi i ujemnymi innowacjami.',
    79: 'Bayesowska detekcja zmian online. Obcięty filtr długości reżimu i model normalny ze zmienną średnią.',
    80: 'Dwustronny CUSUM na standaryzowanej log RV, czas od ostatniego alarmu i odchylenie.',
    81: 'Wielokrotne załamania średniej według Bai i Perrona. Globalna segmentacja LS, minimalna długość i BIC.',
    82: 'Dyfuzja ze skokami Mertona. Obcięta mieszanina Poissona na zwrotach i posterior liczby skoków.',
    83: 'Dyskretny proces Hawkesa na przekroczeniach, wykładnicza pamięć i estymacja intensywności Poissona.',
    85: 'POT. Częstość i rozmiar przekroczeń historycznego progu 90% RV.',
    86: 'Rozkład Pareto dla nadwyżek RV. Metoda momentów, ograniczenie kształtu i logarytm przeżycia.',
    87: 'GEV dla maksimów z rozłącznych bloków pięciosesyjnych. Dopasowanie metodą L-momentów.',
    89: 'Regresja ekspektyla 0,8 metodą ważonych najmniejszych kwadratów i korekta na średnią.',
    90: 'Logit przekroczenia treningowego 90. percentyla. Średnia ważona dwóch prognoz warunkowych.',
    140: 'Kara z laplasjanem grafu korelacji między siedmioma indeksami implikowanej zmienności.',
    161: 'MARS z parami funkcji zawiasowych, rząd interakcji 2, redukcja wsteczna według GCV.',
    163: 'Reguły RuleFit z krótkich drzew wzmacnianych oraz obcięte zmienne liniowe. Selekcja LASSO.',
    164: 'BART z próbkowaniem Gibbsa z ograniczonej biblioteki drzew do głębokości 2. Integracja średnich liści.',
    191: 'ARIMAX(1,0,1) dla log RV z poprzednim VIX i nachyleniem krzywej. Warunkowa suma kwadratów.',
    194: 'Projekcja lokalna dla średniej H przyszłych sesji. Szok wariancji, zwrot oraz wcześniejsze kontrole.',
    196: 'Bayesowski VAR(2) na log RV i indeksach IV z diagonalnym priorem typu Minnesota.',
    197: 'FAVAR(2) z dwoma czynnikami PCA poprzednich poziomów IV. Ładunki wyłącznie treningowe.',
    209: 'EMD na 32 zamkniętych obserwacjach. Jednostronne okno, obwiednie sześcienne i dwie składowe.',
    210: 'EEMD. Cztery antytetyczne realizacje zakłóceń do dekompozycji w każdym historycznym oknie.',
    211: 'VMD. Trzy wąskopasmowe mody na lustrzanym przedłużeniu wyłącznie przeszłego okna.',
    213: 'Hilbert–Huang. Amplituda i zmiana fazy z transformaty Hilberta składowych EMD.',
    220: 'Perkolacja węzłowa na grafie indeksów IV. Wielkość klastra stresu. Nie obserwujemy decyzji inwestorów.',
    226: 'Bayesowskie uśrednianie regresji log RV. Jednostajny prior modeli i przybliżenie dowodu przez BIC.',
    241: 'Diagnostyka 10 par z 5 bloków treningu z purge i embargo. Część dwustronna nie służy do uczenia prognoz.',
}


def id_for(no):
    return 'R2_BASE' if no == 0 else f'R2_{no:03d}'


IDS = [id_for(i) for i in [0]+NUMBERS]
ADAPTED = {10, 11, 20, 52, 53, 54, 55, 58, 59, 60, 62, 63, 69, 71, 74, 81, 82, 83, 87, 140,
           161, 163, 164, 191, 196, 197, 209, 210, 211, 213, 220, 226}
POLICY = {
    'id': 'AF-RV-02',
    'prior_exposure': 'Exploratory extension after earlier results on these dates. No validation or promotion.',
    'criteria': 'Same labels, dates, split, roles, training rank and external lag as AF-RV-01.',
    'failure': 'No replacement for missing labels. Positive QLIKE improvement vs controls and base required.',
    'direction': 'Increase vs previous block. Threshold 0.5. Assess both accuracy and balanced at 0.75.',
    'calibration': 'Smoothed ECDF from training-only expanding out-of-fold log RV residuals.',
    'family': (148+164+2*len(IDS))*4, 'new_trials': 2*len(IDS)*4,
    'folds': '2022-24 half-years. Expanding and rolling <=756 sessions. One gap after purge.',
    'regression': 'Forecast log RV. Ridge penalty 0.03 per observation. Training log-error smearing.',
    'filters': 'State estimates on completed observations only. Restricted parameter grids before 2025.',
    'simulation': 'Numerical integration only. Never substitute simulated observations for price data.',
    'seed': int(SEED), 'promotion': 'HOLD'
}


def registry():
    backlog = catalogue().query("status=='HOLD'").copy()
    require(sorted(backlog.no.astype(int)) == NUMBERS+[241] and len(IDS) == 49 and
            set(DEF) == {0, 241, *NUMBERS}, 'EXTENDED_SCOPE')
    result = {}
    for row in backlog.itertuples():
        i = int(row.no)
        result[row.no] = dict(no=row.no, id=id_for(i) if i != 241 else 'CPCV',
            name=row.name, family=row.family, note=DEF[i], role=('PROCEDURE' if i == 241 else
            'ADAPTED' if i in ADAPTED else 'DIRECT' if i in DIRECT else 'FILTER'),
            layer='projection' if i in DIRECT else 'diagnostic' if i == 241 else 'feature')
    return result

