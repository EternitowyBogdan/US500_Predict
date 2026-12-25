"""Operational 250-entry mapping of the research brief to code. IDs inside bands are local."""
from __future__ import annotations

import pandas as pd
from us500.core import require
from scripts.vol_spec import CATALOG

# A flag maps an idea to its implementation type, not to an economic verdict.
FLAGS = {
    'M': ('MODEL', 'Wykonano estymację lub prognozę referencyjną.'),
    'F': ('FEATURE', 'Cecha lub miara użyta w modelach.'),
    'A': ('ADAPTED', 'Zbadano ograniczony wariant.'),
    'P': ('PROCEDURE', 'Procedura w protokole badania.'),
    'T': ('TRAIN_ONLY', 'Aktualizacje wyłącznie w treningu, następnie wagi zamrożone.'),
    'D': ('DATA_BLOCKED', 'Brak wymaganych obserwacji w badaniu.'),
    'H': ('HOLD', 'Odłożono do osobnego badania.'),
    'N': ('GATED', 'Faza sieci wymaga wcześniejszego potwierdzenia stabilnej przewagi.'),
}

BLOCKS = [
    (1, 25, 'ARCH i GARCH', 'Zwroty CFD, w rozszerzeniach RV i stopy', """
ARCH(q)|M|ARCH5|Pięć opóźnień
GARCH(1,1)|M|G11
GARCH(p,q)|M|G22|Dwa opóźnienia każdej składowej
IGARCH|M|IGARCH
EGARCH|M|EGARCH
GJR-GARCH|M|GJR GJRT
ZARCH|M|ZARCH
APARCH|M|APARCH
FIGARCH|M|FIGARCH|Obcięcie do 100 wag
FIEGARCH|H
HYGARCH|H
Component GARCH|H
NGARCH|H
NAGARCH|M|NAGARCH
GARCH w równaniu średniej|H
Innowacje Studenta|M|GT GJRT
Innowacje skośne t|M|GSKEW
Innowacje GED|M|GGED
Innowacje uogólnione hiperboliczne|H
GARCH z parametrami zmiennymi w czasie|H
GAS zmienności|M|GAS|Wynik rozkładu t z ośmioma stopniami swobody
Realized GARCH|M|REALG|Równanie pomiaru log-RV z asymetrią
HEAVY|M|HEAVY
GARCH-MIDAS|M|GMIDAS|Wolny czynnik z log-RV
MIDAS-GARCH z makro|A|YMIDAS|Nachylenie rentowności długu USA jako wolna zmienna
"""),
    (26, 50, 'Pomiar RV i HAR', 'Środki kwotowań M1 i M5 z godzin regularnych', """
Wariancja zrealizowana RV|F|PERSIST M_RV1|Cel M5 i osobna cecha M1
Zmienność zrealizowana √RV|M|SHAR
Uśrednianie przesuniętych siatek|F|M_SUBRV
Dwie skale TSRV|F|M_TSRV
Wiele skal MSRV|F|M_MSRV
Realized kernel|F|M_KERNEL|Jądro Parzena z sześcioma opóźnieniami
Pre-averaging|F|M_PREAVG|Waga trójkątna z korektą szumu
Bipower variation|F|M_BPV
Tripower quarticity|F|M_TPQ
Rozdzielenie skoków i części ciągłej|F|HARJ HARCJ
MedRV|F|M_MEDRV
MinRV|F|M_MINRV
Realized range|A|M_RR|Wewnątrz pięciu minut zakres próbek M1
Parkinson|A|M_PARK|Zakres z jednominutowych próbek mid
Garman–Klass|A|M_GK|Ekstrema próbek mid
Rogers–Satchell|A|M_RS|Ekstrema próbek mid
Yang–Zhang|A|M_YZ|Miara z 20 sesji, z lukami nocnymi tylko w predyktorze
HAR-RV|M|HAR
HAR log-RV|M|LOGHAR
HARQ|M|HARQ
HAR-J|M|HARJ
HAR-CJ|M|HARCJ
HAR z efektem dźwigni|M|HARLEV
HAR semiwariancji|M|HARSEM
HAR z kwartyką|M|HARQT
"""),
    (51, 70, 'Zmienność stochastyczna', 'RV, zwroty, w wybranych metodach opcje', """
Podstawowy model SV|A|SV|Liniowy proces latentny log-RV z szumem pomiarowym
SV z dźwignią|H
SV z rozkładem Studenta|H
SV ze skokami|H
SV ze stochastyczną średnią|H
Czynnikowy SV|D||Wspólna historia wariancji zrealizowanej wielu aktywów
Wielowymiarowy SV|D||Zsynchronizowane zwroty aktywów
SV-MIDAS|H
SV z długą pamięcią|H
Ułamkowy SV|H
RFSV|A|RFSV|Normalizowane wagi dyskretne i wykładnik z wariogramu
Stan inspirowany rough Bergomi|H
Filtrowanie modelu Hestona|H
Filtrowanie SABR|D||Powierzchnia IV
Stan lokalnej i stochastycznej zmienności|D||Opcje z terminami i cenami wykonania
Filtr cząsteczkowy|H
Filtr Kalmana z transformacją unscented (UKF)|H
Rozszerzony filtr Kalmana EKF|H
Bayesowski SV z MCMC|H
Sekwencyjne Monte Carlo SV|H
"""),
    (71, 90, 'Reżimy i ogony', 'Wariancja, skoki i stany z przeszłości', """
Markov-switching GARCH|H
Markov-switching HAR|A|HARMK|Interakcje HAR z filtrowanym prawdopodobieństwem stanu
HMM|F|HARMK|Dwa stany, filtr do przodu
Ukryty model semi-Markowa|H
Smooth transition GARCH|H
STAR dla zmienności|M|HARSTAR
Progowa wariancja|M|HARTH
Punkty zmiany|A|PLUS_REGIMES|Różnice między średnimi kroczącymi, bez formalnego datowania
Bayesowska detekcja zmian online|H
CUSUM|H
Załamania Bai–Perrona|H
Dyfuzja ze skokami|H
Proces Hawkesa|H
Samowzbudzanie zdarzeń|A|PLUS_REGIMES|Zanik wykładniczy zaobserwowanych skoków
Przekroczenia progu POT|H
Uogólniony rozkład Pareto|H
Rozkład ekstremów GEV|H
Regresja kwantylowa ogona|M|Q90|Kwantyl 0,9 i korekta przy powrocie ze skali logarytmicznej, z treningu
Regresja ekspektyli|H
Klasyfikator ekstremów|H||Oceniono osobno błędy w ogonie, bez odrębnego klasyfikatora
"""),
    (91, 110, 'Zmienność implikowana', 'Zamknięcia Cboe, opcjonalnie łańcuchy opcji SPX', """
VIX 30 dni|M|VIX VIX_FIT|Poziom surowy i skala wyznaczona w treningu
Nachylenie krzywej VIX|F|PLUS_TERM
Krzywizna krzywej VIX|F|PLUS_TERM
VIX1D|F|PLUS_SHORT|Dopiero od daty uruchomienia indeksu
VIX9D|F|PLUS_TERM
VIX3M|F|PLUS_TERM
VIX6M|F|PLUS_TERM
VIX1Y|F|PLUS_TERM
Premia za ryzyko wariancji|A|PLUS_IMPLIED|Wyłącznie luka do historycznej RV, bez identyfikacji premii ex ante
Wariancja implikowana model-free|D||Do niezależnego obliczenia brak szeregu opcji i stóp dla terminów
Skośność z wyceny opcji|A|PLUS_IMPLIED|Oficjalny indeks SKEW, bez rekonstrukcji powierzchni
Kurtoza i momenty neutralne względem ryzyka|D||Łańcuchy SPX
Zmienność ATM|D||Kwotowania ATM w kolejnych terminach
Czynniki IV według delty|D||Historyczna siatka delt
PCA powierzchni IV|D||Wspólna siatka strike i terminów
Dynamiczne czynniki i HAR powierzchni|D||Historia opcji z dokładnym zegarem
Nierównowaga wolumenu i otwartych pozycji|D||Wolumen i otwarte pozycje opcji
Współczynnik put-call|D||Historyczna publikacja odpowiedniej serii wolumenu
Aktywność 0DTE|D||Wolumen i serie opcji w dniu wygasania
Implied minus realized dla terminu|A|PLUS_IMPLIED|Krótki indeks wobec wcześniejszych 5 sesji i VIX wobec 20
"""),
    (111, 125, 'Mikrostruktura', 'Kwotowania CFD, opcjonalnie transakcje i arkusz zleceń', """
Spread BID–ASK|F|PLUS_MICRO
Głębokość kwotowań|D||Rozmiary na poziomach księgi
OBI|D||Obustronny arkusz
Nierównowaga kierunku transakcji|D||Wykonane transakcje ze stroną agresora
OFI|D||Zmiany zleceń i transakcji
Toksyczność VPIN|D||Wolumen z klasyfikacją stron
Lambda Kyle’a|D||Podpisany przepływ zrealizowanych transakcji
Niepłynność Amihuda|D||Zweryfikowana wartość transakcji
Spread Rolla|A|PLUS_MICRO|Autokowariancja zmian minutowych ceny środkowej
Udział informacyjny Hasbroucka|D||Równoległe rynki tego samego aktywa
Spread efektywny i zrealizowany|D||Ceny rzeczywistych transakcji i późniejsze kwotowania
Sezonowość śróddzienna|F|PLUS_CLOCK|Otwierająca i końcowa godzina sesji
Harmoniczne pory dnia|A|PLUS_CLOCK|Stała godzina decyzji, harmoniczne tygodnia i miesiąca
Wskaźniki aukcji|D||Publikowane nierównowagi aukcji
Mikrocena i kolejka|D||Rozmiar i kolejność zleceń
"""),
    (126, 140, 'Wiele rynków', 'Indeksy IV innych rynków lub wielowymiarowe zwroty', """
DCC|D||Brak wspólnej macierzy zwrotów bazowych
CCC|D||Brak wielowymiarowych zwrotów bazowych
BEKK|D||Zsynchronizowane zwroty bazowe
GO-GARCH i ICA-GARCH|D||Zwroty bazowe wielu aktywów
Czynnikowy GARCH|D||Historyczna macierz zwrotów
Copula-GARCH|D||Jednoczesne zwroty rynków
Wielowymiarowy HAR|D||Wiele zgodnych szeregów RV
Vector HAR|D||Wiele równoczesnych szeregów RV
Sieciowy HAR|D||Historyczna sieć i wspólne RV
Dynamiczny czynnik zmienności|A|PLUS_NETWORK|Kroczący czynnik zmian indeksów IV
Czynniki PCA|F|PLUS_NETWORK PCR
Czynniki PLS|F|PLS
Sieć Grangera|A|PLUS_NETWORK|Diagnostyka predykcyjna VAR bez testu przyczynowości
Powiązania Diebolda–Yilmaza|F|PLUS_NETWORK|Uogólniona dekompozycja wariancji błędu prognozy w VAR(1) indeksów IV
Regresja z laplasjanem grafu|H
"""),
    (141, 165, 'Klasyczne uczenie', 'Przyczynowe bloki cech CFD i EOD', """
Ridge|M|RIDGE
LASSO|M|LASSO
Elastic Net|M|ENET D_EN
Adaptive LASSO|M|ALASSO
Group LASSO|M|GROUP
Sparse group LASSO|M|SGROUP
Huber|M|HUBER
Las kwantylowy|M|QRFOREST
Random Forest|M|RF D_RF
Extra Trees|M|EXTRA
Gradient boosting|M|GB
XGBoost|M|XGB D_XGB
LightGBM|M|LGB D_LGB
CatBoost|M|CAT D_CAT
k najbliższych sąsiadów|M|KNN D_KNN
Radialna SVR|M|SVR
Liniowa SVR|M|LSVR
Proces Gaussa|M|GP|Jądro Matérna
Kernel Ridge|M|KRIDGE
Regresja PLS|M|PLS
MARS|H
GAM|M|GAM|Addytywna baza splajnowa z karą L2
RuleFit|H
BART|H
Stacked generalization|M|STACK P_STACK
"""),
    (166, 190, 'Modele głębokie', 'Dłuższa historia i niezależna weryfikacja', """
MLP|N
RNN|N
LSTM|N
GRU|N
Kodowanie dwukierunkowe okna przeszłości|N
TCN|N
Przyczynowa sieć typu WaveNet|N
CNN-LSTM|N
Transformer|N
Temporal Fusion Transformer|N
Model inspirowany Informer|N
Model inspirowany PatchTST|N
N-BEATS|N
N-HiTS|N
DeepAR|N
Głęboki model przestrzeni stanów|N
Neural ODE|N
VAE stanu zmienności|N
Autoenkoder odszumiający|N
Sieć mieszanin gęstości|N
Sieć kwantylowa|N
Sieć dystrybucyjna|N
Sieć bayesowska|N
MC dropout|N
Dostrajanie modelu bazowego szeregów|N
"""),
    (191, 205, 'Makro i ekonometria', 'Wcześniejsze zamknięcia oraz archiwalne daty zdarzeń', """
ARIMAX|H
Niespodzianki makro|D||Konsensus zarejestrowany przed publikacją i pierwsze odczyty
MIDAS|M|GMIDAS YMIDAS
Projekcje lokalne|H
VAR|F|PLUS_NETWORK|Kroczący VAR(1) czterech indeksów IV
Bayesowski VAR|H
FAVAR|H
Regresja przestrzeni stanów|M|TVP|Stan współczynników zamrożony na końcu treningu
Dynamiczna regresja Kalmana|T|TVP
Zdarzenia FOMC|F|PLUS_EVENT|Od dnia po komunikacie Fed
Publikacje CPI|F|PLUS_EVENT|Od dnia po publikacji BLS
Publikacje NFP|F|PLUS_EVENT|Od dnia po Employment Situation
EPU i Financial Conditions|D||Brak zweryfikowanych historycznych wersji
Czynniki krzywej rentowności|F|PLUS_RATES|Wcześniejsze obserwacje rentowności USA
ALFRED według dat dostępności|D||Brak tabel vintage przekazanych do badania
"""),
    (206, 220, 'Sygnały i ekonofizyka', 'Okna historyczne M5 lub wcześniejsze poziomy IV', """
Dyskretna transformata falkowa|F|PLUS_DWT
Pakiety falkowe|F|PLUS_PACKET
Ciągła transformata falkowa|F|PLUS_CWT
EMD|H
EEMD|H
VMD|H
Analiza widma osobliwego SSA|F|PLUS_SSA
Hilbert–Huang|H||Użyto jedynie obwiedni Hilberta w bloku Fouriera
Fourier|F|PLUS_FOURIER
STFT|F|PLUS_FOURIER
MF-DFA|A|PLUS_ROUGH|Mała siatka skal w poprzedniej sesji, bez interpretacji przyczynowej
Wykładnik Hursta|F|PLUS_ROUGH RFSV
Kwantyfikacja rekurencji|F|PLUS_RECURRENCE
Macierze losowe|A|PLUS_NETWORK|Próg widmowy Marčenki–Pastura, hipoteza transferowa
Perkolacja i zachowania stadne|H
"""),
    (221, 235, 'Łączenie i kalibracja', 'Chronologiczne predykcje z treningu', """
Równe wagi|M|AVG P_AVG
Odwrotna strata|M|INV
Mediana|M|MED
Średnia obcięta|M|TRIM
Stacking szeregów czasowych|M|STACK P_STACK
Bayesowskie uśrednianie modeli|H
Dynamiczne uśrednianie strat|T|DMA|Zdyskontowana strata, bez pełnego modelu bayesowskiego
Hedge|T|HEDGE
Wagi gradientowe online|T|OGRAD
Wybór ekspertów według stanu|M|GATE P_GATE
Mixture of Experts|M|MIX
Przedział konformalny|P||Oddzielny HAR do 2023 i blok kalibracji 2024
Adaptacyjny przedział konformalny|T||Dostosowanie w 2024, następnie stały próg
Kalibracja izotoniczna|M|ISO
Kalibracja Platta|M|PLATT
"""),
    (236, 250, 'Walidacja', 'Wspólny kalendarz i błędy poza próbą', """
Rosnące okno walk-forward|P
Ruchome okno walk-forward|P||Do 756 sesji
Zagnieżdżona walidacja|P||Wewnętrzne porównanie czterech kar Ridge
Usuwanie nakładających się etykiet|P||Usuwanie niedojrzałych etykiet
Embargo|P||Jedna dodatkowa sesja
Kombinatoryczna purged CV|H||W badaniu głównym zastosowano chronologiczne podziały
Łączenie as-of|P||Daty z opóźnieniem, brak potwierdzenia historycznych rewizji
Bootstrap blokowy|P||Resampling sesji w blokach o losowej długości
Stationary bootstrap|P||Próby sesji przed odrzuceniem niedostępnych etykiet
Diebold–Mariano|P||Jednostronne porównania z HAC
Giacomini–White|P||Warunkowe momenty błędów, dwa instrumenty
SPA|P||Globalny test przewagi z centrowaniem Hansena
Model Confidence Set|P||Statystyka Tmax przy dostępnej liczbie bloków
FDR|P||Benjamini–Yekutieli oraz oddzielnie Holm
White Reality Check|P||Porównanie maksimum wśród wariantów
""")
]


def catalogue():
    rows = []
    for first, last, family, data, text in BLOCKS:
        entries = text.strip().split('\n')
        require(len(entries) == last-first+1, 'RANGE_'+str(first))
        for i, line in enumerate(entries, start=first):
            name, code, references, detail = (line.split('|')+['', ''])[:4]
            status, default = FLAGS[code]
            require(set(references.split()) <= set(CATALOG), 'MODEL_LINK_'+name)
            rows.append(dict(no=f'{i:03d}', name=name, family=family, status=status,
                             ids=references, data=data, note=detail or default))
    require(len(rows) == 250 and [r['no'] for r in rows] == [f'{j:03d}' for j in range(1, 251)]
            and len({r['name'] for r in rows}) == 250, 'CATALOGUE')
    return pd.DataFrame(rows)
