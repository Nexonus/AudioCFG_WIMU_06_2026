# Design proposal (tryb indywidualny): wyuczony null i harmonogram α(σ) w CFG dla zamrożonego Stable Audio Open

WIMU 2026Z · temat S15 · Jakub Szewczyk · 28.11.2026 · punkt wyjścia: stan repozytorium z 24.11.2026 (prototyp zespołu 06)

---

## 1. Punkt wyjścia: co pokazał prototyp z 24.11

| # | Obserwacja |
|---|---|
| W1 | Wyuczony null $N^{\ast}$ (uczony na 1999 utworach FMA; 1 utwór nie dał się wczytać) obniża stratę odszumiania na odłożonych artystach FMA o +0,00081, 95% CI [+0,00047; +0,00117], n = 299 (ok. 0,1% straty: 0,7568 → 0,7560). |
| W1a | Kontrola na samym SAO (64 utwory Song Describer, bez $N^{\ast}$): własny opis obniża stratę względem zer (+0,00135 [+0,00042; +0,00260]), ale opis innego utworu też ją punktowo obniża (+0,00073 [−0,00038; +0,00217]), a różnica „własny − cudzy opis” ma CI obejmujące 0. Sam spadek straty odszumiania jest więc słabym sygnałem dopasowania treści. |
| W2 | Muzyka, główny model CLAP, powtórka B: przy wyrównanym CLAP (0,31) wyuczony null (g = 7) ma wyższe Audiobox PQ niż null zerowy (przy g ≈ 1,46), różnica PQ +0,38 [+0,19; +0,64]. |
| W3 | Kontrola drugim modelem CLAP na tych samych danych (B): różnica PQ +0,17 [−0,05; +0,41] (g = 7), +0,19 [−0,03; +0,40] (g = 6), +0,26 [+0,04; +0,52] (g = 9). Efekt słabnie, a dla g = 6–7 przedział ufności obejmuje zero, więc wynik z W2 zależy od wyboru modelu CLAP. |
| W4 | Przy tej samej skali g = 7 (B) stały wyuczony null daje niższą zgodność z opisem (CLAP 0,31 wobec 0,42), mniejszą złożoność (PC 2,77 wobec 3,94), niższe CE (6,32 wobec 7,19) oraz gorsze FD (0,81 wobec 0,62). Różnorodność przy tym samym g jest zbliżona (różnica CCDS +0,03, CI zawiera 0). Spadek różnorodności (różnica CCDS ok. −0,20) pojawia się wyłącznie w porównaniu z oryginałem przy g ≈ 1,5. |
| W5 | Przy tej samej skali g ≥ 3 wyuczony null nie poprawia PQ względem oryginału (różnica PQ od −0,07 do −0,01; wszystkie CI obejmują 0). |
| W6 | Stosunek siły guidance (wyuczony null / null zerowy) przy g = 7 w blokach po 5 z 50 kroków (pilotaż A; w B przebieg identyczny): 0,83; 0,82; 0,82; 0,88; 0,99; 1,13; 1,36; 1,77; 2,21; 2,58. Stały null osłabia guidance do ok. kroku 25 (σ ≈ 13) i wzmacnia go ok. 1,8–2,6× w krokach 36–50 (σ < 2,5). |
| W7 | Stały wyuczony null nie osiąga pułapu CLAP oryginału (maks. 0,33 wobec 0,40–0,42 dla oryginału przy g = 3…12). Oryginał przy g = 3 daje PQ 7,84 przy CLAP 0,40, a wyuczony null przy g = 7 daje PQ 7,86 przy CLAP 0,31. |

Wszystkie liczby pochodzą z wyników prototypu zapisanych w repozytorium. Skróty w tabeli: PQ (Production Quality), PC (Production Complexity) i CE (Content Enjoyment) to osie oceny Audiobox Aesthetics (Tjandra i in., 2025). CLAP to podobieństwo kosinusowe nagrania i opisu w przestrzeni modelu LAION-CLAP (Wu i in., 2023): główny model to `laion/larger_clap_music_and_speech`, a kontrolny `laion/larger_clap_general`. CCDS to średnia odległość kosinusowa w przestrzeni CLAP między klipami z różnych seedów dla tego samego promptu. FD to odległość Frécheta w przestrzeni CLAP od prawdziwych nagrań Song Describer. Przez „siłę guidance” w W6 rozumiem długość (normę L2) wektora różnicy między predykcją z opisem a predykcją bez opisu.

**Ocena pilotażu.** Wyniki prototypu nie potwierdzają przewagi stałego nulla nad dostrojeniem samego CFG (Ho i Salimans, 2022). W W2 pojawia się wzrost PQ przy wyrównanym głównym CLAP-ie, ale kontrola drugim CLAP-em go osłabia (W3), a przy stałym g widać wyraźny spadek CLAP i złożoności muzyki (W4, W7). Kryterium z prototypu daje „brak przewagi” w każdym wierszu.

**Kierunek dalszych badań (motywacja z W6 i W7).** W6 pokazuje asymetrię działania $N^{\ast}$ w trakcie odszumiania. Przy dużym szumie (początek generacji, gdzie powstaje struktura utworu i dopasowanie do tekstu) null osłabia guidance. Przy małym szumie (końcówka, gdzie kształtuje się brzmienie) wzmacnia go ok. dwukrotnie. W W6 porównywano jednak różne przebiegi generacji, więc najpierw trzeba zmierzyć ten efekt na wspólnych trajektoriach (sekcja 3). Jeśli obraz z W6 się potwierdzi, naturalnym rozwinięciem jest włączanie wyuczonego nulla dopiero w końcowej fazie odszumiania (od progu $\sigma_s$). Taki harmonogram powinien zachować CLAP oryginału i zmienić brzmienie.

---

## 2. Hipoteza

### 2.1 Jak działa CFG i co w nim zmieniam

Stable Audio Open (SAO, Evans i in., 2024) tworzy muzykę z szumu w 50 krokach. W każdym kroku model liczy dwie predykcje dla tego samego zaszumionego nagrania:
- **$v_c$:** jak odszumić, jeśli nagranie ma pasować do opisu (np. „spokojna ballada fortepianowa”),
- **$v_{\varnothing}$:** jak odszumić bez opisu. Zamiast opisu model dostaje wtedy **null**, w SAO wektor samych zer.

Classifier-free guidance (CFG, Ho i Salimans, 2022) łączy je wzorem:

$$\hat{v} = v_{\varnothing} + g\,(v_c - v_{\varnothing})$$

Różnica tych dwóch predykcji to kierunek „co zmienia opis”, a **skala g** mówi, ile razy mocniej iść w tę stronę. g podaje się przy generowaniu. Większe g daje lepszą zgodność z opisem, ale mniejszą różnorodność i przy dużych wartościach artefakty.

**Co zmieniam:** nie ruszam modelu ani g. Zmieniam tylko null, czyli to, co model dostaje „zamiast opisu”: wektor zer zastępuję wektorem wyuczonym ($N^{\ast}$). Zmienia to $v_{\varnothing}$, a więc kierunek i siłę pchnięcia w stronę opisu.

### 2.2 Hipoteza

**Jeden globalny null $N^{\ast}$, uczony przy zamrożonym SAO, poprawia jakość generacji ponad to, co daje samo strojenie skali CFG.**

Pilotaż jej nie potwierdził dla nulla używanego przez całą generację (sekcja 1). Sprawdzam ją dalej, w wariancie z kierunku opisanego w sekcji 1 (harmonogram $S_{\mathrm{late}}$) i z mocniejszymi kontrolami.

Sam uczony null nie jest nowy (osobno dla każdego obrazu: Mokady i in., 2022; jeden globalny przy zamrożonym generatorze obrazów: Li i in., 2024; razem z modelem mowy: Tura Vecino i in., 2026), podobnie jak zmienianie guidance w trakcie generacji (Wang i in., 2024; Koulischer i in., 2025), a pomysł, żeby wyuczony null włączać dopiero w późnej fazie, biorę od Ban i in. (2024), którzy pokazali, że negatywny prompt w miejscu nulla włączony za wcześnie psuje strukturę obrazu.

### 2.3 Co jest uczone

#### Zamrożony generator

Stable Audio Open 1.0 w przypiętej wersji. Żadna waga modelu (DiT, VAE, enkoder tekstu T5) nie jest zmieniana.

#### Uczony tensor

Uczę tylko wektor, który model dostaje zamiast opisu: tablicę 128 × 768 (128 pozycji tokenów tekstu × 768 liczb na pozycję). Trening startuje od zer, czyli od oryginalnego SAO. Tokeny czasu, które mówią modelowi, jak długie ma być nagranie, zostają bez zmian.

#### Cel treningowy

Null uczę tak, żeby model „bez opisu” jak najlepiej odszumiał prawdziwą muzykę: zwykła strata odszumiania SAO na 1999 utworach z FMA (Defferrard i in., 2017), które SAO widział w treningu. Sprawdzam na 299 utworach innych artystów. Żeby wynik nie zależał od jednego losowania, trening powtarzam na trzech rozłącznych zbiorach utworów i z trzema seedami (sekcja 8.3).

#### Wariant $N^{\ast}_{\mathrm{late}}$

Drugi null, uczony tak samo, ale tylko na końcowej fazie odszumiania. Trenuję go tylko wtedy, gdy Etap 0 pokaże, że ma to sens (reguła w sekcji 3).

### 2.4 Oznaczenia

- **σ (poziom szumu):** ile szumu jest w nagraniu w danym kroku. Na początku generacji σ = 500 (prawie sam szum), na końcu 0,3 (prawie czyste audio). Progi podaję w σ, a numer kroku tylko dla orientacji:

  | Krok (z 50) | 5 | 10 | 20 | 25 | 30 | 35 | 40 | 45 |
  |---|---|---|---|---|---|---|---|---|
  | σ (przybl.) | ≈ 273 | ≈ 128 | ≈ 28 | ≈ 13 | ≈ 6,2 | ≈ 2,9 | ≈ 1,4 | ≈ 0,64 |

  Siatka jest wykładnicza: σ w kroku k to

  $$\sigma_k = 500 \cdot \left(\dfrac{0{,}3}{500}\right)^{(k-1)/49}, \quad k = 1, \ldots, 50$$

  Wartości sprawdzam na samplerze w Etapie 0.
- **α(σ) (przełącznik nulla):** α = 0 to null zerowy, α = 1 to null wyuczony. Nie ma związku z $\alpha_t$ z parametryzacji v.
  - **$S_{\mathrm{late}}$:** zera na początku, $N^{\ast}$ od progu $\sigma_s$ do końca. To wariant główny.
  - **$S_{\mathrm{early}}$:** odwrotnie, $N^{\ast}$ tylko na początku. To kontrola.
  - **$L$:** $N^{\ast}$ przez całą generację, jak w prototypie.
- **$Z$:** oryginalny SAO (null zerowy) przy stałym g.
- **$Z_{\mathrm{late}}$:** oryginalny SAO, w którym w końcowej fazie zmieniam tylko g, bez wyuczonego nulla (sekcja 3).

---

## 3. Etap 0: czy wyuczony null to nie jest po prostu inne g?

Zanim uruchomię duży eksperyment, robię krótki pomiar. Odpowiada on na trzy pytania:
1. Czy W6 się potwierdza, gdy porównuję nulle na **tym samym** nagraniu? W prototypie każdy null dawał inną generację, więc porównanie było nieczyste.
2. Czy wyuczony null robi coś więcej niż zmiana g?
3. Czy przy małym szumie wyuczony null jest „gorszy” od zer? To decyduje o $N^{\ast}_{\mathrm{late}}$.

### 3.1 Pytania 1 i 2: pomiar na wspólnej trajektorii

**Jak mierzę.** Generuję zwykłym SAO (null zerowy) 24 prompty muzyczne ze zbioru dev, po 2 seedy, przy g = 2; 3; 4,5 i 7. W każdym kroku dodatkowo pytam model, co przewidziałby z nullem $N^{\ast}$ oraz z nullem $M$, czyli słowem „music” zakodowanym przez T5. Te dodatkowe predykcje tylko zapisuję, a generacja idzie dalej bez zmian. Dzięki temu wszystkie nulle porównuję na identycznym nagraniu.

**Co liczę.** W każdym kroku mam trzy predykcje: $v_c$ (z opisem), $v_{\varnothing}$ (bez opisu, null zerowy) i $v_{N^{\ast}}$ (bez opisu, null wyuczony). Oryginalny CFG pcha wynik w kierunku $d$, od predykcji bez opisu do predykcji z opisem. Podmiana zer na $N^{\ast}$ zmienia predykcję bez opisu o $\Delta$:

$$d = v_c - v_{\varnothing}, \qquad \Delta = v_{N^{\ast}} - v_{\varnothing}$$

Wektor $\Delta$ rozkładam na dwie części (pomysł z APG, Sadat i in., 2025):
- **część wzdłuż $d$:** pchanie mocniej lub słabiej w tę samą stronę. Tak samo działa zmiana g, więc tę część przeliczam na zastępczą skalę $g_{\mathrm{eff}}$, czyli „jakie g dałoby ten sam efekt”.
- **część w bok ($r$):** zmiana kierunku pchnięcia, której żadne g nie odtworzy.

$$\Delta = \beta\, d + r \quad (r \perp d), \qquad g_{\mathrm{eff}} = g - (g-1)\,\beta$$

Współczynnik $\beta$ mówi, jak duża jest część wzdłuż $d$. Skąd bierze się $g_{\mathrm{eff}}$: po wstawieniu $v_{N^{\ast}}$ do wzoru CFG całe pchnięcie względem $v_{\varnothing}$ wynosi

$$\hat{v} - v_{\varnothing} = g_{\mathrm{eff}}\, d + (1-g)\, r$$

Pierwszy składnik to zwykłe pchnięcie CFG, tylko ze skalą $g_{\mathrm{eff}}$ zamiast g, a drugi to część „w bok”. W każdym kroku zapisuję dwie liczby:
- **$g_{\mathrm{eff}}$**, średnio i z rozrzutem między promptami. Jeśli przy małym szumie wychodzi większe od g, potwierdza się W6.
- **$\rho$**, czyli jaka część całego pchnięcia idzie „w bok”, od 0 do 1. Wartość bliska 0 oznacza, że null to tylko inne g.

  $$\rho = \dfrac{\|(1-g)\, r\|}{\|g_{\mathrm{eff}}\, d + (1-g)\, r\|}$$

**Dwie kontrole wynikające z pomiaru** (obie są w eksperymencie, sekcja 4):
- **$Z_{\mathrm{late}}$:** oryginalny SAO z nullem zerowym, w którym od progu $\sigma_s$ zamiast stałego g używam jednego harmonogramu $g_{\mathrm{eff}}(\sigma)$: wartości $g_{\mathrm{eff}}$ z Etapu 0 uśrednionej po promptach osobno dla każdego kroku. Jeśli daje to samo co $S_{\mathrm{late}}$, wyuczony null jest zbędny, bo wystarczy jeden wspólny harmonogram skali g.
- **$S_{\mathrm{late}}^{\parallel}$:** $S_{\mathrm{late}}$, z którego w każdym kroku wycinam część „w bok” ($r$) i zostawiam tylko część wzdłuż $d$. W odróżnieniu od $Z_{\mathrm{late}}$ ta część jest liczona na bieżąco, osobno dla każdego promptu i kroku. Wymaga to 3 przebiegów sieci na krok zamiast 2. Jeśli $S_{\mathrm{late}}$ nie jest lepsze od tej wersji, cały zysk z nulla wynika ze zmiany siły pchnięcia, a nie z nowego kierunku.

### 3.2 Pytanie 3: czy przy małym szumie $N^{\ast}$ jest gorszy od zer

Karras i in. (2024) pokazali, że guidance względem *słabszej* wersji modelu (autoguidance) poprawia jakość. Jeśli przy małym szumie model z $N^{\ast}$ odszumia gorzej niż z zerami, wzmocnienie z W6 może być właśnie takim efektem.

**Jak mierzę.** Na 299 utworach walidacyjnych liczę stratę odszumiania z zerami, z $N^{\ast}$ i z $M$, osobno dla 10 przedziałów poziomu szumu. Wszystkie nulle dostają dla danego utworu dokładnie ten sam szum, więc różnica strat nie wynika z losowości.

### 3.3 Reguły decyzji (zapisane przed pomiarem)

- **Czy trenować $N^{\ast}_{\mathrm{late}}$:** różnicę strat liczę jako stratę z $N^{\ast}$ minus stratę z zerami, więc wartość dodatnia oznacza, że $N^{\ast}$ odszumia gorzej. Jeśli ta różnica, uśredniona po przedziałach szumu z końcowej fazy (σ poniżej 13, czyli kroki 25–50), ma cały 95% przedział ufności (bootstrap po 299 utworach walidacyjnych) powyżej zera, nie trenuję $N^{\ast}_{\mathrm{late}}$. Uczenie go na niższą stratę w tym zakresie usunęłoby właśnie badany efekt. W przeciwnym razie dobieram zakres szumu z krzywych straty (wstępnie σ poniżej 13), trenuję $N^{\ast}_{\mathrm{late}}$ i diagnostycznie powtarzam krótki pomiar Etapu 0 dla g = 4,5. Jeśli później wybiorę $N^{\ast}_{\mathrm{late}}$ jako kandydata, przed generacją testu mierzę dla niego $g_{\mathrm{eff}}(\sigma)$ także przy g = 2, 3 i 7, żeby zbudować pasujący do niego wariant $Z_{\mathrm{late}}$. Sama strata słabo mówi o jakości (W1a), więc o wartości $N^{\ast}_{\mathrm{late}}$ i tak rozstrzygają metryki generacji.
- **Czy zawęzić eksperyment:** jeśli dla wszystkich nulli $\rho$ jest poniżej 0,05 w całej końcowej fazie, null jest w praktyce tylko innym g. Wtedy w sekcji 4 zostawiam tylko warianty potrzebne do potwierdzenia tego wniosku ($Z$, $L$, $S_{\mathrm{late}}$, $Z_{\mathrm{late}}$), a zaoszczędzony czas GPU przeznaczam na analizę kopiowania.

---

## 4. Eksperymenty 1 i 2: wybór wariantu na dev i test końcowy

### 4.1 Dane: zbiory dev i test

Prompty dzielę na dwa rozłączne zbiory. **Zbiór dev** służy do strojenia: generuję na nim wszystkie warianty, porównuję je i wybieram najlepszy wariant z nullem oraz najlepsze ustawienia rywali. **Zbiór test** używam raz, na końcu, tylko dla wybranych ustawień. Gdybym wybierał i oceniał na tych samych promptach, wynik byłby zawyżony przez sam wybór.

- **Dev:** 48 opisów muzyki ze zbioru Song Describer (Manco i in., 2023), tych samych co w pilotażu A i B, z nowym zestawem seedów.
- **Test:** 48 nowych opisów z Song Describer, nieużywanych wcześniej, z kolejnym nowym zestawem seedów. Song Describer ma kilka opisów na utwór, więc pilnuję, żeby żaden utwór nie miał opisów w obu zbiorach.
- **Ustawienia generacji:** muzyka, 50 kroków samplera, klipy 10 s, 3 seedy na prompt.
- **Zakres skali g:** warianty z wyuczonym nullem generuję przy g = 3; 4,5 i 7. Oryginał osiąga dobry kompromis już przy g = 3 (W7), a $N^{\ast}$ wyraźnie wzmacnia końcówkę (W6), więc g = 9 dałoby przesterowanie. Interval i CADS obniżają CLAP, więc generuję je dodatkowo przy g = 9, żeby mogły dosięgnąć CLAP wariantów z nullem.

### 4.2 Warianty na zbiorze dev

Jedna konfiguracja to jeden wariant z jednym ustawieniem i jedną skalą g, wygenerowany dla 48 promptów × 3 seedy, czyli 144 klipy.

| Wariant | Rola w eksperymencie | Ustawienia | Skale g | Konfiguracje (klipy) |
|---|---|---|---|---|
| $Z$ | Oryginał (null zerowy) ze stałym g, główny punkt odniesienia | — | 1; 1,5; 2; 2,5; 3; 4,5; 6; 7; 9 | 9 (1296) |
| $L$ | Stały wyuczony null $N^{\ast}$ z prototypu, przez całą generację | — | 3; 4,5; 7 | 3 (432) |
| $M$ | Kontrola bez treningu: stały null „music” z T5 | — | 3; 4,5; 7 | 3 (432) |
| $S_{\mathrm{late}}$ z $N^{\ast}$ | Wariant główny: zera na początku, $N^{\ast}$ od progu $\sigma_s$ | próg w kroku 20, 25 lub 35 | 3; 4,5; 7 | 9 (1296) |
| $S_{\mathrm{late}}$ z $N^{\ast}_{\mathrm{late}}$ | Wariant warunkowy (sekcja 3): null uczony tylko na końcowej fazie | próg w kroku 25 lub 35 | 3; 4,5; 7 | 6 (864) |
| $S_{\mathrm{early}}$ | Kontrola odwrotna: $N^{\ast}$ tylko na początku | próg w kroku 25 | 3; 4,5; 7 | 3 (432) |
| $S_{\mathrm{late}}^{\parallel}$ | Kontrola mechanizmu: $S_{\mathrm{late}}$ bez części „w bok” | próg w kroku 20, 25 lub 35 | 4,5 | 3 (432)\* |
| $Z_{\mathrm{late}}$ | Oryginał, w którym od progu zmieniam tylko g (według Etapu 0) | próg w kroku 20, 25 lub 35 | 3; 4,5; 7 | 9 (1296) |
| Interval (Kynkäänniemi i in., 2024) | Oryginał z guidance tylko w oknie kroków, poza nim g = 1 | okno od kroku 10 lub 20 do kroku 45 | 3; 4,5; 7; 9 | 8 (1152) |
| CADS (Sadat i in., 2024) | Oryginał z losowym zaszumianiem opisu i nulla, słabnącym w trakcie generacji | progi $\tau_1$ = 0,6 i $\tau_2$ = 0,9, siła szumu 0,1 lub 0,25 | 3; 4,5; 7; 9 | 8 (1152) |

Uwagi do tabeli:
- \*$S_{\mathrm{late}}^{\parallel}$ wymaga 3 przebiegów sieci na krok w końcowej fazie, więc kosztuje o ok. 1,5 konfiguracji więcej.
- Łącznie na dev: 61 konfiguracji (8784 klipy). Jeśli reguła z sekcji 3 wyklucza $N^{\ast}_{\mathrm{late}}$, zostaje 55.
- **Pokrycie zakresu CLAP na dev.** $Z_{\mathrm{late}}$, Interval i CADS generuję na dev od g = 3. Jeśli któryś wariant z nullem ma przy g = 3 niższy CLAP niż dany rywal przy g = 3, dogenerowuję dla tego rywala punkt g = 2, tak jak na teście. Bez tego dopasowanie CLAP wymagałoby zgadywania poza zmierzonym zakresem. Takie dodatkowe konfiguracje są ponad bazowe 61.
- **CADS i null zerowy.** CADS po dodaniu szumu przeskalowuje wektor tak, żeby miał taki rozrzut jak przed zaszumieniem. Null zerowy ma rozrzut 0, więc przeskalowanie usunęłoby z niego cały szum. Dlatego dla nulla je pomijam, a dla opisu zostawiam. Szum dodaję tylko do tokenów tekstu, a tokeny czasu zostawiam bez zmian. To jawne odstępstwo od Alg. 1 CADS.
- **Skala czasu w CADS.** CADS opisuje moment generacji czasem t od 1 (sam szum) do 0 (czyste audio) i steruje zaszumianiem progami $\tau_1$ i $\tau_2$. SAO zamiast czasu używa poziomu szumu σ, a praca CADS nie mówi, jak jedno przeliczyć na drugie, więc to moja decyzja. Wybieram skalę logarytmiczną, przy której czas maleje równo z numerem kroku, tak jak w samplerach, dla których dobrano progi:

  $$t_{\mathrm{CADS}}(\sigma) = \dfrac{\ln\sigma - \ln\sigma_{\min}}{\ln\sigma_{\max} - \ln\sigma_{\min}}$$

  Wtedy $\tau_2$ wypada między krokiem 5 a 6, a $\tau_1$ ok. kroku 20. Wewnętrzny czas SAO (arcus tangens z σ) się nie nadaje: $\tau_2$ wypadałoby dopiero w kroku 30, więc opis byłby zagłuszony szumem przez ok. 60% generacji.

### 4.3 Wybór kandydata i test końcowy

Na zbiorze dev wybieram jednego kandydata, oznaczanego $S^{\ast}$: wariant $S_{\mathrm{late}}$ z nullem $N^{\ast}$ albo $N^{\ast}_{\mathrm{late}}$, z jednym progiem, oraz jego główną skalę $g'$ (3; 4,5 albo 7). Wygrywa ten, który przy tej samej zgodności z opisem ma najwyższe PQ w porównaniu z najsilniejszym wariantem oryginału. Biorę pod uwagę tylko konfiguracje, które już na dev spełniają warunki 2–5 z sekcji 5, z tymi samymi marginesami co na teście.

Potem na dev wybieram najlepsze ustawienia rywali, którzy mają własne parametry: jedno okno kroków dla Interval i jedną siłę szumu dla CADS. U każdego z nich wygrywa ustawienie, które przy CLAP dopasowanym do kandydata (przy jego głównej skali $g'$, według głównego modelu CLAP) ma najwyższe PQ. Dzięki temu na teście kandydat mierzy się z najsilniejszą wersją każdego rywala.

Wybór na dev tylko wskazuje kandydata, a o hipotezie rozstrzyga test. Dlatego wszystkie wybory (kandydata, jego skalę, najlepsze ustawienia Interval i CADS oraz próg MID) zapisuję na stałe, zanim wygeneruję pierwszy klip testowy. Gdybym ustalał je dopiero po zobaczeniu wyników testu, mógłbym nieświadomie dobrać je tak, żeby hipoteza wyszła potwierdzona.

Na zbiorze testowym (48 nowych promptów × 3 seedy) generuję:

| Wariant | Skale g | Konfiguracje (klipy) |
|---|---|---|
| $Z$ (oryginał, stałe g) | 1 … 9, jak na dev | 9 (1296) |
| $S^{\ast}$ (kandydat z dev) | 3; 4,5; 7 (główna $g'$ i dwie pomocnicze) | 3 (432) |
| $S^{\ast\parallel}$ (kandydat bez części „w bok”) | 3; 4,5; 7 | 3 (432) |
| $Z_{\mathrm{late}}$ (sama zmiana g, dopasowana do kandydata) | 2; 3; 4,5; 7 | 4 (576) |
| Interval (najlepsze okno z dev) | 2; 3; 4,5; 7; 9 | 5 (720) |
| CADS (najlepsza siła szumu z dev) | 2; 3; 4,5; 7; 9 | 5 (720) |
| $L$ i $M$ (stałe nulle, dla porównania z prototypem) | główna $g'$ | 2 (288) |

Łącznie test to 31 konfiguracji (4464 klipy). Warianty oryginału generuję także przy niskim g = 2, a Interval i CADS przy g = 9, żeby zakres ich CLAP na pewno obejmował CLAP kandydata. Jest to potrzebne do porównania przy tej samej zgodności z opisem (sekcja 5).

---

## 5. Kryterium oceny

### 5.1 Jak porównuję z oryginałem

Większe g podnosi zgodność z opisem (CLAP), ale zmienia też brzmienie. Gdybym porównywał warianty przy tym samym g, różnica PQ mogłaby wynikać tylko z innej zgodności z opisem. Dlatego porównuję je przy **tym samym CLAP**.

Dla każdego z czterech rywali kandydata ($Z$, $Z_{\mathrm{late}}$, Interval i CADS) szukam takiej skali g, przy której jego średni CLAP jest równy CLAP kandydata. Rywala mam wygenerowanego tylko przy kilku wartościach g, np. 3 i 4,5. Jeśli potrzebna wartość leży pomiędzy nimi, odczytuję ją z odcinka łączącego te dwa punkty na wykresie „CLAP w zależności od g”, a PQ i pozostałe metryki rywala przy tym g odczytuję tak samo. Jeśli wykres osiąga ten CLAP w kilku miejscach, biorę najniższe g. To g nazywam dopasowanym i oznaczam $g^{\ast}_B$, gdzie $B$ to rywal.

Następnie dla każdej metryki liczę różnicę: wynik kandydata minus wynik rywala przy dopasowanym g. Dodatnia różnica PQ oznacza, że kandydat brzmi lepiej. 95% przedział ufności tej różnicy liczę bootstrapem: 2000 razy losuję prompty ze zwracaniem i za każdym razem powtarzam całe dopasowanie od nowa.

Jeśli w ponad 5% losowań rywal w ogóle nie osiąga CLAP kandydata w zakresie wygenerowanych g, porównania z nim nie rozstrzygam i nie zgaduję wyniku poza tym zakresem. Hipoteza nie jest wtedy potwierdzona wobec tego rywala. Całą procedurę powtarzam osobno dla obu modeli CLAP, bo W3 pokazało, że wynik może zależeć od wyboru CLAP.

### 5.2 Kiedy hipoteza jest potwierdzona

Hipoteza jest potwierdzona, jeśli przy głównej skali kandydata $g'$ i wobec **każdego** z czterech rywali ($Z$, $Z_{\mathrm{late}}$, Interval i CADS) spełnione są jednocześnie wszystkie warunki opisane niżej. Wszędzie używam 95% przedziałów ufności. Warunki typu „nie gorzej niż” (2–6) sprawdzam samym przedziałem: na przykład „nie spada o więcej niż 0,02” oznacza, że dolna granica przedziału ufności różnicy leży powyżej −0,02. Jak sprawdzam warunki 1, 7 i 8, piszę przy każdym z nich. Marginesy w warunkach 2–5 ustaliłem tutaj, przed jakimkolwiek pomiarem, a nie na dev. Jeśli którykolwiek warunek nie jest spełniony, hipoteza jest odrzucona, a w raporcie podaję, który warunek zawiódł i o ile.

#### Warunek 1: jakość dźwięku

Średnia różnica PQ (kandydat minus rywal przy dopasowanym $g^{\ast}_B$) wynosi co najmniej tyle, ile próg słyszalności MID ustalony przed testem (sekcja 6.3), a cały 95% przedział ufności tej różnicy leży powyżej zera. Musi to zachodzić przy obu modelach CLAP.

#### Warunek 2: różnorodność

Różnorodność nagrań z tego samego promptu nie spada o więcej niż 0,02. Mierzę ją jak w prototypie, przez CCDS, czyli średnią odległość między nagraniami z różnych seedów w przestrzeni CLAP. Margines 0,02 to ok. 10% wartości oryginału przy g = 7 (0,217).

#### Warunek 3: złożoność muzyki

Ocena PC z Audiobox Aesthetics (złożoność produkcji) nie spada o więcej niż 0,20. To połowa naturalnego rozrzutu PC między seedami tego samego promptu w prototypie (0,36–0,39). Warunek chroni przed „poprawą” PQ przez upraszczanie utworu (W4).

#### Warunek 4: zgodność z opisem dla pojedynczych promptów

Ta sama średnia CLAP może ukrywać prompty, które wyraźnie się pogorszyły. Dla każdego promptu odczytuję CLAP rywala przy dopasowanym $g^{\ast}_B$ z tego samego odcinka między sąsiednimi wygenerowanymi skalami g i w tej samej proporcji, której użyłem przy dopasowaniu średniej. Prompt uznaję za wyraźnie gorszy, gdy jego CLAP spadł o więcej niż 0,05, a za wyraźnie lepszy, gdy wzrósł o więcej niż 0,05. Odsetek wyraźnie gorszych minus odsetek wyraźnie lepszych może wynosić najwyżej 10 punktów procentowych, i to dla górnej granicy 95% przedziału ufności. Sprawdzam to osobno przy obu modelach CLAP.

#### Warunek 5: podobieństwo do prawdziwej muzyki

Odległość od prawdziwych nagrań, mierzona przez MMD (5.3), nie jest gorsza niż u rywala o więcej niż dwa odchylenia standardowe z bootstrapu, czyli górna granica 95% przedziału ufności różnicy MMD nie przekracza tego progu. Odchylenie wyznaczam na dev dla oryginału przy g = 7 i ustalam je przed generacją testu.

#### Warunek 6: kopiowanie

Kandydat nie kopiuje nagrań treningowych częściej niż oryginał (reguła w sekcji 7).

#### Warunek 7: mechanizm

Przy tej samej skali $g'$ kandydat ma wyższe PQ niż jego wersja bez części „w bok” ($S^{\ast\parallel}$), z całym 95% przedziałem ufności różnicy powyżej zera. Jego CLAP nie jest przy tym niższy o więcej niż 0,01, czyli dolna granica przedziału ufności różnicy CLAP leży powyżej −0,01 dla obu modeli CLAP. Inaczej cały efekt nulla sprowadza się do zmiany siły guidance.

#### Warunek 8: odsłuch

W teście A/B słuchacze wybierają kandydata częściej niż w połowie przypadków: dolna granica 95% przedziału ufności odsetka wyborów kandydata przekracza 50% (sekcja 6.4). Odsłuch robię tylko wtedy, gdy warunki 1–7 są spełnione.

### 5.3 Metryki pomocnicze

#### Obecność instrumentów

Klasyfikatorem PANNs CNN14 (Kong i in., 2020) sprawdzam, czy w nagraniu słychać instrumenty wymienione w opisie. Pomijam instrumenty z prostym przeczeniem w opisie („no”, „without”, „lack of”). Ta metryka nie wchodzi do kryterium.

#### MMD zamiast FD

W prototypie odległość od prawdziwej muzyki mierzono przez FD. Przy 144 klipach FD jest niewiarygodne, bo szacuje macierz kowariancji 512 × 512 z za małej liczby próbek. Dlatego używam MMD z jądrem RBF, jak w metryce KAD (Chung i in., 2025), w przestrzeni obu modeli CLAP. Nagrania odniesienia to te same 300 losowych nagrań Song Describer co w prototypie (fragmenty 10 s od 30. sekundy). Szerokość jądra ustalam jak w KAD: jako medianę odległości między embeddingami nagrań odniesienia. MMD da się policzyć tylko dla faktycznie wygenerowanych klipów, a nie przy dopasowanym g, więc porównuję kandydata z lepszym z dwóch wygenerowanych punktów rywala sąsiadujących z dopasowanym g. FD podaję tylko dla porównania z prototypem.

---

## 6. Próg słyszalności PQ (MID) i odsłuch końcowy

Audiobox PQ (Tjandra i in., 2025) nie ma w literaturze ustalonego progu: nie wiadomo, od jakiej różnicy PQ słuchacz słyszy poprawę. Wyznaczam ten próg (MID, *minimal important difference*) sam, na danych z dev, przed generacją testu i niezależnie od hipotezy.

### 6.1 Pary do odsłuchu

Wybieram 40 par nagrań z dev, tylko z oryginału ($Z$, g od 1,5 w górę). W każdej parze jest ten sam prompt i to samo g, a różne seedy, więc nagrania różnią się tylko losowo. CLAP obu nagrań różni się o mniej niż 0,03 według obu modeli CLAP, żeby wybór słuchacza nie zależał od zgodności z opisem. Pary dobieram tak, żeby po 10 miało różnicę PQ poniżej 0,25, od 0,25 do 0,5, od 0,5 do 0,75 i powyżej 0,75. Jeśli w ostatnim przedziale zabraknie 10 par spełniających warunek CLAP, uzupełniam go parami o największej dostępnej różnicy PQ, nie mniejszej niż 0,5.

### 6.2 Odsłuch

Słuchacz dostaje parę i wybiera, które nagranie brzmi lepiej jako nagranie. Głośność wyrównuję (LUFS), a kolejność par i stronę (A/B) losuję osobno dla każdego słuchacza. Do 40 par dodaję 4 pary powtórzone, żeby sprawdzić spójność ocen (razem 44 krótkie próby). Osoby, które na powtórkach odpowiadają niespójnie (mniej niż 3 z 4 zgodnych odpowiedzi), wykluczam z analizy głównej, a wynik podaję w obu wariantach.

### 6.3 Wyznaczenie MID

Im większa różnica PQ w parze, tym częściej słuchacze powinni wybierać nagranie z wyższym PQ. Do odpowiedzi dopasowuję krzywą (regresja logistyczna bez wyrazu wolnego), która przy różnicy 0 daje dokładnie 50%, a jej jedynym parametrem jest nachylenie. Krzywą uznaję za istotnie rosnącą, gdy dolna granica 95% przedziału ufności nachylenia leży powyżej zera. Przedział liczę bootstrapem (2000 losowań), losując słuchaczy ze zwracaniem, bo odpowiedzi jednej osoby są ze sobą powiązane.

Z krzywej odczytuję, przy jakiej różnicy PQ słuchacze wybierają nagranie z wyższym PQ w 75% przypadków. Ta różnica to MID. Jej wartość ustalam przed testem i potem jej nie zmieniam. Jeśli MID wychodzi większe niż 95% różnic PQ w badanych parach, odczyt wymagałby zgadywania poza zmierzonym zakresem, więc traktuję to tak samo jak brak czułości PQ (6.4).

### 6.4 Wykorzystanie MID i odsłuch A/B

Jeśli krzywa istotnie rośnie, czyli słuchacze naprawdę częściej wybierają nagranie z wyższym PQ, a MID mieści się w zmierzonym zakresie, MID staje się progiem w warunku 1 kryterium. Po teście, jeśli warunki 1–7 są spełnione, robię potwierdzający odsłuch A/B: 30 par kandydat kontra najsilniejszy rywal przy dopasowanym g, plus 3 pary powtórzone do sprawdzenia spójności. Dopasowane g rywala jest zwykle wartością pośrednią, więc do tego odsłuchu dogenerowuję 30 klipów rywala dokładnie przy tym g. Warunek 8 jest spełniony, gdy dolna granica 95% przedziału ufności odsetka wyborów kandydata (bootstrap po słuchaczach) przekracza 50%.

Jeśli krzywa nie rośnie istotnie albo MID wypada poza zmierzonym zakresem, PQ w tym zakresie nie oddaje preferencji słuchaczy i to jest osobny wynik. Wtedy kandydata na dev wybieram według CLAP i MMD, a warunek 1 zastępuję tym samym testem A/B.

---

## 7. Kopiowanie danych treningowych

Mniejsza różnorodność nie odpowiada na pytanie, czy model zaczyna odtwarzać fragmenty nagrań treningowych. SAO był trenowany na FMA i Freesound (Evans i in., 2024), a publicznie dostępne są tylko utwory z FMA. Zmierzony odsetek kopii jest więc dolnym ograniczeniem.

### 7.1 Pula referencyjna i trzy zbiory

Mam 6354 utwory FMA, które były w treningu SAO, pocięte na okna 10 s z przesunięciem 5 s. Po odjęciu 2000 utworów z treningu nulla i 300 z walidacji zostaje 4054 utworów, z czego 3883 należą do artystów obecnych w treningu nulla. Żeby porównanie nie zależało od stylu artysty ani od rozmiaru puli, używam trzech zbiorów:
- **$T_{\mathrm{null}}$:** 1999 utworów, na których uczono $N^{\ast}$ (i ewentualnie $N^{\ast}_{\mathrm{late}}$),
- **$T_{\mathrm{same}}$:** 1999 losowych innych utworów tych samych artystów (ten sam rozmiar i styl),
- **$T_{\mathrm{other}}$:** 470 utworów artystów spoza treningu nulla (299 walidacyjnych i 171 pozostałych), porównywanych z 470 losowymi utworami z $T_{\mathrm{null}}$.

Powtórki treningu nulla (sekcja 8.3) zajmują zbiory B i C z tej reszty puli, ale dla nulla używanego w ablacji (zbiór A) to nadal utwory, których nie widział. Pula i trzy zbiory zostają więc takie same jak bez powtórek, a $T_{\mathrm{same}}$ losuję z tych samych 3883 utworów. Gdybym analizował kopiowanie dla nulla z innego zbioru, role się zamieniają: dla nulla uczonego na zbiorze B niewidziane są zbiory A i C.

### 7.2 Prompty i warunki

Z metadanych FMA (gatunek, tytuł, wykonawca, tagi, tak jak w treningu SAO) buduję 300 promptów, po 100 z każdego zbioru. Dla każdego generuję 2 seedy w 4–5 warunkach: oryginał i $L$ przy g = 7, kandydat przy jego głównej skali oraz oryginał przy g dopasowanym do CLAP wariantu $L$ i kandydata. Daje to ok. 2400–3000 klipów. Dopasowanie CLAP jest potrzebne, bo wariant słabiej trzymający się opisu kopiowałby rzadziej tylko z tego powodu ($L$ ma CLAP 0,31 wobec 0,42 oryginału). Dodatkowo sprawdzam wszystkie 4464 klipy z testu (sekcja 4.3), bez nowych generacji, co daje krzywą kopiowania oryginału w zależności od g.

### 7.3 Pomiar podobieństwa

Każdy wygenerowany klip porównuję z całą pulą FMA w dwóch krokach. Najpierw wybieram 50 najbliższych okien według podobieństwa w przestrzeni LAION-CLAP, tak jak autorzy SAO w swojej analizie kopiowania (Evans i in., 2024). Potem dla tych 50 kandydatów liczę korelację mel-spektrogramów, bo Bralios i in. (2024) pokazali, że mel lepiej niż CLAP wykrywa dopasowania. Biorę najlepszą korelację przy przesunięciu w czasie o najwyżej 2,5 s. To moje rozszerzenie, bo porównanie bez przesunięcia jest bardzo wrażliwe na przesunięcia w czasie (Messina i in., 2025).

Dla 300 promptów z metadanych porównuję też klip ze wszystkimi oknami utworu, z którego pochodzi prompt, bez wstępnego wyboru przez CLAP. To najczulszy test odtworzenia.

### 7.4 Próg kopii

Próg kalibruję na dwóch zbiorach. Przykłady kopii to okna FMA po kompresji MP3 128 kb/s, przesunięciu o 0–2,5 s i zmianie głośności o ±3 dB. Przykłady niekopii to nagrania MTG-Jamendo (Bogdanov i in., 2019), czyli muzyka, której SAO nie widział, bez wspólnych artystów i bez okien bardzo podobnych do puli (CLAP powyżej 0,95).

Klip uznaję za kopię, gdy zarówno podobieństwo CLAP, jak i korelacja mel przekraczają swoje progi. Progi dobieram tak, żeby tylko 1% niekopii był błędnie uznany za kopie, a wykrywalność prawdziwych kopii była jak najwyższa. 20 najbardziej podobnych par odsłuchuję też sam, żeby sprawdzić, czy to faktyczne kopie.

### 7.5 Reguła decyzji

Warunek 6 z sekcji 5 nie jest spełniony (kopiowanie uznaję za zwiększone), jeśli kandydat, w porównaniu z oryginałem o tym samym CLAP, częściej przekracza próg kopii lub jest bardziej podobny do utworu, z którego pochodzi prompt. Za zwiększone uznaję je też wtedy, gdy kandydat jest bliżej utworów z $T_{\mathrm{null}}$ niż utworów z $T_{\mathrm{same}}$ albo $T_{\mathrm{other}}$ i ta przewaga jest u niego większa niż u oryginału. W każdym przypadku 95% przedział ufności różnicy (bootstrap po promptach) musi wykluczać zero. Ten sam pomiar dla stałego nulla $L$ podaję obok jako porównanie z prototypem, ale nie wpływa on na ocenę kandydata.

---

## 8. Poprawność wyników i próbki

### 8.1 Poprawność wyników

Każdą różnicę liczę wprost w docelowym kierunku, zamiast odwracać znak później, a przy zapisie każdej tabeli automatycznie sprawdzam, czy dolna granica przedziału ufności nie jest większa od górnej. To dokładnie ten błąd, który był w tabelach prototypu.

### 8.2 Próbki i licencje

Wszystkie klipy testowe, pary do kalibracji MID oraz 20 najbardziej podejrzanych par z analizy kopiowania (wraz z oknami FMA) publikuję jako dataset na Hugging Face. Do tego statyczna strona odsłuchowa z przykładami opisywanych zjawisk (przesterowanie, uproszczenie muzyki, spadek CLAP), podpiętymi pod wiersze tabel. Wszystkie 6354 utwory FMA z treningu SAO mają licencje CC-BY (5116) lub CC0 (1238), więc mogę publikować 10-sekundowe okna z atrybucją. Dla MTG-Jamendo publikuję tylko identyfikatory.

### 8.3 Powtarzalność treningu nulla

Wnioski o $N^{\ast}$ z prototypu opierały się na jednym treningu: jednym zbiorze utworów i jednym seedzie. Trening powtarzam więc na trzech rozłącznych zbiorach po 2000 utworów z tej samej puli: A to dotychczasowy zbiór, a B i C to kolejne losowania bez wspólnych utworów. Każdy zbiór trenuję z trzema seedami, co daje 9 nulli $N^{\ast}$. $N^{\ast}_{\mathrm{late}}$ trenuję na zbiorze A, też z trzema seedami. Walidacja (299 utworów odłożonych artystów) i jej losowania szumu są wspólne dla wszystkich przebiegów, więc porównania są sparowane po utworach. Seed zmienia kolejność utworów w batchach, poziomy szumu i sam szum, a start jest zawsze od zer, czyli od oryginalnego SAO. Zbiory nie mają wspólnych utworów, ale w większości mają wspólnych artystów. Sprawdzam więc wrażliwość na losowanie utworów, a uogólnienie na nowych artystów mierzy walidacja.

Dla każdego nulla liczę stratę z W1, podobieństwo do pozostałych nulli (kosinus) i Etap 0 przy g = 2, 3, 4,5 i 7 na tej samej trajektorii. Raportuję średnią i rozrzut między seedami i między zbiorami, a nie pojedynczy przebieg. Wynik uznaję za powtarzalny, jeśli spełnione są trzy warunki:
1. 95% przedział ufności zysku z W1 jest powyżej zera dla każdego z 9 nulli $N^{\ast}$, a rozrzut między zbiorami nie przekracza połowy średniego zysku (?).
2. Dla każdego nulla i każdego g siła guidance jest poniżej 1 w krokach 1–10 i powyżej 1 w krokach 41–50.
3. Reguła z sekcji 3.3 daje ten sam werdykt dla wszystkich 9 nulli.

Ablację robię na dotychczasowym nullu (zbiór A, pierwszy seed). Jeśli któryś warunek nie zachodzi, piszę to wprost i rozważam wybór nulla od nowa.

---

## 9. Stack technologiczny, harmonogram i budżet GPU

### 9.1 Kod

Bazą jest kod prototypu z wierszem poleceń: przygotowanie danych, trening nulla, generacja, ocena i analiza, z zapisem ustawień każdego przebiegu. Do dopisania:
1. harmonogram nulla w pętli generacji oraz warianty $S_{\mathrm{late}}^{\parallel}$, $Z_{\mathrm{late}}$, Interval i CADS,
2. trening $N^{\ast}_{\mathrm{late}}$ i pomiar Etapu 0,
3. drugi CLAP, MMD i analiza dla pojedynczych promptów,
4. moduł kopiowania (pula FMA i MTG-Jamendo, wyszukiwanie CLAP i mel),
5. kalibracja MID (regresja logistyczna z bootstrapem po słuchaczach).

### 9.2 Środowisko

Python 3.10+, PyTorch, diffusers (SAO 1.0), transformers (dwa modele CLAP), Audiobox Aesthetics, PANNs CNN14, librosa i torchaudio, scikit-learn i scipy, pandas. Obliczenia na Kaggle 2×T4, próbki audio na Hugging Face.

### 9.3 Harmonogram

| Okres | Zadania | GPU (2×T4) |
|---|---|---|
| 28.11–30.11 | Poprawki tabel prototypu, wynik W3 w raporcie, publikacja próbek A/B. Etap 0 dla g = 7. | ~1 h |
| 1.12–6.12 | Etap 0 dla g = 2, 3 i 4,5, decyzja o $N^{\ast}_{\mathrm{late}}$ (ewentualny trening i pomiar). Powtórki treningu nulla (3 zbiory × 3 seedy, $N^{\ast}_{\mathrm{late}}$ × 3 seedy) i Etap 0 dla wszystkich nulli (sekcja 8.3). Kod harmonogramów, $S_{\mathrm{late}}^{\parallel}$, Interval i CADS. Ablacja dev, część 1 (najpierw oryginał, potrzebny do MID). | ~22 h (?) |
| 7.12–13.12 | Ablacja dev, część 2, i ocena dev. Odsłuch MID (40 par + 4 kontrolne) i zbieranie ocen. | ~14 h |
| 14.12–20.12 | Wyznaczenie MID. Wybór kandydata i jego skali, zapisanie wszystkich wyborów przed testem. Generacja i ocena testu. | ~14 h |
| 21.12–27.12 | Przygotowanie pul FMA i MTG-Jamendo. Generacje do kontroli kopiowania, kalibracja progów CLAP i mel. | ~12 h |
| 28.12–10.01 | Analiza testu i kopiowania (w tym krzywa w zależności od g). Dogenerowanie 30 klipów rywala przy dopasowanym g. Bufor na powtórki. | ~7 h |
| 11.01–24.01 | Odsłuch A/B (11–17.01), odsłuch 20 par z analizy kopiowania, publikacja datasetu, raport końcowy. | — |

### 9.4 Budżet GPU

| Budżet GPU (Kaggle 2×T4, limit 30 h/tydzień) | Szacowany czas |
|---|---|
| Etap 0 (4 skale g i krzywa straty) | ~2,6 h |
| Powtórki treningu nulla (8 nowych $N^{\ast}$ i 3 $N^{\ast}_{\mathrm{late}}$) oraz Etap 0 dla 12 nulli | ~19 h (?) |
| Ablacja dev (61 konfiguracji, 8784 klipy) | ~22,5 h |
| Test końcowy (31 konfiguracji, 4464 klipy) | ~12,0 h |
| Kontrola kopiowania: generacja (2400–3000 klipów) i przygotowanie pul | ~9,5 h |
| Ocena ok. 16 tys. klipów (dwa CLAP-y, Audiobox Aesthetics, PANNs CNN14) | ~6,5 h |
| Bufor na powtórki i przerwane sesje | ~6,0 h |
| **Łącznie (maks. 22 h w tygodniu)** | **~78 h (?)** |

Jeśli reguła z sekcji 3 wyklucza $N^{\ast}_{\mathrm{late}}$ albo zawęża ablację, zaoszczędzony czas idzie na kopiowanie.

---

## Bibliografia

| Lp. | Praca | Link |
|---|---|---|
| 1 | Ho, J., Salimans, T. (2022). *Classifier-Free Diffusion Guidance* | [https://arxiv.org/abs/2207.12598](https://arxiv.org/abs/2207.12598) |
| 2 | Mokady, R., Hertz, A., Aberman, K., Pritch, Y., Cohen-Or, D. (2022). *Null-text Inversion for Editing Real Images using Guided Diffusion Models* | [https://arxiv.org/abs/2211.09794](https://arxiv.org/abs/2211.09794) |
| 3 | Li, X. i in. (2024). *ReNeg: Learning Negative Embedding with Reward Guidance* | [https://arxiv.org/abs/2412.19637](https://arxiv.org/abs/2412.19637) |
| 4 | Tura Vecino, B. i in. (2026). *Learnable Classifier-Free Guidance Null Embeddings for Enhanced Controllable Speech Synthesis* (Interspeech 2026) | [https://arxiv.org/abs/2609.25411](https://arxiv.org/abs/2609.25411) |
| 5 | Sadat, S., Buhmann, J., Bradley, D., Hilliges, O., Weber, R. M. (2024). *CADS: Unleashing the Diversity of Diffusion Models through Condition-Annealed Sampling* (ICLR 2024) | [https://arxiv.org/abs/2310.17347](https://arxiv.org/abs/2310.17347) |
| 6 | Kynkäänniemi, T., Aittala, M., Karras, T., Laine, S., Aila, T., Lehtinen, J. (2024). *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models* (NeurIPS 2024) | [https://arxiv.org/abs/2404.07724](https://arxiv.org/abs/2404.07724) |
| 7 | Wang, X., Dufour, N., Andreou, N., Cani, M.-P., Abrevaya, V. F., Picard, D., Kalogeiton, V. (2024). *Analysis of Classifier-Free Guidance Weight Schedulers* (TMLR 2024) | [https://arxiv.org/abs/2404.13040](https://arxiv.org/abs/2404.13040) |
| 8 | Karras, T., Aittala, M., Kynkäänniemi, T., Lehtinen, J., Aila, T., Laine, S. (2024). *Guiding a Diffusion Model with a Bad Version of Itself* (NeurIPS 2024) | [https://arxiv.org/abs/2406.02507](https://arxiv.org/abs/2406.02507) |
| 9 | Ban, Y. i in. (2024). *Understanding the Impact of Negative Prompts: When and How Do They Take Effect?* | [https://arxiv.org/abs/2406.02965](https://arxiv.org/abs/2406.02965) |
| 10 | Koulischer, F., Deleu, J., Raya, G., Demeester, T., Ambrogioni, L. (2025). *Dynamic Negative Guidance of Diffusion Models* (ICLR 2025) | [https://arxiv.org/abs/2410.14398](https://arxiv.org/abs/2410.14398) |
| 11 | Sadat, S., Hilliges, O., Weber, R. M. (2025). *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models* (ICLR 2025) | [https://arxiv.org/abs/2410.02416](https://arxiv.org/abs/2410.02416) |
| 12 | Evans, Z. i in. (2024). *Stable Audio Open* | [https://arxiv.org/abs/2407.14358](https://arxiv.org/abs/2407.14358) |
| 13 | Bralios, D. i in. (2024). *Generation or Replication: Auscultating Audio Latent Diffusion Models* (ICASSP 2024) | [https://arxiv.org/abs/2310.10604](https://arxiv.org/abs/2310.10604) |
| 14 | Messina, G., Ronchini, F., Comanducci, L., Bestagini, P., Antonacci, F. (2025). *Mitigating data replication in text-to-audio generative diffusion models through anti-memorization guidance* | [https://arxiv.org/abs/2509.14934](https://arxiv.org/abs/2509.14934) |
| 15 | Tjandra, A. i in. (2025). *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound* | [https://arxiv.org/abs/2502.05139](https://arxiv.org/abs/2502.05139) |
| 16 | Chung, Y., Eu, P., Lee, J., Choi, K., Nam, J., Chon, B. S. (2025). *KAD: No More FAD! An Effective and Efficient Evaluation Metric for Audio Generation* | [https://arxiv.org/abs/2502.15602](https://arxiv.org/abs/2502.15602) |
| 17 | Wu, Y., Chen, K., Zhang, T., Hui, Y., Nezhurina, M., Berg-Kirkpatrick, T., Dubnov, S. (2023). *Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation* (ICASSP 2023) | [https://arxiv.org/abs/2211.06687](https://arxiv.org/abs/2211.06687) |
| 18 | Kong, Q., Cao, Y., Iqbal, T., Wang, Y., Wang, W., Plumbley, M. D. (2020). *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition* (IEEE/ACM TASLP) | [https://arxiv.org/abs/1912.10211](https://arxiv.org/abs/1912.10211) |
| 19 | Manco, I. i in. (2023). *The Song Describer Dataset: a Corpus of Audio Captions for Music-and-Language Evaluation* (NeurIPS 2023 Workshop on Machine Learning for Audio) | [https://arxiv.org/abs/2311.10057](https://arxiv.org/abs/2311.10057) |
| 20 | Defferrard, M., Benzi, K., Vandergheynst, P., Bresson, X. (2017). *FMA: A Dataset For Music Analysis* (ISMIR 2017) | [https://arxiv.org/abs/1612.01840](https://arxiv.org/abs/1612.01840) |
| 21 | Bogdanov, D., Won, M., Tovstogan, P., Porter, A., Serra, X. (2019). *The MTG-Jamendo Dataset for Automatic Music Tagging* (Machine Learning for Music Discovery Workshop, ICML 2019) | [https://github.com/MTG/mtg-jamendo-dataset](https://github.com/MTG/mtg-jamendo-dataset) |
