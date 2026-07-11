# ROADMAP — Silnik Win Probability + Impact Attribution (CS2 → Valorant)

> Projekt wakacyjny. Cel nadrzędny: **nauczyć się głęboko i zbudować coś do portfolio, o czym wiem absolutnie wszystko.**
> Nie "przetrenowane w noc". Każda faza ma: (1) źródła do przerobienia PRZED startem, (2) co masz zrozumieć, (3) co zbudować, (4) checkpoint "czy mogę iść dalej".

---

## Idea w jednym zdaniu

Aplikacja, która bierze mecz FPS (demo CS2 albo mecz Valoranta), liczy **skalibrowaną krzywą prawdopodobieństwa wygranej rundy** w czasie, i na jej podstawie robi **atrybucję decyzji** — "to wejście przechyliło rundę +18%", "ten peek kosztował 25%". Jeden silnik, dwa adaptery (CS2 / Valorant), przełącznik trybów w UI.

## Architektura — trzymaj w głowie przez cały czas

```
                 ┌─────────────────────────────────────┐
   demo CS2  ──> │ Adapter CS2  ─┐                      │
                 │               ├─> KANONICZNY STAN ─> RDZEŃ (model win-prob + atrybucja)
  API Valorant ─>│ Adapter VAL  ─┘                      │
                 └─────────────────────────────────────┘
                                                          │
                                                          └─> API (FastAPI) ─> Frontend (przełącznik trybów)
```

**Reguła nadrzędna architektury:** rdzeń NIE wie, z jakiej gry są dane. Zna tylko kanoniczny schemat stanu gry. Adaptery tłumaczą surowe dane gry → kanoniczny schemat. To jest najmocniejszy sygnał inżynierski projektu — buduj pod to od pierwszego dnia.

## Kolejność, której się trzymamy (bez tego projekt się rozjedzie)

1. Schemat kanoniczny projektujesz **wcześnie** (trzyma całą architekturę).
2. Ale przełącznik trybów / dwutrybowe UI budujesz **późno** (inaczej masz pustą fasadę).
3. CS2 robisz od końca do końca (dane → model → ewaluacja → proste UI), **udowadniasz że działa i jest skalibrowane**, DOPIERO POTEM wpychasz Valorant jako drugi adapter.

---

## Stack

- **Rdzeń / dane:** Python, `demoparser2` (lub `awpy`), pandas / polars, numpy
- **Model:** scikit-learn + XGBoost/LightGBM (baseline), PyTorch (model sekwencyjny)
- **Ewaluacja / tracking:** scikit-learn (kalibracja), MLflow lub Weights & Biases
- **App:** FastAPI (backend), React + recharts (frontend), Docker
- **Higiena:** uv (lub poetry), ruff, pytest, pre-commit, GitHub Actions
- **Uwaga sprzętowa (RX 6700 XT / ROCm):** baseline gradient boosting = CPU, śmiga. Model sekwencyjny na danych tabelarycznych jest lekki — pójdzie na ROCm; jak coś nie zaskoczy, fallback na Colab/Kaggle. Nie trenujesz wielkich transformerów, więc AMD tu nie boli.

---

# FAZA 0 — Fundament, higiena repo, schemat kanoniczny

**Czas orientacyjnie:** ~1 tydzień

### Źródła DO PRZEROBIENIA przed startem
1. **Sports win probability — intuicja.** Poczytaj o WPA (Win Probability Added) w sporcie i o "expected points" — koncepcyjnie, nie kod. Szukaj: dokumentacja `nflfastR` (sekcja o EPA/WPA), oraz dowolny dobry artykuł "how win probability models work". Chodzi o intuicję: stan gry → prawdopodobieństwo wyniku, i że różnica tego prawdopodobieństwa między momentami = wartość decyzji.
2. **Analogia szachowa:** pojęcie "centipawn loss" / "win probability" w silnikach szachowych — jak z oceny pozycji robi się prawdopodobieństwo i jak mierzy się jakość ruchu. To dokładnie ten sam pomysł co Twoja atrybucja.
3. **Higiena projektu Pythonowego:** dokumentacja `ruff`, `pytest`, oraz jak działa GitHub Actions (podstawowy workflow CI).

### Co masz ZROZUMIEĆ (nie kod — koncepcje)
- Dlaczego win-prob to problem **klasyfikacji z naciskiem na kalibrację**, a nie "zgadnij zwycięzcę". Różnica między "trafnością" a "skalibrowaną pewnością".
- Czym jest **data leakage** w tym problemie (podpowiedź: dlaczego dzielenie na train/test po rundach zamiast po meczach to katastrofa — pomyśl, zanim zajrzysz do Fazy 2).
- Jak wygląda **kanoniczny stan rundy** — jakie pola są wspólne dla CS2 i Valoranta, a jakie są specyficzne.

### Co zbudować
- Repo z czystą strukturą: `core/` (silnik, agnostyczny), `adapters/` (cs2, valorant), `app/` (później), `tests/`, `notebooks/`.
- CI (ruff + pytest) na GitHub Actions — zielone od pierwszego commita.
- **Definicja kanonicznego schematu stanu gry** (dataclass / pydantic model). To jest kluczowy artefakt tej fazy. Przemyśl: `players_alive_a`, `players_alive_b`, `economy_diff`, `objective_planted` (bomba/spike), `round_time_remaining`, `side`, ... — plus miejsce na pola specyficzne dla gry.

### Checkpoint
- [ ] Umiem wyjaśnić własnymi słowami różnicę: kalibracja vs trafność.
- [ ] Umiem wyjaśnić, czemu split po meczach, nie po rundach.
- [ ] Schemat kanoniczny jest zdefiniowany i uzasadniony — wiem, czemu każde pole tam jest.
- [ ] CI zielone.

---

# FAZA 1 — Dane CS2: parsing i budowa stanu gry

**Czas orientacyjnie:** ~1.5 tygodnia

### Źródła DO PRZEROBIENIA przed startem
1. **`demoparser2`** (repo LaihoE/demoparser) — README + przykłady. Zrozum `parse_ticks` i `parse_event`, jakie pola dostajesz, jak wygląda struktura ticków.
2. **`awpy`** (pnxenopoulos/awpy) — dokumentacja i przykłady analizy dem CS2. Nawet jeśli wybierzesz demoparser2 jako główny, awpy pokazuje, jak myśleć o danych CS.
3. Skąd wziąć dema: publiczne dema z HLTV / matchmaking / FACEIT. Ustal, na jakiej puli meczów budujesz zbiór.

### Co masz ZROZUMIEĆ
- Co to jest **tick**, tickrate, i jak z sekwencji ticków wyłuskać stan rundy w danym momencie.
- Które eventy Cię interesują: `round_start`, `round_end`, `player_death`, `bomb_planted`, `bomb_defused`, zmiany ekonomii.
- Jak z surowych ticków **agregujesz** stan: ilu żywych po każdej stronie, wartość ekwipunku, czy bomba leży, ile czasu zostało.

### Co zbudować
- **Adapter CS2:** surowe dema → lista snapshotów w kanonicznym schemacie. Każdy snapshot = stan gry w jakimś momencie + etykieta (czy strona wygrała tę rundę).
- Strategia próbkowania: co ile ticków robisz snapshot (np. co 1 s? na każdym evencie? — uzasadnij wybór).
- EDA: rozkłady cech, sanity checki (czy przy 5v0 strona faktycznie prawie zawsze wygrywa? jak nie — masz błąd w adapterze).

### Checkpoint
- [ ] Adapter zamienia demo na tabelę snapshotów bez błędów na kilku meczach.
- [ ] Sanity check przechodzi: skrajne stany dają sensowne wyniki historyczne.
- [ ] Rozumiem każdą kolumnę w moim zbiorze i skąd się wzięła.

---

# FAZA 2 — Baseline + harness ewaluacyjny (KONCEPCYJNIE NAJWAŻNIEJSZA FAZA)

**Czas orientacyjnie:** ~2 tygodnie

> Tu żyje prawdziwa nauka ML. Nie spiesz się. Model budujesz PO harnessie ewaluacji, nie odwrotnie.

### Źródła DO PRZEROBIENIA przed startem
1. **Kalibracja modeli:** dokumentacja scikit-learn "Probability calibration" (reliability diagrams, `calibration_curve`, Platt/isotonic). To fundament.
2. **Metryki prawdopodobieństwa:** **Brier score**, **log loss** — czym się różnią, co mierzą, czemu accuracy jest tu złą metryką. (scikit-learn docs + dowolne rzetelne wyjaśnienie Brier score.)
3. **Gradient boosting:** dokumentacja XGBoost lub LightGBM — podstawy, nie tuning na tym etapie.
4. Prior art: poszukaj istniejących prób "CS:GO / CS2 win probability" (są artykuły i projekty) — przeczytaj, jak inni definiowali cechy i gdzie robili błędy.

### Co masz ZROZUMIEĆ
- **Reliability diagram**: jak czytać, czemu model może mieć wysokie AUC i być źle skalibrowany jednocześnie.
- **Brier score = kalibracja + refinement** — czemu ta dekompozycja ma znaczenie.
- Dlaczego **split po meczach** (grupowy) jest jedynym poprawnym — i jak leakage zawyża wyniki, jak tego nie zrobisz.
- Co to jest **baseline** i czemu bez niego liczby modelu nic nie znaczą.

### Co zbudować
- **Harness ewaluacji NAJPIERW:** split po meczach (`GroupKFold` po `match_id`), funkcje liczące log loss, Brier, AUC, i rysujące reliability diagram. To infrastruktura, której użyjesz do końca projektu.
- **Baseline gradient boosting** (XGBoost/LightGBM) na cechach ze snapshotów.
- Zmierz. Narysuj reliability diagram. Skalibruj (isotonic/Platt) jeśli trzeba. Zapisz wyniki w MLflow/W&B.

### Checkpoint
- [ ] Mam działający, powtarzalny harness ewaluacji ze splitem grupowym.
- [ ] Umiem przeczytać swój reliability diagram i powiedzieć, gdzie model kłamie o pewności.
- [ ] Mam liczby baseline'u (log loss, Brier, AUC) — punkt odniesienia dla wszystkiego dalej.
- [ ] Umiem wyjaśnić, czemu mój split nie ma leakage.

---

# FAZA 3 — Model sekwencyjny (krzywa, nie migawki)

**Czas orientacyjnie:** ~2 tygodnie

### Źródła DO PRZEROBIENIA przed startem
1. **PyTorch** — oficjalny tutorial (podstawy: dataset, dataloader, pętla treningowa). Jeśli nie robiłeś pętli treningowej ręcznie — tu się tego nauczysz.
2. **Modele sekwencyjne:** intuicja LSTM/GRU (dowolny rzetelny materiał, np. "Understanding LSTMs" Colaha) oraz alternatywnie mały Transformer encoder do sekwencji.
3. **Kalibracja sieci neuronowych:** Guo et al. 2017, "On Calibration of Modern Neural Networks" — kluczowy paper, pokazuje że nowoczesne sieci są ŹLE skalibrowane i wprowadza temperature scaling. To bezpośrednio Twój problem.

### Co masz ZROZUMIEĆ
- Czemu runda to **sekwencja** stanów, a nie zbiór niezależnych migawek — i co model sekwencyjny łapie, czego boosting nie łapie (momentum, tempo rozwoju rundy).
- **Temperature scaling** — czemu sieci trzeba kalibrować po treningu i jak to zrobić.
- Jak porównać uczciwie: model sekwencyjny vs baseline na TYM SAMYM splicie i metrykach.

### Co zbudować
- Dataset sekwencyjny: runda = sekwencja snapshotów → predykcja krzywej win-prob w czasie.
- LSTM/GRU (albo mały Transformer) w PyTorch. Ręcznie napisana pętla treningowa.
- Temperature scaling na końcu. Porównanie z baseline'em przez harness z Fazy 2.

### Checkpoint
- [ ] Model sekwencyjny trenuje się stabilnie, krzywa loss zbiega.
- [ ] Porównałem go z baseline'em uczciwie — wiem, czy i o ile jest lepszy (także w kalibracji, nie tylko AUC).
- [ ] Umiem wyjaśnić temperature scaling i pokazać reliability diagram przed/po.

---

# FAZA 4 — Atrybucja / Impact (TWIST — serce projektu)

**Czas orientacyjnie:** ~1.5 tygodnia

### Źródła DO PRZEROBIENIA przed startem
1. **WPA (Win Probability Added)** — jak w sporcie liczy się wkład zdarzenia jako różnicę win-prob przed/po. Wróć do materiałów z Fazy 0, teraz z nastawieniem "jak to policzyć".
2. **Rozumowanie kontrfaktyczne (lekko)** — intuicja "co by było gdyby", bez wchodzenia w ciężką teorię przyczynowości. Chodzi o interpretację skoku krzywej jako wartości/kosztu decyzji.

### Co masz ZROZUMIEĆ
- Że **skok krzywej win-prob po zdarzeniu = wartość tego zdarzenia** (WPA). To cały pomysł.
- Ograniczenia interpretacji: to korelacja stanu z wynikiem, nie czysta przyczynowość — bądź uczciwy w README, to podnosi wiarygodność projektu.
- Jak agregować: per-gracz, per-runda → "najgorsza decyzja rundy", "najlepszy clutch".

### Co zbudować
- Warstwa atrybucji: dla każdego zdarzenia licz Δ win-prob.
- Detekcja: największe pozytywne/negatywne skoki → highlighty ("to wejście: +18%").
- Agregacje: ranking clutchy, "worst decision" per gracz.

### Checkpoint
- [ ] Dla przykładowej rundy generuję sensowne highlighty, które zgadzają się z intuicją gracza.
- [ ] Umiem wytłumaczyć, czemu to WPA, i gdzie leży granica interpretacji (korelacja vs przyczyna).

---

# FAZA 5 — Adapter Valorant (moment prawdy: czy silnik generalizuje)

**Czas orientacyjnie:** ~1.5 tygodnia

### Źródła DO PRZEROBIENIA przed startem
1. **Riot Games API** — oficjalna dokumentacja developera (rejestracja klucza, endpointy meczowe, rate limity). Zrozum, jakie dane meczowe realnie dostajesz.
2. **Nieoficjalne API (henrikdev)** — dokumentacja, jako alternatywa / uzupełnienie do danych meczowych Valoranta.
3. Przypomnienie ograniczeń (ustalone wcześniej): **NIE parsujesz `.dem` Valoranta** — to zamknięty format, rabbit-hole. Pracujesz na danych event/API: wynik rundy, timeline zabójstw, ekonomia, spike.

### Co masz ZROZUMIEĆ
- Że dane Valoranta są **grubsze** (event-level, bez ticków) — jak zmapować je na TEN SAM kanoniczny schemat.
- Czego się traci (pozycje, gładka krzywa) i czego nie (etykieta wyniku rundy, timeline żywych, ekonomia).
- Confoundery agentów/utility — czemu Valorant jest trudniejszy do czystego modelowania i jak to uczciwie zaznaczyć.

### Co zbudować
- **Adapter Valorant:** dane API → kanoniczny schemat. Ten sam rdzeń, zero zmian w modelu — to jest cały sens.
- Ewaluacja na Valorancie tym samym harnessem. Uczciwy raport: gdzie silnik generalizuje, gdzie nie.

### Checkpoint
- [ ] Ten sam rdzeń liczy win-prob dla Valoranta bez modyfikacji silnika.
- [ ] Mam uczciwe porównanie CS2 vs Valorant i wiem, co ograniczenia danych robią z jakością.

---

# FAZA 6 — Aplikacja (warstwa dostarczania)

**Czas orientacyjnie:** ~2 tygodnie

### Źródła DO PRZEROBIENIA przed startem
1. **FastAPI** — oficjalny tutorial (endpointy, upload pliku, async, response models).
2. **React** — podstawy jeśli trzeba, + **recharts** do krzywej win-prob.
3. **Docker** — jak skonteneryzować backend + model; multi-stage build.

### Co masz ZROZUMIEĆ
- Czemu **backend robi ciężką robotę** (parsing, model), a przeglądarka tylko pokazuje — i czemu czysto-przeglądarkowa wersja odpada (binarny parsing, klucz API, CORS).
- Że **przełącznik trybów CS2/Valorant to cienka warstwa nad adapterami** — dodajesz go TERAZ, na końcu, bo oba adaptery już istnieją.

### Co zbudować
- FastAPI: endpoint "wrzuć demo CS2" / "podaj match ID Valorant" → raport (krzywa win-prob + highlighty).
- React + recharts: krzywa rundy, highlighty, przełącznik trybów.
- Docker compose. (Opcjonalnie deploy na hosting — live demo w README to złoto.)

### Checkpoint
- [ ] Wrzucam demo w przeglądarce i dostaję raport z krzywą i highlightami.
- [ ] Przełącznik trybów działa i pod spodem to ten sam silnik.
- [ ] Wszystko wstaje z `docker compose up`.

---

# FAZA 7 — Domknięcie portfolio

**Czas orientacyjnie:** ~1 tydzień (rozłożone, rób po drodze)

### Co zbudować
- **README** z narracją: problem → architektura game-agnostic → walidacja na CS2 → transfer na Valorant → kalibracja → atrybucja. Diagram architektury. GIF/wideo z demo.
- **Model card:** dane, cechy, metryki, kalibracja, ograniczenia (uczciwie — to buduje wiarygodność).
- Testy (pytest) na adapterach i rdzeniu, CI zielone.
- Krótki writeup/blog "czego się nauczyłem" — świetne na rozmowie.

### Checkpoint końcowy
- [ ] Umiem obronić KAŻDĄ decyzję projektu (czemu ten split, czemu kalibracja, czemu ten model).
- [ ] Ktoś z zewnątrz odpala demo w minutę.
- [ ] Wiem o tym projekcie absolutnie wszystko.

---

## Realizm harmonogramu

Sumarycznie ~12–13 tygodni z zapasem. Wakacje bywają krótsze i życie się wtrąca, więc priorytety, gdyby czasu brakło:

**MUST (rdzeń, który sam się broni jako projekt ML):** Fazy 0–4 na CS2. To już jest pełnowartościowy projekt: skalibrowany model win-prob + atrybucja, z ewaluacją.
**SHOULD:** Faza 5 (Valorant) — to ona daje historię "game-agnostic engine", najmocniejszy punkt.
**NICE:** Faza 6 pełne UI + deploy. Jak czasu mało — proste Streamlit UI zamiast React+FastAPI i tak wystarczy na demo.

Nie poświęcaj głębi Faz 2–3 (kalibracja, ewaluacja) na rzecz ładniejszego UI. Substancja > fasada. Zawsze.