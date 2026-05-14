# Individual Claim Reserving (RBNS) – Demo

Ten repo zawiera demonstracyjną implementację podejścia *individual claim reserving* dla szkód RBNS w schemacie krokowym (Modele 1–5) oraz symulacje Monte Carlo.

## 1. Szybki start

1) Umieść dane wejściowe w `data/input_claims.xlsx` (arkusz `training_data`).
2) Skonfiguruj parametry w `src/config.py` (ścieżki plików, tryb uruchomienia, parametry MC).
3) Uruchom:

```powershell
python -m src.run_pipeline
```

W zależności od `RUN_MODE` dostaniesz:
- `output/predictions_mc.xlsx` – one‑step (k→k+1) z trace,
- `output/simulation_raw.pkl` – surowy wynik symulacji (pełna rezerwa, MC),
- `output/reserve_simulation.xlsx` – podsumowanie „zarządowe”.

## 2. Struktura projektu

- `src/config.py` – konfiguracja (ścieżki, parametry, tryby uruchomienia).
- `src/run_pipeline.py` – orkiestracja (trening + one‑step + full reserve).
- `src/train_model.py` – Model 1: zdarzenie Y∈{0,1,2,3}.
- `src/train_payments.py` – Model 2 (znak) + Model 3 (severity płatności).
- `src/train_incurred.py` – Model 5: nowy incurred (gdy następuje zmiana incurred).
- `src/train_closure.py` – Model 4: zamknięcie szkody.
- `src/predict.py` – one‑step MC (k→k+1) + zakładka trace.
- `src/simulate_reserve.py` – silnik pełnej symulacji (multi‑step MC) → surowy `.pkl`.
- `src/outputs/build_management_view.py` – budowa Excela „zarządowego” z surowych wyników.
- `src/data_prep.py` – przygotowanie/uzupełnienie kolumn pochodnych (np. `_prev`, `case_reserve`, `open_k`).
- `src/feature_builder.py` – pomocnicze sprawdzanie i budowa macierzy cech X.

## 3. Tryby uruchomienia

Konfiguracja w `src/config.py`:

- `RUN_MODE = "one_step"` – tylko `predict.py`.
- `RUN_MODE = "full_reserve"` – tylko pełna symulacja + prezentacja.
- `RUN_MODE = "both"` – one‑step + full reserve.

`PIPELINE_CONFIG["train_models"]` steruje tym, czy przed symulacjami trenujemy modele.

## 4. Wyniki (output)

### 4.1 `output/predictions_mc.xlsx`
- `simulation_k_plus_1` – stan po jednym kroku.
- `trace_per_claim` – trace (prawdopodobieństwa + losowania) per szkoda.

### 4.2 `output/simulation_raw.pkl`
Surowy wynik pełnej symulacji MC (do dalszej prezentacji i analiz).

### 4.3 `output/reserve_simulation.xlsx`
Excel „zarządowy” generowany przez `src/outputs/build_management_view.py`.

## 5. Najczęstsze problemy

- **PermissionError na `input_claims.xlsx`**: plik jest otwarty w Excelu (Windows lock). Zamknij Excel i uruchom ponownie.
- **divide by zero w delta%**: występuje, gdy `case_reserve_today=0` dla szkody – procentowej delty nie da się policzyć. W Excelu należy interpretować wtedy deltę kwotową.

