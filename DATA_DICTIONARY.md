# Data Dictionary – pliki Excel

Ten dokument opisuje kolumny w plikach Excel generowanych/wykorzystywanych przez repo.

## A. `data/input_claims.xlsx` (arkusz: `training_data`)

### Identyfikatory / oś czasu
- `claim_id` – identyfikator szkody.
- `dev_period` – okres rozwoju (k).

### Stany finansowe (na koniec okresu k)
- `cum_paid` – skumulowane płatności do końca k.
- `incurred` – incurred (paid + case) do końca k.
- `case_reserve` – rezerwa case na koniec k (zwykle `incurred - cum_paid`, ≥0).

### Lags / historia (k−1)
- `cum_paid_prev` – `cum_paid` z okresu k−1.
- `incurred_prev` – `incurred` z okresu k−1.
- `case_reserve_prev` – `case_reserve` z okresu k−1.

### Zdarzenia / zmienne pomocnicze
- `incremental_payment` – płatność inkrementalna w k (zwykle `cum_paid - cum_paid_prev`).
- `payment_prev` – flaga (0/1) czy w poprzednim okresie była płatność.
- `incurred_change_prev` – flaga (0/1) czy w poprzednim okresie zmienił się incurred.

### Cechy opisowe
- `dev_age` – wiek szkody (często = dev_period).
- `segment` – segment/LOB.
- `claim_type_body` – typ szkody (np. 0/1).

### Cele treningowe
- `Y` – klasa zdarzenia (0: brak zmian, 1: płatność, 2: zmiana incurred, 3: oba).
- `close_event` – zdarzenie zamknięcia (0/1).

## B. `output/predictions_mc.xlsx`

### Arkusz: `simulation_k_plus_1`
- `claim_id`, `dev_period`
- `cum_paid_next` – cum_paid po kroku k→k+1.
- `incurred_next` – incurred po kroku.
- `case_reserve_next` – case reserve po kroku.

### Arkusz: `trace_per_claim`
Jedna linia na szkodę, zawiera:
- prawdopodobieństwa Modelu 1: `p_Y_0..p_Y_3`
- losowanie Modelu 1: `Y_simulated`
- Model 3: `mu_payment` oraz `payment_draw`
- Model 2: `p_positive_payment`, `payment_sign_draw` (gdy model znaku jest aktywny lub deterministyczny)
- Model 5: `mu_incurred`, `incurred_draw` (gdy występuje zmiana)
- Model 4: `p_close`, `close_draw`

## C. `output/reserve_simulation.xlsx` (Excel zarządowy)

### Arkusz: `management_summary`
Wskaźniki portfelowe (case today, ICA BE, delta, kwantyle portfela).

### Arkusz: `reserve_summary`
Tabela portfelowa:
- `case_reserve_portfolio_today` – suma case dziś.
- `ica_be_portfolio` – średnia rezerwy z MC.
- `delta_portfolio_be`, `delta_portfolio_be_pct` – różnice.
- `q50/q75/q90/q95/q99.5_ica_portfolio` oraz odpowiadające delty.

### Arkusz: `claim_reserve_summary`
Per szkoda:
- `case_reserve_today`
- `ica_be_future_paid`
- `delta_be`, `delta_be_pct`
- kwantyle ICA i delty.

### Arkusz: `reserve_comparison`
Posortowane per szkoda porównanie (największe różnice bezwzględne).

### Arkusz: `top_drivers`
Top 10 niedorezerwowanych i top 10 przerezerwowanych szkód.

### Arkusz: `portfolio_bridge`
Prosty „mostek”:
- Case today → +Delta → ICA BE.

### Arkusz: `trace_long` (opcjonalnie)
Surowy trace z symulacji (mc_id, step, Y, payment, cum_paid, incurred, case_reserve, p_close, closed).

