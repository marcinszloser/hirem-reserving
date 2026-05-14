
import pandas as pd
import numpy as np

# ============================================================
# Generate input_claims.xlsx – feature-contract compliant
# ============================================================

np.random.seed(42)

rows = []

for claim_id in range(1, 51):  # 50 claims
    n_dev = np.random.randint(2, 7)
    segment = np.random.choice([1, 2, 3])
    claim_type_body = np.random.choice([0, 1])

    incurred = np.random.uniform(20000, 50000)
    cum_paid = 0.0

    prev_cum_paid = np.nan
    prev_incurred = np.nan
    prev_case_reserve = np.nan
    prev_payment_flag = 0
    prev_incurred_change_flag = 0

    for k in range(1, n_dev + 1):

        # payment process
        payment = np.random.gamma(2.0, 3000.0) if np.random.rand() < 0.4 else 0.0
        cum_paid += payment

        # incurred re-estimation
        incurred_change = False
        if np.random.rand() < 0.3:
            new_incurred = max(cum_paid, incurred + np.random.normal(0, 5000))
            incurred_change = new_incurred != incurred
            incurred = new_incurred

        case_reserve = max(0.0, incurred - cum_paid)

        # Model 1 target Y
        if payment == 0 and not incurred_change:
            Y = 0
        elif payment != 0 and not incurred_change:
            Y = 1
        elif payment == 0 and incurred_change:
            Y = 2
        else:
            Y = 3

        close_event = int(case_reserve == 0 and k > 1)

        rows.append({
            "claim_id": claim_id,
            "dev_period": k,

            "cum_paid": round(cum_paid, 2),
            "incurred": round(incurred, 2),
            "case_reserve": round(case_reserve, 2),

            "cum_paid_prev": prev_cum_paid,
            "incurred_prev": prev_incurred,
            "case_reserve_prev": prev_case_reserve,

            "incremental_payment": round(payment, 2),
            "payment_prev": prev_payment_flag,
            "incurred_change_prev": prev_incurred_change_flag,

            "dev_age": k,
            "segment": segment,
            "claim_type_body": claim_type_body,

            "Y": Y,
            "close_event": close_event,
        })

        # update lags
        prev_cum_paid = cum_paid
        prev_incurred = incurred
        prev_case_reserve = case_reserve
        prev_payment_flag = int(payment != 0)
        prev_incurred_change_flag = int(incurred_change)

        if close_event:
            break

df = pd.DataFrame(rows)

# write Excel
output_path = "data/input_claims.xlsx"
df.to_excel(output_path, index=False, sheet_name="training_data")

print("✅ Excel generated:", output_path)
print("Shape:", df.shape)
