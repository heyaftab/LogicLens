# What the data can establish

## Offline reference tasks

The [Phase 1 catalog](../../results/phase1/dataset_catalog.csv) identifies 12 PMLB Feynman tables used in SRBench, each with 100,000 rows. It records the source URL, features, missingness, target and equation checks. These fixed tables support smooth-function checks with known equations. They cannot answer arbitrary queries. The [archived run](../../results/phase1/reproducibility.json) sampled 1,000 rows per seed (42–44), 80% training and 20% testing, with no independent validation split. Its five models were linear and polynomial regression, tree, forest and PySR. Keep those scores separate from prospective results.

For the update, highlight I.6.2a (one-input Gaussian, local example), I.12.1 (two-input product) and I.15.3x (nonlinear transformation with a restricted square-root domain). Use only recorded feature tuples as the accessible domain. The catalog links upstream data, not a promise that every full table is checked in. No new offline runs are included. A future active comparison would need a pool drawn after reserving separate validation and test rows.

## Synthetic query environments

[Engine definitions](../../business_engines.py) specify deterministic scalar functions. Intervals below are bounds for uniform sampling, with integer endpoints included. The first matching condition wins. **Only the evaluator may use reference conditions or expressions.** These are controlled examples, not industrial records.

Engine | Role | Features and ranges | Branches | Reference routing
---|---|---|---:|---
simple_two_branch | development | amount [0, 200] continuous, customer_type [0, 1] integer | 2 | amount <= 100 → amount > 100
delivery_charge | reserve | weight [0.5, 25] continuous, distance [1, 150] continuous, is_member [0, 1] integer, express [0, 1] integer | 2 | weight <= 2 and distance <= 50 and is_member = 1 → otherwise
ecommerce_discounts | reserve | subtotal [10, 250] continuous, quantity [1, 12] integer, member [0, 1] integer, coupon [0, 1] integer | 3 | member = 1 and subtotal > 100 → quantity >= 5 → otherwise
electricity_billing | evaluation | kwh [10, 600] continuous, peak_hours [0, 12] continuous, tariff [1, 2] continuous, renewable [0, 1] integer | 3 | kwh <= 100 → kwh <= 300 → otherwise
manufacturing_cost | evaluation | quantity [1, 800] continuous, material_cost [2, 15] continuous, labor_hours [1, 40] continuous, machine_hours [1, 20] continuous | 3 | quantity <= 100 → quantity <= 500 → otherwise
subscription_pricing | reserve | seats [1, 50] integer, months [1, 24] integer, tier [0, 2] integer, annual [0, 1] integer | 4 | annual = 1 and months >= 12 and seats >= 20 → annual = 1 and months >= 12 → seats >= 20 → otherwise
shipping_tiers | development | weight [0.5, 40] continuous, distance [1, 200] continuous, express [0, 1] integer, fragile [0, 1] integer | 3 | weight <= 5 → weight <= 20 → otherwise
tax_calculator | evaluation | income [10000, 200000] continuous, dependents [0, 4] integer, filing_status [0, 1] integer, retirement [0, 20000] continuous | 3 | income <= 50000 → income <= 100000 → otherwise
inventory_reorder | evaluation | demand [10, 500] continuous, lead_time [1, 20] continuous, safety_stock [0, 100] continuous, supplier [0, 1] integer | 3 | demand <= 100 → demand <= 300 → otherwise
service_fee | development | hours [1, 80] continuous, complexity [1, 5] integer, rush [0, 1] integer, contract [0, 1] integer | 3 | hours <= 10 → hours <= 40 → otherwise

Development covers simple linear tiers, fees and shipping. Freeze before evaluating continuous tariff changes, inventory square roots, fractional manufacturing costs and progressive taxation. These four test distinct formula families but all use three ordered tiers on one feature. Reserve engines include conjunctions and interactions. Do not generalize to arbitrary control flow, state, noise, time dependence or unseen companies. Prior project exposure makes this a prospective holdout within Phase 5, not a blind external test.

For each engine and fresh seed, generate 5,000 unique unlabeled candidates and separate 10 validation and 100 test rows. Query only the selected candidates. Fit on 190 or 490 rows, use validation for model selection and pruning, and open the test split only after the fitted program is fixed. Hold the split constant across methods and budgets. The ten validation labels are a potential source of unstable selection. Do not use final errors to retune. Reference conditions are for scoring only, even during acquisition. See the [protocol](phase5_protocol.md).
