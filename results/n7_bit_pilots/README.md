Form B pilots (worker n7): 2M gradient tokens each, evaluated on the first 60,000 validation / test tokens only.
Direction only; used to choose the code order (frequency), the interpolation constants lam (1, 3, 6) and to see that
the current-token weight sets help. `pilot_b_base` and `pilot_b_c` were run before two changes of parametrisation
(the `depth` family was on by default; state-0 rows were still selected) and with lam = (0.1, 0.3, 0.5).
Decisions were made on the held-out number `heldout_first40k_bits` (first 40,000 validation tokens) in each file's curve.
