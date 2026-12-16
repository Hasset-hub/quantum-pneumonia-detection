# Runs behind the final report (Nov 28, 2026)

One JSON per run (test-set metrics), CPU only, exact local simulator, 3 seeds each.
The quantum runs in `quantum_fixed_enc/`, `sweep_data/` and `sweep_circuit/` used the
[0, pi] angle encoding that is now in `src/qpd/models/quantum_head.py`; `main/` holds the
original encoding. `main_std/` used standardized embeddings. The CSV files are the
aggregated tables used in `report/Project2_Final_Report.pdf`.
