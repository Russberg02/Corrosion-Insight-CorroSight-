# CorroSight - Pipeline Corrosion Insight

A simple Streamlit calculating tool for burst pressure of corroded subsea pipelines (no machine learning).

- **Code assessment:** ASME B31G (original and modified), DNV-RP-F101 Part B, PCORRC, with ERF and optional corrosion-growth projection.
- **FE results:** burst pressures from the FYP ANSYS study (X52, X60, X65, X80; single, longitudinal-pair and circumferential-pair defects), X60 validated against Al-Owaisi et al. (2018).
- **Code vs FE:** comparison for the single-defect model.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```

Files: `app.py` (UI), `corrosight_core.py` (formulas and FE data), `legacy/app_legacy.py` (previous version).

FYP by Russell Spielberg Richard Liangson, UiTM, supervised by Dr. Adel Aldhahebi.
