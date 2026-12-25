# CIRCUIT-MAS v0.7 — Test Report

- **Backend + Historical + UI Regression Suite**:
  `pytest tests/test_cpatv_v0_1.py tests/test_cpatv_v0_2.py tests/test_cpatv_v0_3_app.py tests/test_cpatv_v0_4_ui.py tests/test_cpatv_v0_5_nexus.py tests/test_cpatv_v0_6_api.py tests/test_cpatv_v0_7_observatory.py -v`
  (40 tests total across v0.1–v0.7; verified in final run).
- **Frontend TypeScript & Production Build**:
  `npm run build` (`tsc -b && vite build`) in `frontend/`.
