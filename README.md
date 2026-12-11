# Campus Recruitment Analysis (DBMS + ML)

End-to-end analysis of 5,000 engineering campus placement records using a normalized 3NF SQLite database, analytical SQL queries, scikit-learn classification & regression models, and an interactive Streamlit dashboard.

## Project Structure

- `data/indian_engineering_student_placement.csv` & `data/placement_targets.csv`: Source Kaggle-format campus recruitment tables (5,000 students).
- `data/campus_placement.db`: Normalized SQLite database (`branches`, `students`, `academic_records`, `skills_experience`, `placement_outcomes`, plus `v_student_placement_full` view).
- `sql/schema.sql`: 3NF DDL schema, foreign keys, constraints, indexes, and analytical view.
- `sql/analysis_queries.sql`: 11 SQL queries analyzing branch, CGPA, internships, coding/communication/aptitude skills, projects, backlogs, and CGPA × internship interactions.
- `scripts/build_db.py`: ETL script to populate and verify `campus_placement.db`.
- `scripts/run_sql_analysis.py`: Runs `analysis_queries.sql` and saves `outputs/sql_results.json`.
- `scripts/train_ml_models.py`: Trains Logistic Regression, Decision Tree, and Random Forest placement classifiers plus Linear/Random Forest salary regressors from SQLite; saves `outputs/ml_results.json` and `.joblib` models.
- `dashboard_app.py`: Interactive Streamlit + Plotly dashboard connected to `campus_placement.db`.

## Quick Start

```powershell
python campus_placement_analysis\scripts\build_db.py
python campus_placement_analysis\scripts\run_sql_analysis.py
python campus_placement_analysis\scripts\train_ml_models.py
streamlit run campus_placement_analysis\dashboard_app.py
```
