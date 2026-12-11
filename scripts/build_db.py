"""Build and populate the normalized SQLite DBMS for campus placement analysis."""

from pathlib import Path
import sqlite3
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"
DB_PATH = DATA_DIR / "campus_placement.db"
SCHEMA_PATH = SQL_DIR / "schema.sql"


def load_data() -> pd.DataFrame:
    """Load and merge student feature and target CSV files."""
    students_df = pd.read_csv(
        DATA_DIR / "indian_engineering_student_placement.csv",
        keep_default_na=False,
    )
    targets_df = pd.read_csv(
        DATA_DIR / "placement_targets.csv",
        keep_default_na=False,
    )
    merged = students_df.merge(targets_df, on="Student_ID", how="inner")
    if len(merged) != len(students_df):
        raise ValueError(
            f"Row mismatch on merge: students={len(students_df)}, merged={len(merged)}"
        )
    return merged


def populate_database(df: pd.DataFrame) -> None:
    """Create schema and insert normalized records into SQLite."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(schema_sql)

        branches = sorted(df["branch"].unique().tolist())
        conn.executemany(
            "INSERT INTO branches (branch_code) VALUES (?)",
            [(b,) for b in branches],
        )
        branch_map = dict(
            conn.execute("SELECT branch_code, branch_id FROM branches").fetchall()
        )

        student_rows = [
            (
                int(r.Student_ID),
                str(r.gender),
                branch_map[str(r.branch)],
                str(r.city_tier),
                str(r.family_income_level),
                str(r.part_time_job),
                str(r.internet_access),
                str(r.extracurricular_involvement),
            )
            for r in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO students (
                student_id, gender, branch_id, city_tier, family_income_level,
                part_time_job, internet_access, extracurricular_involvement
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            student_rows,
        )

        academic_rows = [
            (
                int(r.Student_ID),
                float(r.cgpa),
                float(r.tenth_percentage),
                float(r.twelfth_percentage),
                int(r.backlogs),
                float(r.study_hours_per_day),
                float(r.attendance_percentage),
                float(r.sleep_hours),
                int(r.stress_level),
            )
            for r in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO academic_records (
                student_id, cgpa, tenth_percentage, twelfth_percentage, backlogs,
                study_hours_per_day, attendance_percentage, sleep_hours, stress_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            academic_rows,
        )

        skills_rows = [
            (
                int(r.Student_ID),
                int(r.internships_completed),
                int(r.projects_completed),
                int(r.coding_skill_rating),
                int(r.communication_skill_rating),
                int(r.aptitude_skill_rating),
                int(r.hackathons_participated),
                int(r.certifications_count),
            )
            for r in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO skills_experience (
                student_id, internships_completed, projects_completed,
                coding_skill_rating, communication_skill_rating,
                aptitude_skill_rating, hackathons_participated, certifications_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            skills_rows,
        )

        outcome_rows = [
            (
                int(r.Student_ID),
                str(r.placement_status),
                1 if str(r.placement_status) == "Placed" else 0,
                float(r.salary_lpa),
            )
            for r in df.itertuples(index=False)
        ]
        conn.executemany(
            """
            INSERT INTO placement_outcomes (
                student_id, placement_status, placed_flag, salary_lpa
            ) VALUES (?, ?, ?, ?)
            """,
            outcome_rows,
        )
        conn.commit()


def verify_database() -> None:
    """Print row counts across tables and analytical view."""
    with sqlite3.connect(DB_PATH) as conn:
        tables = [
            "branches",
            "students",
            "academic_records",
            "skills_experience",
            "placement_outcomes",
            "v_student_placement_full",
        ]
        for table in tables:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"{table}: {count} rows")


if __name__ == "__main__":
    merged_df = load_data()
    populate_database(merged_df)
    verify_database()
