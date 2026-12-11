"""Interactive Streamlit Dashboard for Campus Recruitment DBMS & ML Analysis."""

import json
from pathlib import Path
import sqlite3
import sys
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_sql_analysis import parse_named_queries  # noqa: E402


DB_PATH = ROOT_DIR / "data" / "campus_placement.db"
SCHEMA_PATH = ROOT_DIR / "sql" / "schema.sql"
QUERIES_PATH = ROOT_DIR / "sql" / "analysis_queries.sql"
OUTPUTS_DIR = ROOT_DIR / "outputs"

MODEL_FEATURES = [
    "cgpa",
    "internships_completed",
    "coding_skill_rating",
    "communication_skill_rating",
    "aptitude_skill_rating",
    "projects_completed",
    "hackathons_participated",
    "certifications_count",
    "backlogs",
    "tenth_percentage",
    "twelfth_percentage",
    "branch",
]

CORE_SAMPLE_COLUMNS = [
    "Student_ID",
    "branch",
    "cgpa",
    "internships_completed",
    "coding_skill_rating",
    "communication_skill_rating",
    "aptitude_skill_rating",
    "backlogs",
    "placement_status",
    "salary_lpa",
]

COLUMN_ALIASES = {
    "Student_ID": ["student_id", "sl_no", "id", "roll_no", "rollno"],
    "branch": ["branch", "stream", "department", "dept", "degree_t", "specialisation", "specialization", "major"],
    "cgpa": ["cgpa", "gpa", "degree_p", "college_cgpa", "grade"],
    "internships_completed": ["internships_completed", "internships", "internship", "internship_count", "work_experience", "workex"],
    "coding_skill_rating": ["coding_skill_rating", "coding_skills", "coding_skill", "coding", "technical_skills", "skills", "skill_rating"],
    "communication_skill_rating": ["communication_skill_rating", "communication_skills", "communication", "comm_skill", "soft_skills"],
    "aptitude_skill_rating": ["aptitude_skill_rating", "aptitude_skills", "aptitude", "aptitude_score", "etest_p"],
    "projects_completed": ["projects_completed", "projects", "project_count"],
    "backlogs": ["backlogs", "historyofbacklogs", "history_of_backlogs", "active_backlogs", "backlog"],
    "tenth_percentage": ["tenth_percentage", "ssc_p", "10th_percentage", "tenth_p", "ssc"],
    "twelfth_percentage": ["twelfth_percentage", "hsc_p", "12th_percentage", "twelfth_p", "hsc"],
    "hackathons_participated": ["hackathons_participated", "hackathons"],
    "certifications_count": ["certifications_count", "certifications", "certs"],
    "placement_status": ["placement_status", "placedornot", "placed_or_not", "status", "placed", "placement", "is_placed"],
    "salary_lpa": ["salary_lpa", "salary", "package", "package_lpa", "ctc", "ctc_lpa"],
    "gender": ["gender", "sex"],
}

DEFAULT_COLUMN_VALUES = {
    "branch": "General",
    "cgpa": 7.5,
    "internships_completed": 0,
    "coding_skill_rating": 3,
    "gender": "Unknown",
    "city_tier": "Tier 2",
    "family_income_level": "Medium",
    "part_time_job": "No",
    "internet_access": "Yes",
    "extracurricular_involvement": "Medium",
    "tenth_percentage": 75.0,
    "twelfth_percentage": 75.0,
    "backlogs": 0,
    "study_hours_per_day": 4.0,
    "attendance_percentage": 75.0,
    "sleep_hours": 7.0,
    "stress_level": 5,
    "projects_completed": 3,
    "communication_skill_rating": 3,
    "aptitude_skill_rating": 3,
    "hackathons_participated": 1,
    "certifications_count": 2,
    "placement_status": "Not Placed",
    "salary_lpa": 0.0,
}

st.set_page_config(
    page_title="Campus Placement DBMS & ML Dashboard",
    layout="wide",
)


@st.cache_data
def load_default_data() -> tuple[pd.DataFrame, dict, dict]:
    """Load default SQLite view data and precomputed SQL/ML JSON reports."""
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM v_student_placement_full", conn)
    sql_res = json.loads((OUTPUTS_DIR / "sql_results.json").read_text(encoding="utf-8"))
    ml_res = json.loads((OUTPUTS_DIR / "ml_results.json").read_text(encoding="utf-8"))
    return df, sql_res, ml_res


@st.cache_resource
def load_models():
    """Load trained placement classifier and salary regressor."""
    clf = joblib.load(OUTPUTS_DIR / "best_placement_model.joblib")
    reg = joblib.load(OUTPUTS_DIR / "salary_linear_model.joblib")
    return clf, reg


def _to_rating_1_5(series: pd.Series, default_val: int = 3) -> pd.Series:
    """Coerce numeric or 0-100 score series into integer ratings clamped to 1..5."""
    nums = pd.to_numeric(series, errors="coerce")
    if nums.dropna().gt(5).any():
        nums = (nums / 20.0).round()
    return nums.fillna(default_val).clip(1, 5).astype(int)


def _to_nonneg_int(series: pd.Series, default_val: int = 0) -> pd.Series:
    """Coerce numeric or Yes/No flags into non-negative integers."""
    mapped = series.astype(str).str.strip().str.lower().map({"yes": 1, "true": 1, "no": 0, "false": 0})
    nums = pd.to_numeric(series, errors="coerce").fillna(mapped)
    return nums.fillna(default_val).clip(lower=0).astype(int)


def normalize_uploaded_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Flexibly map uploaded CSV columns to core schema and fill defaults for omitted fields."""
    if raw_df.empty:
        raise ValueError("Uploaded CSV contains 0 rows.")

    clean_lookup = {
        c.strip().lower().replace(" ", "_").replace("-", "_"): c for c in raw_df.columns
    }
    df = pd.DataFrame(index=raw_df.index)
    matched_cols = []

    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in clean_lookup:
                df[target] = raw_df[clean_lookup[alias]]
                matched_cols.append(target)
                break

    if not matched_cols:
        raise ValueError(
            "No recognized placement columns found. Expected columns like branch, cgpa, internships, skills, backlogs, status, salary."
        )

    if "Student_ID" not in df.columns:
        df["Student_ID"] = range(1, len(df) + 1)
    else:
        df["Student_ID"] = pd.to_numeric(df["Student_ID"], errors="coerce")
        if df["Student_ID"].isna().any() or df["Student_ID"].duplicated().any():
            df["Student_ID"] = range(1, len(df) + 1)
        df["Student_ID"] = df["Student_ID"].astype(int)

    for col, default_val in DEFAULT_COLUMN_VALUES.items():
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = df[col].fillna(default_val)

    df["branch"] = df["branch"].astype(str).str.strip().replace("", "General")
    cgpa_nums = pd.to_numeric(df["cgpa"], errors="coerce").fillna(7.5)
    if cgpa_nums.gt(10).any():
        cgpa_nums = cgpa_nums / 10.0
    df["cgpa"] = cgpa_nums.clip(0.0, 10.0)

    df["internships_completed"] = _to_nonneg_int(df["internships_completed"], 0)
    df["projects_completed"] = _to_nonneg_int(df["projects_completed"], 3)
    df["backlogs"] = _to_nonneg_int(df["backlogs"], 0)
    df["hackathons_participated"] = _to_nonneg_int(df["hackathons_participated"], 1)
    df["certifications_count"] = _to_nonneg_int(df["certifications_count"], 2)

    df["coding_skill_rating"] = _to_rating_1_5(df["coding_skill_rating"], 3)
    df["communication_skill_rating"] = _to_rating_1_5(df["communication_skill_rating"], 3)
    df["aptitude_skill_rating"] = _to_rating_1_5(df["aptitude_skill_rating"], 3)

    for pct_col in ("tenth_percentage", "twelfth_percentage", "attendance_percentage"):
        df[pct_col] = pd.to_numeric(df[pct_col], errors="coerce").fillna(75.0)
    for num_col, d_val in (("study_hours_per_day", 4.0), ("sleep_hours", 7.0)):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(d_val)
    df["stress_level"] = _to_nonneg_int(df["stress_level"], 5)

    df["placement_status"] = df["placement_status"].astype(str).apply(
        lambda v: "Placed" if v.strip().lower() in {"placed", "1", "yes", "true"} else "Not Placed"
    )
    sal = pd.to_numeric(df["salary_lpa"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if sal[sal > 0].median() > 1000 if (sal > 0).any() else False:
        sal = sal / 100000.0
    df["salary_lpa"] = sal.round(2)
    return df


def run_sql_on_uploaded_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Load uploaded DataFrame into an in-memory 3NF SQLite DB and run SQL queries."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    named_queries = parse_named_queries(QUERIES_PATH.read_text(encoding="utf-8"))

    with sqlite3.connect(":memory:") as conn:
        conn.executescript(schema_sql)

        branches = sorted(df["branch"].astype(str).unique().tolist())
        conn.executemany(
            "INSERT INTO branches (branch_code) VALUES (?)",
            [(b,) for b in branches],
        )
        branch_map = dict(
            conn.execute("SELECT branch_code, branch_id FROM branches").fetchall()
        )

        conn.executemany(
            """
            INSERT INTO students (
                student_id, gender, branch_id, city_tier, family_income_level,
                part_time_job, internet_access, extracurricular_involvement
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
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
            ],
        )

        conn.executemany(
            """
            INSERT INTO academic_records (
                student_id, cgpa, tenth_percentage, twelfth_percentage, backlogs,
                study_hours_per_day, attendance_percentage, sleep_hours, stress_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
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
            ],
        )

        conn.executemany(
            """
            INSERT INTO skills_experience (
                student_id, internships_completed, projects_completed,
                coding_skill_rating, communication_skill_rating,
                aptitude_skill_rating, hackathons_participated, certifications_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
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
            ],
        )

        conn.executemany(
            """
            INSERT INTO placement_outcomes (
                student_id, placement_status, placed_flag, salary_lpa
            ) VALUES (?, ?, ?, ?)
            """,
            [
                (
                    int(r.Student_ID),
                    str(r.placement_status),
                    1 if str(r.placement_status) == "Placed" else 0,
                    float(r.salary_lpa),
                )
                for r in df.itertuples(index=False)
            ],
        )

        view_df = pd.read_sql_query("SELECT * FROM v_student_placement_full", conn)
        sql_results = {
            name: pd.read_sql_query(sql, conn).to_dict(orient="records")
            for name, sql in named_queries.items()
        }
        return view_df, sql_results


def render_sidebar(default_df: pd.DataFrame) -> tuple[pd.DataFrame, dict | None, str]:
    """Render manual data upload controls in the sidebar."""
    st.sidebar.header("Data Source & Manual Upload")
    mode = st.sidebar.radio(
        "Choose dataset source",
        ["Built-in SQLite DBMS (5,000 rows)", "Upload Custom CSV"],
    )

    sample_df = default_df.rename(columns={"student_id": "Student_ID"})[
        CORE_SAMPLE_COLUMNS
    ].head(25)
    sample_csv = sample_df.to_csv(index=False)
    st.sidebar.download_button(
        "Download Core Sample CSV",
        data=sample_csv,
        file_name="sample_campus_placement.csv",
        mime="text/csv",
    )

    if mode == "Built-in SQLite DBMS (5,000 rows)":
        return default_df, None, "Built-in SQLite DBMS"

    st.sidebar.caption(
        "Upload any CSV with core placement fields (e.g., `branch`, `cgpa`, `internships`, "
        "`coding/skills`, `backlogs`, `status`, `salary`). Extra columns are not needed; missing optional fields auto-default."
    )
    features_file = st.sidebar.file_uploader(
        "1. Upload Student Data CSV (Combined or Features)",
        type=["csv"],
        key="features_csv",
    )
    targets_file = st.sidebar.file_uploader(
        "2. Optional Placement Targets CSV (Student_ID, placement_status, salary_lpa)",
        type=["csv"],
        key="targets_csv",
    )

    if features_file is None:
        st.sidebar.info("Upload a CSV above to analyze your own dataset, or keep using the built-in DB.")
        return default_df, None, "Built-in SQLite DBMS (awaiting upload)"

    try:
        feat_df = pd.read_csv(features_file, keep_default_na=False)
        if targets_file is not None:
            tgt_df = pd.read_csv(targets_file, keep_default_na=False)
            if "Student_ID" not in feat_df.columns or "Student_ID" not in tgt_df.columns:
                raise ValueError("Both CSV files must include `Student_ID` to merge.")
            feat_df = feat_df.merge(tgt_df, on="Student_ID", how="inner")

        normalized = normalize_uploaded_df(feat_df)
        view_df, custom_sql_res = run_sql_on_uploaded_df(normalized)
        st.sidebar.success(f"Loaded {len(view_df):,} students into SQLite 3NF schema.")
        return view_df, custom_sql_res, f"Uploaded CSV ({features_file.name})"
    except Exception as exc:
        st.sidebar.error(f"Upload error: {exc}")
        return default_df, None, "Built-in SQLite DBMS (upload failed)"


def render_factor_analysis_tab(sql_res: dict) -> None:
    """Render SQL factor analysis charts."""
    col_left, col_right = st.columns(2)

    branch_df = pd.DataFrame(sql_res["by_branch"])
    if not branch_df.empty:
        fig_branch = px.bar(
            branch_df,
            x="branch",
            y="placement_rate_pct",
            color="avg_placed_salary_lpa",
            text="placement_rate_pct",
            title="Placement Rate (%) & Avg Salary (LPA) by Branch",
            color_continuous_scale="Teal",
        )
        fig_branch.update_traces(texttemplate="%{text}%", textposition="outside")
        col_left.plotly_chart(fig_branch, width="stretch")

    cgpa_df = pd.DataFrame(sql_res["by_cgpa_band"])
    if not cgpa_df.empty:
        fig_cgpa = px.bar(
            cgpa_df,
            x="cgpa_band",
            y="avg_placed_salary_lpa",
            color="placement_rate_pct",
            text="avg_placed_salary_lpa",
            title="Salary (LPA) & Placement Rate (%) by CGPA Band",
            color_continuous_scale="Blues",
        )
        fig_cgpa.update_traces(texttemplate="%{text} LPA", textposition="outside")
        col_right.plotly_chart(fig_cgpa, width="stretch")

    col_l2, col_r2 = st.columns(2)
    intern_df = pd.DataFrame(sql_res["by_internships"])
    if not intern_df.empty:
        fig_intern = px.line(
            intern_df,
            x="internships",
            y=["placement_rate_pct", "avg_placed_salary_lpa"],
            markers=True,
            title="Internships vs Placement Rate (%) and Avg Salary (LPA)",
        )
        col_l2.plotly_chart(fig_intern, width="stretch")

    skill_choice = st.selectbox(
        "Select Skill Metric",
        ["Coding Skill", "Communication Skill", "Aptitude Skill"],
    )
    key_map = {
        "Coding Skill": ("by_coding_skill", "coding_rating"),
        "Communication Skill": ("by_communication_skill", "communication_rating"),
        "Aptitude Skill": ("by_aptitude_skill", "aptitude_rating"),
    }
    q_key, x_col = key_map[skill_choice]
    skill_df = pd.DataFrame(sql_res[q_key])
    if not skill_df.empty:
        fig_skill = px.bar(
            skill_df,
            x=x_col,
            y="placement_rate_pct",
            color="avg_placed_salary_lpa",
            text="placement_rate_pct",
            title=f"{skill_choice} Rating (1-5) vs Placement & Salary",
        )
        col_r2.plotly_chart(fig_skill, width="stretch")


def render_heatmap_tab(sql_res: dict) -> None:
    """Render CGPA band x Internships heatmaps."""
    matrix_df = pd.DataFrame(sql_res["cgpa_x_internships"])
    if matrix_df.empty:
        st.info("Not enough data to render the CGPA x Internships matrix.")
        return

    pivot_rate = matrix_df.pivot(
        index="cgpa_band", columns="internship_bucket", values="placement_rate_pct"
    )
    pivot_sal = matrix_df.pivot(
        index="cgpa_band", columns="internship_bucket", values="avg_placed_salary_lpa"
    )
    c_hm1, c_hm2 = st.columns(2)
    c_hm1.plotly_chart(
        px.imshow(
            pivot_rate,
            text_auto=True,
            title="Placement Rate (%) — CGPA x Internships",
            color_continuous_scale="YlGnBu",
        ),
        width="stretch",
    )
    c_hm2.plotly_chart(
        px.imshow(
            pivot_sal,
            text_auto=True,
            title="Avg Salary (LPA) — CGPA x Internships",
            color_continuous_scale="Viridis",
        ),
        width="stretch",
    )


def render_individual_student_tab(df: pd.DataFrame, clf, reg) -> None:
    """Render individual student inspection, peer benchmarking, and ML scoring."""
    st.subheader("Individual Student Analysis & Peer Benchmark")

    f1, f2, f3 = st.columns(3)
    branch_filter = f1.selectbox(
        "Filter by Branch",
        ["All"] + sorted(df["branch"].unique().tolist()),
        key="ind_branch_filter",
    )
    status_filter = f2.selectbox(
        "Filter by Actual Status",
        ["All", "Placed", "Not Placed"],
        key="ind_status_filter",
    )

    filtered = df.copy()
    if branch_filter != "All":
        filtered = filtered[filtered["branch"] == branch_filter]
    if status_filter != "All":
        filtered = filtered[filtered["placement_status"] == status_filter]

    if filtered.empty:
        st.warning("No students match the selected filters.")
        return

    student_ids = filtered["student_id"].tolist()
    selected_id = f3.selectbox(
        f"Select Student ID ({len(student_ids):,} matching)",
        student_ids,
        key="ind_student_id",
    )

    student = filtered[filtered["student_id"] == selected_id].iloc[0]
    sample = pd.DataFrame([{col: student[col] for col in MODEL_FEATURES}])
    pred_prob = float(clf.predict_proba(sample)[0][1])
    pred_salary = max(0.0, float(reg.predict(sample)[0]))

    # Top KPI row for selected student
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Branch / Gender", f"{student['branch']} • {student['gender']}")
    k2.metric(
        "Actual Status",
        str(student["placement_status"]),
        f"{student['salary_lpa']:.2f} LPA" if student["placed_flag"] == 1 else "0.00 LPA",
    )
    k3.metric(
        "ML Placement Probability",
        f"{pred_prob * 100:.1f}%",
        "Placed" if pred_prob >= 0.5 else "At Risk",
    )
    k4.metric("ML Expected Salary (if placed)", f"{pred_salary:.2f} LPA")

    # Profile details & peer benchmark comparison
    left, right = st.columns([1, 1.4])

    with left:
        st.markdown("**Student Profile Details**")
        profile_rows = [
            {"Metric": "CGPA", "Value": f"{student['cgpa']:.2f}"},
            {"Metric": "10th / 12th %", "Value": f"{student['tenth_percentage']:.1f}% / {student['twelfth_percentage']:.1f}%"},
            {"Metric": "Active Backlogs", "Value": f"{int(student['backlogs'])}"},
            {"Metric": "Internships Completed", "Value": f"{int(student['internships_completed'])}"},
            {"Metric": "Projects / Hackathons", "Value": f"{int(student['projects_completed'])} / {int(student['hackathons_participated'])}"},
            {"Metric": "Coding Skill (1–5)", "Value": f"{int(student['coding_skill_rating'])}"},
            {"Metric": "Communication Skill (1–5)", "Value": f"{int(student['communication_skill_rating'])}"},
            {"Metric": "Aptitude Skill (1–5)", "Value": f"{int(student['aptitude_skill_rating'])}"},
            {"Metric": "Certifications", "Value": f"{int(student['certifications_count'])}"},
        ]
        st.dataframe(pd.DataFrame(profile_rows), hide_index=True, width="stretch")

    with right:
        branch_placed = df[(df["branch"] == student["branch"]) & (df["placed_flag"] == 1)]
        if branch_placed.empty:
            branch_placed = df[df["placed_flag"] == 1]
        if branch_placed.empty:
            branch_placed = df

        compare_metrics = [
            ("CGPA (0–10)", "cgpa"),
            ("Internships", "internships_completed"),
            ("Coding (1–5)", "coding_skill_rating"),
            ("Comm. (1–5)", "communication_skill_rating"),
            ("Aptitude (1–5)", "aptitude_skill_rating"),
            ("Projects", "projects_completed"),
            ("Backlogs", "backlogs"),
        ]
        labels = [m[0] for m in compare_metrics]
        student_vals = [float(student[m[1]]) for m in compare_metrics]
        peer_vals = [round(float(branch_placed[m[1]].mean()), 2) for m in compare_metrics]

        fig_cmp = go.Figure(
            data=[
                go.Bar(name=f"Student #{int(selected_id)}", x=labels, y=student_vals),
                go.Bar(name=f"{student['branch']} Placed Avg", x=labels, y=peer_vals),
            ]
        )
        fig_cmp.update_layout(
            barmode="group",
            title=f"Student #{int(selected_id)} vs {student['branch']} Placed Peer Averages",
            height=360,
            margin=dict(t=45, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_cmp, width="stretch")

        # Actionable gap summary
        gaps = []
        if int(student["backlogs"]) > 0:
            gaps.append(
                f"Active backlogs ({int(student['backlogs'])}) — clearing backlogs is the #1 placement driver."
            )
        if float(student["coding_skill_rating"]) < float(branch_placed["coding_skill_rating"].mean()):
            gaps.append(
                f"Coding rating ({int(student['coding_skill_rating'])}/5) is below {student['branch']} placed avg ({branch_placed['coding_skill_rating'].mean():.1f}/5)."
            )
        if float(student["cgpa"]) < float(branch_placed["cgpa"].mean()):
            gaps.append(
                f"CGPA ({student['cgpa']:.2f}) is below {student['branch']} placed avg ({branch_placed['cgpa'].mean():.2f})."
            )
        if int(student["internships_completed"]) < branch_placed["internships_completed"].mean():
            gaps.append(
                f"Internships ({int(student['internships_completed'])}) are below {student['branch']} placed avg ({branch_placed['internships_completed'].mean():.1f})."
            )

        if gaps:
            st.warning("**Key Improvement Areas vs Placed Peers:**\n- " + "\n- ".join(gaps))
        else:
            st.success(
                f"Student #{int(selected_id)} meets or exceeds {student['branch']} placed peer averages across CGPA, internships, coding, and backlogs."
            )


def render_predictor_tab(df: pd.DataFrame, clf, reg) -> None:
    """Render interactive what-if ML placement & salary predictor."""
    st.subheader("Predict Placement & Expected Salary")
    p1, p2, p3 = st.columns(3)
    branch = p1.selectbox("Branch", sorted(df["branch"].unique().tolist()))
    cgpa = p1.slider("CGPA", 4.0, 10.0, 8.2, 0.05)
    backlogs = p1.number_input("Backlogs", 0, 10, 0)
    tenth = p1.slider("10th %", 40.0, 100.0, 76.0, 0.5)
    twelfth = p2.slider("12th %", 40.0, 100.0, 76.0, 0.5)
    internships = p2.slider("Internships Completed", 0, 5, 2)
    projects = p2.slider("Projects Completed", 0, 10, 5)
    hackathons = p2.slider("Hackathons Participated", 0, 10, 3)
    coding = p3.slider("Coding Skill (1-5)", 1, 5, 4)
    comm = p3.slider("Communication Skill (1-5)", 1, 5, 3)
    aptitude = p3.slider("Aptitude Skill (1-5)", 1, 5, 4)
    certs = p3.slider("Certifications Count", 0, 10, 3)

    sample = pd.DataFrame(
        [
            {
                "cgpa": cgpa,
                "internships_completed": internships,
                "coding_skill_rating": coding,
                "communication_skill_rating": comm,
                "aptitude_skill_rating": aptitude,
                "projects_completed": projects,
                "hackathons_participated": hackathons,
                "certifications_count": certs,
                "backlogs": backlogs,
                "tenth_percentage": tenth,
                "twelfth_percentage": twelfth,
                "branch": branch,
            }
        ]
    )
    prob = float(clf.predict_proba(sample)[0][1])
    pred_label = "Placed" if prob >= 0.5 else "Not Placed"
    pred_salary = float(reg.predict(sample)[0])

    r1, r2 = st.columns(2)
    r1.metric("Predicted Placement", pred_label, f"{prob * 100:.1f}% probability")
    r2.metric(
        "Expected Salary (if placed)",
        f"{max(0.0, pred_salary):.2f} LPA",
    )


def main() -> None:
    default_df, default_sql_res, ml_res = load_default_data()
    clf, reg = load_models()

    df, custom_sql_res, source_label = render_sidebar(default_df)
    sql_res = custom_sql_res if custom_sql_res is not None else default_sql_res

    st.title("Campus Recruitment Analysis: DBMS (SQL) & ML Dashboard")
    st.caption(
        f"Active Source: {source_label} • {len(df):,} student records normalized into a 5-table SQLite 3NF schema."
    )

    overall = sql_res["overall_summary"][0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", f"{overall['total_students']:,}")
    c2.metric("Placement Rate", f"{overall['placement_rate_pct'] or 0}%")
    avg_sal = overall["avg_placed_salary_lpa"]
    c3.metric("Avg Placed Salary", f"{avg_sal} LPA" if avg_sal is not None else "N/A")
    best_model = max(
        ml_res["placement_models"]["models"], key=lambda m: m["test_accuracy"]
    )
    c4.metric(
        f"Best ML Accuracy ({best_model['model']})",
        f"{best_model['test_accuracy'] * 100:.1f}%",
    )

    tab_factors, tab_heatmap, tab_individual, tab_pred = st.tabs(
        [
            "Factor Analysis (SQL)",
            "CGPA x Internships Matrix",
            "Individual Student Analysis",
            "Live Placement Predictor",
        ]
    )

    with tab_factors:
        render_factor_analysis_tab(sql_res)
    with tab_heatmap:
        render_heatmap_tab(sql_res)
    with tab_individual:
        render_individual_student_tab(df, clf, reg)
    with tab_pred:
        render_predictor_tab(df, clf, reg)


if __name__ == "__main__":
    main()
