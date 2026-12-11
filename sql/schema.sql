-- Normalized 3NF Relational Schema for Campus Recruitment DBMS
PRAGMA foreign_keys = ON;

DROP VIEW IF EXISTS v_student_placement_full;
DROP TABLE IF EXISTS placement_outcomes;
DROP TABLE IF EXISTS skills_experience;
DROP TABLE IF EXISTS academic_records;
DROP TABLE IF EXISTS students;
DROP TABLE IF EXISTS branches;

CREATE TABLE branches (
    branch_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    branch_code TEXT NOT NULL UNIQUE
);

CREATE TABLE students (
    student_id                  INTEGER PRIMARY KEY,
    gender                      TEXT NOT NULL,
    branch_id                   INTEGER NOT NULL,
    city_tier                   TEXT NOT NULL,
    family_income_level         TEXT NOT NULL,
    part_time_job               TEXT NOT NULL,
    internet_access             TEXT NOT NULL,
    extracurricular_involvement TEXT NOT NULL,
    FOREIGN KEY (branch_id) REFERENCES branches(branch_id)
);

CREATE TABLE academic_records (
    student_id            INTEGER PRIMARY KEY,
    cgpa                  REAL NOT NULL CHECK (cgpa >= 0 AND cgpa <= 10),
    tenth_percentage      REAL NOT NULL,
    twelfth_percentage    REAL NOT NULL,
    backlogs              INTEGER NOT NULL CHECK (backlogs >= 0),
    study_hours_per_day   REAL NOT NULL,
    attendance_percentage REAL NOT NULL,
    sleep_hours           REAL NOT NULL,
    stress_level          INTEGER NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students(student_id)
);

CREATE TABLE skills_experience (
    student_id                 INTEGER PRIMARY KEY,
    internships_completed      INTEGER NOT NULL CHECK (internships_completed >= 0),
    projects_completed         INTEGER NOT NULL CHECK (projects_completed >= 0),
    coding_skill_rating        INTEGER NOT NULL CHECK (coding_skill_rating BETWEEN 1 AND 5),
    communication_skill_rating INTEGER NOT NULL CHECK (communication_skill_rating BETWEEN 1 AND 5),
    aptitude_skill_rating      INTEGER NOT NULL CHECK (aptitude_skill_rating BETWEEN 1 AND 5),
    hackathons_participated    INTEGER NOT NULL CHECK (hackathons_participated >= 0),
    certifications_count       INTEGER NOT NULL CHECK (certifications_count >= 0),
    FOREIGN KEY (student_id) REFERENCES students(student_id)
);

CREATE TABLE placement_outcomes (
    student_id       INTEGER PRIMARY KEY,
    placement_status TEXT NOT NULL CHECK (placement_status IN ('Placed', 'Not Placed')),
    placed_flag      INTEGER NOT NULL CHECK (placed_flag IN (0, 1)),
    salary_lpa       REAL NOT NULL CHECK (salary_lpa >= 0),
    FOREIGN KEY (student_id) REFERENCES students(student_id)
);

CREATE INDEX idx_students_branch ON students(branch_id);
CREATE INDEX idx_academic_cgpa ON academic_records(cgpa);
CREATE INDEX idx_academic_backlogs ON academic_records(backlogs);
CREATE INDEX idx_skills_internships ON skills_experience(internships_completed);
CREATE INDEX idx_skills_coding ON skills_experience(coding_skill_rating);
CREATE INDEX idx_outcomes_placed ON placement_outcomes(placed_flag);

CREATE VIEW v_student_placement_full AS
SELECT
    s.student_id,
    s.gender,
    b.branch_code AS branch,
    s.city_tier,
    s.family_income_level,
    s.part_time_job,
    s.internet_access,
    s.extracurricular_involvement,
    a.cgpa,
    a.tenth_percentage,
    a.twelfth_percentage,
    a.backlogs,
    a.study_hours_per_day,
    a.attendance_percentage,
    a.sleep_hours,
    a.stress_level,
    sk.internships_completed,
    sk.projects_completed,
    sk.coding_skill_rating,
    sk.communication_skill_rating,
    sk.aptitude_skill_rating,
    sk.hackathons_participated,
    sk.certifications_count,
    p.placement_status,
    p.placed_flag,
    p.salary_lpa
FROM students s
JOIN branches b           ON s.branch_id = b.branch_id
JOIN academic_records a   ON s.student_id = a.student_id
JOIN skills_experience sk ON s.student_id = sk.student_id
JOIN placement_outcomes p ON s.student_id = p.student_id;
