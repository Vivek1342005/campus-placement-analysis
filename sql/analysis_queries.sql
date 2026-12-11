-- Analytical SQL Queries on Campus Recruitment DBMS

-- 1. Overall Summary
-- name: overall_summary
SELECT
    COUNT(*) AS total_students,
    SUM(placed_flag) AS placed_students,
    SUM(CASE WHEN placed_flag = 0 THEN 1 ELSE 0 END) AS unplaced_students,
    ROUND(100.0 * AVG(placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN placed_flag = 1 THEN salary_lpa END), 2) AS avg_placed_salary_lpa,
    ROUND(MIN(CASE WHEN placed_flag = 1 THEN salary_lpa END), 2) AS min_placed_salary_lpa,
    ROUND(MAX(CASE WHEN placed_flag = 1 THEN salary_lpa END), 2) AS max_placed_salary_lpa,
    ROUND(AVG(cgpa), 2) AS avg_cgpa
FROM v_student_placement_full;

-- 2. Placement & Salary by Branch (with Rank)
-- name: by_branch
SELECT
    b.branch_code AS branch,
    COUNT(*) AS total_students,
    SUM(p.placed_flag) AS placed_count,
    ROUND(100.0 * AVG(p.placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(a.cgpa), 2) AS avg_cgpa,
    ROUND(AVG(CASE WHEN p.placed_flag = 1 THEN p.salary_lpa END), 2) AS avg_placed_salary_lpa,
    RANK() OVER (ORDER BY AVG(p.placed_flag) DESC) AS placement_rank
FROM students s
JOIN branches b ON s.branch_id = b.branch_id
JOIN academic_records a ON s.student_id = a.student_id
JOIN placement_outcomes p ON s.student_id = p.student_id
GROUP BY b.branch_code
ORDER BY placement_rate_pct DESC;

-- 3. Placement & Salary by CGPA Band
-- name: by_cgpa_band
WITH cgpa_banded AS (
    SELECT
        CASE
            WHEN a.cgpa < 6.5 THEN '< 6.5'
            WHEN a.cgpa < 7.5 THEN '6.5 - 7.49'
            WHEN a.cgpa < 8.5 THEN '7.5 - 8.49'
            ELSE '8.5+'
        END AS cgpa_band,
        CASE
            WHEN a.cgpa < 6.5 THEN 1
            WHEN a.cgpa < 7.5 THEN 2
            WHEN a.cgpa < 8.5 THEN 3
            ELSE 4
        END AS sort_order,
        p.placed_flag,
        p.salary_lpa
    FROM academic_records a
    JOIN placement_outcomes p ON a.student_id = p.student_id
)
SELECT
    cgpa_band,
    COUNT(*) AS total_students,
    SUM(placed_flag) AS placed_count,
    ROUND(100.0 * AVG(placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN placed_flag = 1 THEN salary_lpa END), 2) AS avg_placed_salary_lpa
FROM cgpa_banded
GROUP BY cgpa_band, sort_order
ORDER BY sort_order;

-- 4. Placement & Salary by Internships Completed
-- name: by_internships
SELECT
    sk.internships_completed AS internships,
    COUNT(*) AS total_students,
    SUM(p.placed_flag) AS placed_count,
    ROUND(100.0 * AVG(p.placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placed_flag = 1 THEN p.salary_lpa END), 2) AS avg_placed_salary_lpa
FROM skills_experience sk
JOIN placement_outcomes p ON sk.student_id = p.student_id
GROUP BY sk.internships_completed
ORDER BY sk.internships_completed;

-- 5. Placement & Salary by Coding Skill Rating
-- name: by_coding_skill
SELECT
    sk.coding_skill_rating AS coding_rating,
    COUNT(*) AS total_students,
    SUM(p.placed_flag) AS placed_count,
    ROUND(100.0 * AVG(p.placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placed_flag = 1 THEN p.salary_lpa END), 2) AS avg_placed_salary_lpa
FROM skills_experience sk
JOIN placement_outcomes p ON sk.student_id = p.student_id
GROUP BY sk.coding_skill_rating
ORDER BY sk.coding_skill_rating;

-- 6. Placement & Salary by Communication Skill Rating
-- name: by_communication_skill
SELECT
    sk.communication_skill_rating AS communication_rating,
    COUNT(*) AS total_students,
    SUM(p.placed_flag) AS placed_count,
    ROUND(100.0 * AVG(p.placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placed_flag = 1 THEN p.salary_lpa END), 2) AS avg_placed_salary_lpa
FROM skills_experience sk
JOIN placement_outcomes p ON sk.student_id = p.student_id
GROUP BY sk.communication_skill_rating
ORDER BY sk.communication_skill_rating;

-- 7. Placement & Salary by Aptitude Skill Rating
-- name: by_aptitude_skill
SELECT
    sk.aptitude_skill_rating AS aptitude_rating,
    COUNT(*) AS total_students,
    SUM(p.placed_flag) AS placed_count,
    ROUND(100.0 * AVG(p.placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placed_flag = 1 THEN p.salary_lpa END), 2) AS avg_placed_salary_lpa
FROM skills_experience sk
JOIN placement_outcomes p ON sk.student_id = p.student_id
GROUP BY sk.aptitude_skill_rating
ORDER BY sk.aptitude_skill_rating;

-- 8. Placement & Salary by Backlogs
-- name: by_backlogs
SELECT
    CASE WHEN a.backlogs >= 3 THEN '3+' ELSE CAST(a.backlogs AS TEXT) END AS backlog_bucket,
    CASE WHEN a.backlogs >= 3 THEN 3 ELSE a.backlogs END AS sort_order,
    COUNT(*) AS total_students,
    SUM(p.placed_flag) AS placed_count,
    ROUND(100.0 * AVG(p.placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placed_flag = 1 THEN p.salary_lpa END), 2) AS avg_placed_salary_lpa
FROM academic_records a
JOIN placement_outcomes p ON a.student_id = p.student_id
GROUP BY backlog_bucket, sort_order
ORDER BY sort_order;

-- 9. Placement & Salary by Projects Completed
-- name: by_projects
SELECT
    sk.projects_completed AS projects,
    COUNT(*) AS total_students,
    SUM(p.placed_flag) AS placed_count,
    ROUND(100.0 * AVG(p.placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN p.placed_flag = 1 THEN p.salary_lpa END), 2) AS avg_placed_salary_lpa
FROM skills_experience sk
JOIN placement_outcomes p ON sk.student_id = p.student_id
GROUP BY sk.projects_completed
ORDER BY sk.projects_completed;

-- 10. Multi-Factor Matrix: CGPA Band x Internships
-- name: cgpa_x_internships
WITH banded AS (
    SELECT
        CASE
            WHEN a.cgpa < 7.0 THEN '< 7.0'
            WHEN a.cgpa < 8.5 THEN '7.0 - 8.49'
            ELSE '8.5+'
        END AS cgpa_band,
        CASE
            WHEN a.cgpa < 7.0 THEN 1
            WHEN a.cgpa < 8.5 THEN 2
            ELSE 3
        END AS cgpa_order,
        CASE
            WHEN sk.internships_completed = 0 THEN '0'
            WHEN sk.internships_completed = 1 THEN '1'
            WHEN sk.internships_completed = 2 THEN '2'
            ELSE '3+'
        END AS internship_bucket,
        p.placed_flag,
        p.salary_lpa
    FROM academic_records a
    JOIN skills_experience sk ON a.student_id = sk.student_id
    JOIN placement_outcomes p ON a.student_id = p.student_id
)
SELECT
    cgpa_band,
    internship_bucket,
    COUNT(*) AS total_students,
    ROUND(100.0 * AVG(placed_flag), 2) AS placement_rate_pct,
    ROUND(AVG(CASE WHEN placed_flag = 1 THEN salary_lpa END), 2) AS avg_placed_salary_lpa
FROM banded
GROUP BY cgpa_band, cgpa_order, internship_bucket
ORDER BY cgpa_order, internship_bucket;

-- 11. Placed vs Not Placed Mean Factor Comparison
-- name: placed_vs_unplaced_means
SELECT
    placement_status,
    COUNT(*) AS student_count,
    ROUND(AVG(cgpa), 2) AS avg_cgpa,
    ROUND(AVG(internships_completed), 2) AS avg_internships,
    ROUND(AVG(coding_skill_rating), 2) AS avg_coding_skill,
    ROUND(AVG(communication_skill_rating), 2) AS avg_comm_skill,
    ROUND(AVG(aptitude_skill_rating), 2) AS avg_aptitude_skill,
    ROUND(AVG(projects_completed), 2) AS avg_projects,
    ROUND(AVG(hackathons_participated), 2) AS avg_hackathons,
    ROUND(AVG(backlogs), 2) AS avg_backlogs,
    ROUND(AVG(salary_lpa), 2) AS avg_salary_lpa
FROM v_student_placement_full
GROUP BY placement_status
ORDER BY placement_status DESC;
