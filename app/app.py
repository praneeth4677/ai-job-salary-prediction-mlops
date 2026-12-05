
import logging
from datetime import date, timedelta, datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. Project paths and logging
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
PREDICTION_LOG_PATH = (
    PROJECT_ROOT / "data" / "monitoring" / "prediction_logs.csv"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def log_prediction(input_df, prediction):
    PREDICTION_LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    log_df = input_df.copy()

    log_df.insert(
        0,
        "timestamp",
        datetime.now(timezone.utc).isoformat()
    )

    log_df["predicted_salary_usd"] = float(prediction)

    log_df.to_csv(
        PREDICTION_LOG_PATH,
        mode="a",
        header=not PREDICTION_LOG_PATH.exists(),
        index=False
    )


# --------------------------------------------------
# 2. Streamlit configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Job Salary Predictor",
    page_icon="💼",
    layout="wide"
)

st.title("💼 AI Job Salary Prediction")
st.write(
    "Enter the job details below to estimate the annual salary in USD."
)


# --------------------------------------------------
# 3. Load trained model pipeline
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.stop()


# --------------------------------------------------
# 4. Categorical values from training data
# --------------------------------------------------

JOB_TITLES = [
    "AI Architect",
    "AI Consultant",
    "AI Product Manager",
    "AI Research Scientist",
    "AI Software Engineer",
    "AI Specialist",
    "Autonomous Systems Engineer",
    "Computer Vision Engineer",
    "Data Analyst",
    "Data Engineer",
    "Data Scientist",
    "Deep Learning Engineer",
    "Head of AI",
    "ML Ops Engineer",
    "Machine Learning Engineer",
    "Machine Learning Researcher",
    "NLP Engineer",
    "Principal Data Scientist",
    "Research Scientist",
    "Robotics Engineer"
]

COUNTRIES = [
    "Australia", "Austria", "Canada", "China", "Denmark",
    "Finland", "France", "Germany", "India", "Ireland",
    "Israel", "Japan", "Netherlands", "Norway", "Singapore",
    "South Korea", "Sweden", "Switzerland",
    "United Kingdom", "United States"
]

INDUSTRIES = [
    "Automotive", "Consulting", "Education", "Energy",
    "Finance", "Gaming", "Government", "Healthcare",
    "Manufacturing", "Media", "Real Estate", "Retail",
    "Technology", "Telecommunications", "Transportation"
]

COMPANIES = [
    "AI Innovations", "Advanced Robotics",
    "Algorithmic Solutions", "Autonomous Tech",
    "Cloud AI Solutions", "Cognitive Computing",
    "DataVision Ltd", "DeepTech Ventures",
    "Digital Transformation LLC", "Future Systems",
    "Machine Intelligence Group", "Neural Networks Co",
    "Predictive Systems", "Quantum Computing Inc",
    "Smart Analytics", "TechCorp Inc"
]

EXPERIENCE_LEVELS = {
    "Entry Level (EN)": "EN",
    "Mid Level (MI)": "MI",
    "Senior Level (SE)": "SE",
    "Executive (EX)": "EX"
}

EMPLOYMENT_TYPES = {
    "Contract (CT)": "CT",
    "Freelance (FL)": "FL",
    "Full Time (FT)": "FT",
    "Part Time (PT)": "PT"
}

COMPANY_SIZES = {
    "Small (S)": "S",
    "Medium (M)": "M",
    "Large (L)": "L"
}

EDUCATION_LEVELS = [
    "Associate", "Bachelor", "Master", "PhD"
]


# --------------------------------------------------
# 5. Input form
# --------------------------------------------------

with st.form("salary_prediction_form"):

    st.subheader("Job Information")

    col1, col2 = st.columns(2)

    with col1:
        job_title = st.selectbox(
            "Job Title",
            JOB_TITLES
        )

        experience_label = st.selectbox(
            "Experience Level",
            list(EXPERIENCE_LEVELS.keys())
        )

        employment_label = st.selectbox(
            "Employment Type",
            list(EMPLOYMENT_TYPES.keys())
        )

        education_required = st.selectbox(
            "Education Required",
            EDUCATION_LEVELS
        )

        industry = st.selectbox(
            "Industry",
            INDUSTRIES
        )

        company_name = st.selectbox(
            "Company Name",
            COMPANIES
        )

    with col2:
        company_location = st.selectbox(
            "Company Location",
            COUNTRIES
        )

        employee_residence = st.selectbox(
            "Employee Residence",
            COUNTRIES
        )

        company_size_label = st.selectbox(
            "Company Size",
            list(COMPANY_SIZES.keys())
        )

        remote_ratio = st.slider(
            "Remote Work Ratio (%)",
            min_value=0,
            max_value=100,
            value=50,
            step=1
        )

        years_experience = st.number_input(
            "Years of Experience",
            min_value=0,
            max_value=19,
            value=5,
            step=1
        )

    st.divider()
    st.subheader("Job Description")

    col3, col4 = st.columns(2)

    with col3:
        job_description_length = st.number_input(
            "Job Description Length",
            min_value=500,
            max_value=2499,
            value=1500,
            step=1
        )

        benefits_score = st.slider(
            "Benefits Score",
            min_value=5.0,
            max_value=10.0,
            value=7.5,
            step=0.1
        )

    with col4:
        required_skills = st.text_input(
            "Required Skills (comma-separated)",
            value="Python, SQL, Machine Learning, Statistics"
        )

    st.divider()
    st.subheader("Job Posting Dates")

    col5, col6 = st.columns(2)

    with col5:
        posting_date = st.date_input(
            "Posting Date",
            value=date(2025, 1, 1),
            min_value=date(2024, 1, 1),
            max_value=date(2025, 12, 31)
        )

    deadline_min = posting_date + timedelta(days=14)
    deadline_max = posting_date + timedelta(days=74)
    deadline_default = posting_date + timedelta(days=30)

    with col6:
        application_deadline = st.date_input(
            "Application Deadline",
            value=deadline_default,
            min_value=deadline_min,
            max_value=deadline_max
        )

    submitted = st.form_submit_button(
        "Predict Salary",
        use_container_width=True
    )


# --------------------------------------------------
# 6. Feature engineering and prediction
# --------------------------------------------------

if submitted:

    try:
        # Parse required skills exactly as in training
        skills = [
            skill.strip()
            for skill in required_skills.split(",")
            if skill.strip()
        ]

        required_skills_count = len(skills)

        if not 3 <= required_skills_count <= 5:
            st.error(
                "Please enter between 3 and 5 required skills. "
                "This matches the training data range."
            )
            st.stop()

        # Date features
        posting_year = posting_date.year
        posting_month = posting_date.month
        posting_quarter = (posting_month - 1) // 3 + 1

        application_days = (
            application_deadline - posting_date
        ).days

        # Description per skill
        description_per_skill = (
            job_description_length / required_skills_count
        )

        # Same country
        same_country = int(
            company_location.strip().lower()
            == employee_residence.strip().lower()
        )

        # Fully remote
        is_fully_remote = int(remote_ratio == 100)

        # Construct model input
        input_data = {
            "job_title": job_title,
            "experience_level": EXPERIENCE_LEVELS[experience_label],
            "employment_type": EMPLOYMENT_TYPES[employment_label],
            "company_location": company_location,
            "company_size": COMPANY_SIZES[company_size_label],
            "employee_residence": employee_residence,
            "remote_ratio": int(remote_ratio),
            "education_required": education_required,
            "years_experience": int(years_experience),
            "industry": industry,
            "job_description_length": int(job_description_length),
            "benefits_score": float(benefits_score),
            "company_name": company_name,
            "posting_year": int(posting_year),
            "posting_month": int(posting_month),
            "posting_quarter": int(posting_quarter),
            "application_days": int(application_days),
            "required_skills_count": int(required_skills_count),
            "description_per_skill": float(description_per_skill),
            "same_country": int(same_country),
            "is_fully_remote": int(is_fully_remote)
        }

        # Preserve the exact training feature order
        feature_columns = [
            "job_title",
            "experience_level",
            "employment_type",
            "company_location",
            "company_size",
            "employee_residence",
            "remote_ratio",
            "education_required",
            "years_experience",
            "industry",
            "job_description_length",
            "benefits_score",
            "company_name",
            "posting_year",
            "posting_month",
            "posting_quarter",
            "application_days",
            "required_skills_count",
            "description_per_skill",
            "same_country",
            "is_fully_remote"
        ]

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Predict using the complete saved pipeline
        prediction = model.predict(input_df)[0]


        if not pd.notna(prediction) or prediction <= 0:
            raise ValueError("The model returned an invalid salary.")
        
        # Save prediction to CSV
        log_prediction(input_df, prediction)

        st.divider()
        st.subheader("Salary Prediction")

        st.success("Prediction completed successfully!")

        st.metric(
            label="Estimated Annual Salary",
            value=f"${prediction:,.2f} USD"
        )

        st.caption(
            "This is a model estimate, not a guaranteed salary offer."
        )

        with st.expander("View calculated model inputs"):
            st.dataframe(input_df, use_container_width=True)

        logger.info(
            "Salary prediction completed: %.2f USD",
            prediction
        )

    except Exception as e:
        logger.exception("Prediction failed")
        st.error(f"Prediction failed: {e}")
