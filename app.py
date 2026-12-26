
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="HR Analytics Pro",
    page_icon="🌿",
    layout="wide"
)


# ==================================================
# THEME
# ==================================================

BG = "#F1EDE5"
GREEN = "#173D35"
DARK = "#102F29"
PRIMARY = "#245447"
SAGE = "#A8C7B5"
LIGHT = "#DCE9DF"
WHITE = "#FFFFFF"
TEXT = "#29483E"
MUTED = "#75867D"
GOLD = "#C49A52"
RED = "#C77D72"

COLORS = {
    "Yes": RED,
    "No": PRIMARY,
    "High": RED,
    "Medium": GOLD,
    "Low": "#6D9B7E"
}


# ==================================================
# CUSTOM CSS - TEXT VISIBILITY FIXED
# ==================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background-color: #F1EDE5;
}

/* Main content default text */

[data-testid="stAppViewContainer"] .main {
    background-color: #F1EDE5;
    color: #29483E;
}

[data-testid="stAppViewContainer"] .main .block-container {
    color: #29483E;
}

/* Main headings */

.main h1,
.main h2,
.main h3,
.main h4 {
    color: #173D35 !important;
}

/* Main paragraphs and labels */

.main p,
.main label,
.main li,
.main small,
.main .stMarkdown {
    color: #29483E;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #173D35;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Sidebar radio and selectbox */

[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #173D35 !important;
}

/* Hero banner */

.hero {
    background: linear-gradient(120deg, #173D35, #326B56);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 30px;
}

.hero p {
    color: #E2EEE6 !important;
}

/* Metric cards */

.metric-card {
    background: #FFFFFF;
    padding: 21px;
    border-radius: 15px;
    border: 1px solid #E2E9E1;
    border-bottom: 4px solid #245447;
    box-shadow: 0 4px 15px rgba(23,61,53,0.06);
    min-height: 110px;
}

.metric-label {
    font-size: 13px;
    color: #75867D !important;
    margin-bottom: 10px;
}

.metric-value {
    font-size: 27px;
    color: #173D35 !important;
    font-weight: 750;
}

/* Information cards */

.info-card {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E2E9E1;
    margin-bottom: 12px;
    color: #29483E !important;
}

.info-card h4 {
    color: #173D35 !important;
}

.info-card p {
    color: #29483E !important;
}

/* Section heading */

.section-heading {
    font-size: 21px;
    color: #173D35 !important;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 14px;
}

/* Inputs */

.main input,
.main textarea {
    background-color: #FFFFFF !important;
    color: #173D35 !important;
    -webkit-text-fill-color: #173D35 !important;
}

.main input::placeholder,
.main textarea::placeholder {
    color: #75867D !important;
    -webkit-text-fill-color: #75867D !important;
}

/* Dropdown */

.main [data-baseweb="select"] {
    background-color: #FFFFFF !important;
}

.main [data-baseweb="select"] * {
    color: #173D35 !important;
}

/* Select menu options */

[data-baseweb="menu"] * {
    color: #173D35 !important;
    background-color: #FFFFFF;
}

/* Checkbox and radio labels */

.main [data-testid="stCheckbox"] label,
.main [data-testid="stRadio"] label {
    color: #29483E !important;
}

/* Metrics */

.main [data-testid="stMetricLabel"],
.main [data-testid="stMetricValue"],
.main [data-testid="stMetricDelta"] {
    color: #173D35 !important;
}

/* Buttons */

.stButton button {
    background-color: #245447;
    color: #FFFFFF !important;
    border-radius: 9px;
    border: none;
    padding: 10px 18px;
}

.stButton button:hover {
    background-color: #173D35;
    color: #FFFFFF !important;
}

.stDownloadButton button {
    background-color: #245447;
    color: #FFFFFF !important;
    border-radius: 9px;
}

/* Tables */

[data-testid="stDataFrame"] {
    border: 1px solid #DCE9DF;
    border-radius: 10px;
}

/* Footer */

.footer {
    text-align: center;
    color: #75867D !important;
    font-size: 12px;
    padding: 25px;
}

/* Dividers */

hr {
    border-color: #DCE4DC;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# DATA LOADING
# ==================================================

FILE_NAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"


@st.cache_data
def load_data():
    data = pd.read_csv(FILE_NAME)
    data.columns = data.columns.str.strip()
    data["Attrition"] = (
        data["Attrition"].astype(str).str.strip().str.title()
    )
    data = data[data["Attrition"].isin(["Yes", "No"])].copy()
    return data


try:
    df = load_data()
except FileNotFoundError:
    st.error("CSV file not found. Keep CSV and app.py in the same folder.")
    st.stop()

if df.empty or df["Attrition"].nunique() < 2:
    st.error("Dataset must contain both Yes and No attrition records.")
    st.stop()


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def money(value):
    return f"${value:,.0f}"


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div style="font-size:11px;color:#75867D;margin-top:7px;">
                {note}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def heading(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def chart_layout(fig, height=370):
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial",
            color="#29483E",
            size=13
        ),
        title=dict(
            font=dict(size=19, color="#173D35"),
            x=0.03
        ),
        margin=dict(l=25, r=25, t=65, b=35),
        legend=dict(
            font=dict(color="#29483E")
        ),
        xaxis=dict(
            title_font=dict(color="#29483E"),
            tickfont=dict(color="#527064"),
            gridcolor="#EDF1EC"
        ),
        yaxis=dict(
            title_font=dict(color="#29483E"),
            tickfont=dict(color="#527064"),
            gridcolor="#EDF1EC"
        )
    )
    return fig


# ==================================================
# MACHINE LEARNING MODEL
# ==================================================

@st.cache_resource
def train_model(data):

    X = data.drop(columns=["Attrition"])
    y = data["Attrition"].map({"No": 0, "Yes": 1})

    numeric_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_cols
        )
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            )
        )
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    return (
        pipeline, X_train, X_test,
        y_train, y_test, predictions,
        accuracy, matrix, numeric_cols, categorical_cols
    )


try:
    (
        model, X_train, X_test,
        y_train, y_test, predictions,
        accuracy, matrix, numeric_cols, categorical_cols
    ) = train_model(df)

except Exception as e:
    st.error(f"Model training error: {e}")
    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.markdown(
    """
    <div style="padding:12px 0 20px 0;">
        <div style="font-size:27px;font-weight:800;color:white;">
            🌿 HR ANALYTICS
        </div>
        <div style="font-size:13px;color:#DCE9DF;">
            Workforce Intelligence Platform
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Attrition Analysis",
        "Department Insights",
        "Salary Insights",
        "Employee Insights",
        "ML Prediction",
        "Risk Analysis",
        "HR Recommendations",
        "Download Reports"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("DATA FILTERS")

departments = (
    ["All"] + sorted(df["Department"].dropna().unique().tolist())
    if "Department" in df else ["All"]
)

genders = (
    ["All"] + sorted(df["Gender"].dropna().unique().tolist())
    if "Gender" in df else ["All"]
)

selected_department = st.sidebar.selectbox(
    "Department", departments
)

selected_gender = st.sidebar.selectbox(
    "Gender", genders
)

filtered = df.copy()

if selected_department != "All" and "Department" in filtered:
    filtered = filtered[filtered["Department"] == selected_department]

if selected_gender != "All" and "Gender" in filtered:
    filtered = filtered[filtered["Gender"] == selected_gender]

if filtered.empty:
    st.warning("No employees found for the selected filters.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.caption("HR ANALYTICS PRO | 2026")


# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <h1>HR Analytics Dashboard</h1>
        <p>Employee Attrition & Workforce Intelligence</p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 1. EXECUTIVE OVERVIEW
# ==================================================

if page == "Executive Overview":

    heading("Executive Overview")

    total = len(filtered)
    left = int((filtered["Attrition"] == "Yes").sum())
    active = total - left
    rate = left / total * 100

    avg_age = filtered["Age"].mean() if "Age" in filtered else 0

    avg_salary = (
        filtered["MonthlyIncome"].mean()
        if "MonthlyIncome" in filtered else 0
    )

    avg_years = (
        filtered["YearsAtCompany"].mean()
        if "YearsAtCompany" in filtered else 0
    )

    a, b, c = st.columns(3)

    with a:
        metric_card("TOTAL EMPLOYEES", f"{total:,}", "Selected workforce")

    with b:
        metric_card("ATTRITION RATE", f"{rate:.1f}%", "Recorded departures")

    with c:
        metric_card("ACTIVE EMPLOYEES", f"{active:,}", "Employees remaining")

    a, b, c = st.columns(3)

    with a:
        metric_card("EMPLOYEES LEFT", left)

    with b:
        metric_card("AVERAGE AGE", f"{avg_age:.1f} years")

    with c:
        metric_card("AVERAGE TENURE", f"{avg_years:.1f} years")

    heading("Workforce Analytics")

    col1, col2 = st.columns(2)

    with col1:
        status = filtered["Attrition"].value_counts().reset_index()
        status.columns = ["Status", "Employees"]

        fig = px.pie(
            status,
            names="Status",
            values="Employees",
            hole=0.58,
            color="Status",
            color_discrete_map=COLORS,
            title="Employee Attrition Distribution"
        )
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    with col2:
        if "Department" in filtered:
            dept = filtered.groupby("Department").agg(
                Total=("Attrition", "count"),
                Left=("Attrition", lambda x: (x == "Yes").sum())
            ).reset_index()

            dept["Attrition Rate"] = dept["Left"] / dept["Total"] * 100

            fig = px.bar(
                dept,
                x="Department",
                y="Attrition Rate",
                text_auto=".1f",
                color="Attrition Rate",
                color_continuous_scale=["#DCE9DF", "#245447"],
                title="Department Attrition Rate"
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    if "Age" in filtered:
        fig = px.histogram(
            filtered,
            x="Age",
            color="Attrition",
            barmode="overlay",
            opacity=0.8,
            color_discrete_map=COLORS,
            title="Employee Age Distribution"
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    if "MonthlyIncome" in filtered:
        heading("Salary Overview")
        metric_card(
    "AVERAGE MONTHLY INCOME",
    money(avg_salary),
    "Average employee monthly salary"
)


# ==================================================
# 2. ATTRITION ANALYSIS
# ==================================================

elif page == "Attrition Analysis":

    heading("Employee Attrition Analysis")

    left = filtered[filtered["Attrition"] == "Yes"]

    a, b = st.columns(2)

    with a:
        metric_card("EMPLOYEES LEFT", len(left))

    with b:
        metric_card(
            "ATTRITION RATE",
            f"{len(left)/len(filtered)*100:.1f}%"
        )

    dimensions = [
        ("Gender", "Gender-wise Attrition"),
        ("JobRole", "Job Role-wise Attrition"),
        ("EducationField", "Education Field-wise Attrition"),
        ("MaritalStatus", "Marital Status-wise Attrition"),
        ("BusinessTravel", "Business Travel-wise Attrition"),
        ("OverTime", "Overtime-wise Attrition")
    ]

    for col, title in dimensions:
        if col in filtered:
            result = filtered.groupby(col).agg(
                Total=("Attrition", "count"),
                Left=("Attrition", lambda x: (x == "Yes").sum())
            ).reset_index()

            result["Attrition Rate"] = result["Left"] / result["Total"] * 100

            fig = px.bar(
                result,
                x=col,
                y="Attrition Rate",
                text_auto=".1f",
                color="Attrition Rate",
                color_continuous_scale=["#DCE9DF", "#245447"],
                title=title
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)

    if "YearsAtCompany" in filtered:
        fig = px.histogram(
            filtered,
            x="YearsAtCompany",
            color="Attrition",
            barmode="group",
            color_discrete_map=COLORS,
            title="Attrition by Years at Company"
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)


# ==================================================
# 3. DEPARTMENT INSIGHTS
# ==================================================

elif page == "Department Insights":

    heading("Department Insights")

    if "Department" not in filtered:
        st.warning("Department information unavailable.")

    else:
        dept = filtered.groupby("Department").agg(
            Employees=("Attrition", "count"),
            Attrition_Count=("Attrition", lambda x: (x == "Yes").sum())
        ).reset_index()

        dept["Attrition Rate"] = (
            dept["Attrition_Count"] / dept["Employees"] * 100
        )

        st.dataframe(dept, use_container_width=True, hide_index=True)

        fig = px.bar(
            dept,
            x="Department",
            y="Employees",
            color="Attrition Rate",
            text="Employees",
            color_continuous_scale=["#DCE9DF", "#245447"],
            title="Department Workforce Comparison"
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)

        if "JobRole" in filtered:
            fig = px.sunburst(
                filtered,
                path=["Department", "JobRole"],
                color="Attrition",
                color_discrete_map=COLORS,
                title="Department and Job Role Structure"
            )
            st.plotly_chart(
                chart_layout(fig, 470),
                use_container_width=True
            )

        if "JobSatisfaction" in filtered:
            satisfaction = filtered.groupby(
                "Department"
            )["JobSatisfaction"].mean().reset_index()

            fig = px.bar(
                satisfaction,
                x="Department",
                y="JobSatisfaction",
                color="JobSatisfaction",
                color_continuous_scale=["#DCE9DF", "#245447"],
                title="Average Job Satisfaction"
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)


# ==================================================
# 4. SALARY INSIGHTS
# ==================================================

elif page == "Salary Insights":

    heading("Salary & Compensation Insights")

    if "MonthlyIncome" not in filtered:
        st.warning("Salary data unavailable.")

    else:
        avg = filtered["MonthlyIncome"].mean()
        highest = filtered["MonthlyIncome"].max()
        lowest = filtered["MonthlyIncome"].min()

        a, b, c = st.columns(3)

        with a:
            metric_card("AVERAGE SALARY", money(avg))

        with b:
            metric_card("HIGHEST SALARY", money(highest))

        with c:
            metric_card("LOWEST SALARY", money(lowest))

        fig = px.histogram(
            filtered,
            x="MonthlyIncome",
            color="Attrition",
            barmode="overlay",
            opacity=0.8,
            color_discrete_map=COLORS,
            title="Monthly Salary Distribution"
        )
        st.plotly_chart(chart_layout(fig), use_container_width=True)

        if "JobRole" in filtered:
            salary = filtered.groupby(
                "JobRole"
            )["MonthlyIncome"].mean().reset_index()

            fig = px.bar(
                salary,
                x="JobRole",
                y="MonthlyIncome",
                color="MonthlyIncome",
                color_continuous_scale=["#DCE9DF", "#245447"],
                title="Average Salary by Job Role"
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)

        if "JobLevel" in filtered:
            fig = px.box(
                filtered,
                x="JobLevel",
                y="MonthlyIncome",
                color="Attrition",
                color_discrete_map=COLORS,
                title="Salary by Job Level"
            )
            st.plotly_chart(chart_layout(fig), use_container_width=True)


# ==================================================
# 5. EMPLOYEE INSIGHTS
# ==================================================

elif page == "Employee Insights":

    heading("Employee Explorer")

    employees = filtered.copy()

    if "EmployeeNumber" in employees:

        search = st.text_input("Search Employee ID")

        if search:
            employees = employees[
                employees["EmployeeNumber"].astype(str).str.contains(
                    search, case=False, na=False
                )
            ]

        st.dataframe(
            employees,
            use_container_width=True,
            hide_index=True
        )

        if not employees.empty:
            selected_id = st.selectbox(
                "View Employee Profile",
                employees["EmployeeNumber"].tolist()
            )

            person = employees[
                employees["EmployeeNumber"] == selected_id
            ].iloc[0]

            heading("Employee Profile")

            fields = [
                "Age", "Gender", "Department", "JobRole",
                "MonthlyIncome", "JobLevel", "YearsAtCompany",
                "JobSatisfaction", "WorkLifeBalance", "OverTime",
                "Education", "Attrition"
            ]

            profile = {
                field: person[field]
                for field in fields if field in person.index
            }

            a, b = st.columns(2)

            for i, (key, value) in enumerate(profile.items()):
                with (a if i % 2 == 0 else b):
                    st.markdown(
                        f"""
                        <div class="info-card">
                            <div style="font-size:12px;color:#75867D;">
                                {key}
                            </div>
                            <div style="font-size:19px;font-weight:700;
                                        color:#173D35;">
                                {value}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

    else:
        st.dataframe(employees, use_container_width=True)


# ==================================================
# 6. ML PREDICTION
# ==================================================

elif page == "ML Prediction":

    heading("AI Employee Attrition Prediction")

    st.markdown(
        """
        <div class="info-card">
            Enter employee details to estimate attrition probability
            using a Random Forest classification model.
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):

        input_values = {}

        left, right = st.columns(2)

        for i, col in enumerate(numeric_cols):
            with (left if i % 2 == 0 else right):
                minimum = float(df[col].min())
                maximum = float(df[col].max())
                default = float(df[col].median())

                if minimum == maximum:
                    input_values[col] = default
                else:
                    input_values[col] = st.number_input(
                        col,
                        min_value=minimum,
                        max_value=maximum,
                        value=default
                    )

        for i, col in enumerate(categorical_cols):
            with (left if i % 2 == 0 else right):
                options = sorted(
                    df[col].dropna().astype(str).unique().tolist()
                )
                if options:
                    input_values[col] = st.selectbox(col, options)

        submitted = st.form_submit_button("Predict Attrition Probability")

    if submitted:
        input_df = pd.DataFrame([input_values])
        input_df = input_df.reindex(columns=X_train.columns)

        probability = model.predict_proba(input_df)[0][1]
        prediction = "Yes" if probability >= 0.5 else "No"

        heading("Prediction Result")

        a, b = st.columns(2)

        with a:
            metric_card("PREDICTED ATTRITION", prediction)

        with b:
            metric_card(
                "ATTRITION PROBABILITY",
                f"{probability*100:.1f}%"
            )

        st.progress(float(probability))

        if probability >= 0.65:
            st.error("High estimated risk. Review the employee's situation.")
        elif probability >= 0.35:
            st.warning("Moderate estimated risk. Monitor relevant factors.")
        else:
            st.success("Low estimated risk according to this model.")

        st.caption(
            "Predictions are statistical estimates, not guaranteed outcomes."
        )


# ==================================================
# 7. RISK ANALYSIS
# ==================================================

elif page == "Risk Analysis":

    heading("Employee Risk Analysis")

    X_current = filtered.drop(columns=["Attrition"])
    probabilities = model.predict_proba(X_current)[:, 1]

    risk = filtered.copy()
    risk["Estimated Probability"] = probabilities * 100

    risk["Risk Level"] = np.select(
        [
            risk["Estimated Probability"] >= 65,
            risk["Estimated Probability"] >= 35
        ],
        ["High", "Medium"],
        default="Low"
    )

    high = int((risk["Risk Level"] == "High").sum())
    medium = int((risk["Risk Level"] == "Medium").sum())
    low = int((risk["Risk Level"] == "Low").sum())

    a, b, c = st.columns(3)

    with a:
        metric_card("HIGH RISK", high)

    with b:
        metric_card("MEDIUM RISK", medium)

    with c:
        metric_card("LOW RISK", low)

    counts = risk["Risk Level"].value_counts().reindex(
        ["High", "Medium", "Low"], fill_value=0
    ).reset_index()

    counts.columns = ["Risk Level", "Employees"]

    fig = px.pie(
        counts,
        names="Risk Level",
        values="Employees",
        hole=0.58,
        color="Risk Level",
        color_discrete_map=COLORS,
        title="Predicted Employee Risk Distribution"
    )
    fig.update_traces(textinfo="percent+label")

    st.plotly_chart(chart_layout(fig), use_container_width=True)

    heading("Highest Estimated Risk Employees")

    display_cols = [
        col for col in [
            "EmployeeNumber", "Department", "JobRole",
            "Estimated Probability", "Risk Level"
        ]
        if col in risk.columns
    ]

    risk = risk.sort_values(
        "Estimated Probability", ascending=False
    )

    st.dataframe(
        risk[display_cols].head(20),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Risk categories are model estimates, not confirmed employee intentions."
    )


# ==================================================
# 8. HR RECOMMENDATIONS
# ==================================================

elif page == "HR Recommendations":

    heading("Smart HR Recommendations")

    st.write(
        "Observations below are calculated from recorded workforce patterns."
    )

    recommendations = []

    if "OverTime" in filtered:
        overtime = filtered[filtered["OverTime"] == "Yes"]

        if not overtime.empty:
            rate = (overtime["Attrition"] == "Yes").mean() * 100
            recommendations.append((
                "Workload & Overtime",
                f"Overtime group attrition rate: {rate:.1f}%",
                "Review workload distribution, overtime and work-life balance."
            ))

    if "JobSatisfaction" in filtered:
        low = filtered[filtered["JobSatisfaction"] <= 2]

        if not low.empty:
            rate = (low["Attrition"] == "Yes").mean() * 100
            recommendations.append((
                "Job Satisfaction",
                f"Low-satisfaction group attrition rate: {rate:.1f}%",
                "Conduct feedback sessions and employee engagement reviews."
            ))

    if "YearsAtCompany" in filtered:
        new = filtered[filtered["YearsAtCompany"] <= 2]

        if not new.empty:
            rate = (new["Attrition"] == "Yes").mean() * 100
            recommendations.append((
                "Early Employee Retention",
                f"Employees with two or fewer years: {rate:.1f}% attrition rate",
                "Improve onboarding, mentoring and career development."
            ))

    if "MonthlyIncome" in filtered:
        lower = filtered[
            filtered["MonthlyIncome"] <= filtered["MonthlyIncome"].median()
        ]

        if not lower.empty:
            rate = (lower["Attrition"] == "Yes").mean() * 100
            recommendations.append((
                "Compensation Review",
                f"Lower-income group attrition rate: {rate:.1f}%",
                "Review salary bands, pay fairness and career progression."
            ))

    if recommendations:
        for title, finding, action in recommendations:
            st.markdown(
                f"""
                <div class="info-card">
                    <h4 style="color:#173D35;">{title}</h4>
                    <p>{finding}</p>
                    <p><b>Suggested action:</b> {action}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("No recommendation data available.")

    heading("HR Action Checklist")

    actions = [
        "Conduct employee engagement surveys",
        "Review workload and overtime",
        "Improve onboarding and mentoring",
        "Create career growth opportunities",
        "Review compensation and recognition",
        "Monitor attrition trends regularly"
    ]

    for i, action in enumerate(actions):
        st.checkbox(action, key=f"hr_action_{i}")


# ==================================================
# 9. DOWNLOAD REPORTS
# ==================================================

elif page == "Download Reports":

    heading("Download HR Reports")

    st.markdown(
        """
        <div class="info-card">
            Export the selected employee dataset or download
            a PDF summary of workforce analytics.
        </div>
        """,
        unsafe_allow_html=True
    )

    heading("Employee Dataset - CSV")

    csv_data = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Employee CSV",
        data=csv_data,
        file_name="HR_Employee_Report.csv",
        mime="text/csv"
    )

    heading("HR Summary - PDF")

    total = len(filtered)
    left = int((filtered["Attrition"] == "Yes").sum())
    rate = left / total * 100 if total else 0

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4

    pdf.setFillColorRGB(0.09, 0.24, 0.21)
    pdf.rect(0, height - 100, width, 100, fill=1)

    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(45, height - 60, "HR Analytics Report")

    pdf.setFillColorRGB(0.15, 0.29, 0.24)
    pdf.setFont("Helvetica-Bold", 15)

    y = height - 145
    pdf.drawString(45, y, "Workforce Summary")

    y -= 35
    pdf.setFont("Helvetica", 12)

    lines = [
        f"Total Employees: {total}",
        f"Employees Left: {left}",
        f"Attrition Rate: {rate:.2f}%",
        f"Model Test Accuracy: {accuracy*100:.2f}%",
        "",
        "Report Information",
        "This report summarizes the selected employee dataset.",
        "Machine learning accuracy is measured on held-out test data.",
        "Predictions are estimates and not guaranteed outcomes.",
        "",
        "Generated by HR Analytics Pro"
    ]

    for line in lines:
        if y < 70:
            pdf.showPage()
            y = height - 60
            pdf.setFont("Helvetica", 12)

        pdf.drawString(45, y, line)
        y -= 25

    pdf.save()
    buffer.seek(0)

    st.download_button(
        "Download HR PDF Summary",
        data=buffer,
        file_name="HR_Analytics_Report.pdf",
        mime="application/pdf"
    )

    heading("Machine Learning Performance")

    st.metric("Test Accuracy", f"{accuracy*100:.2f}%")

    st.write("Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual No", "Actual Yes"],
        columns=["Predicted No", "Predicted Yes"]
    )

    st.dataframe(matrix_df, use_container_width=True)

    st.write("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        target_names=["No Attrition", "Attrition"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown(
    """
    <div class="footer">
        🌿 HR ANALYTICS PRO<br>
        Employee Attrition & Workforce Intelligence<br>
        Built with Python | Streamlit | Plotly | Scikit-learn
    </div>
    """,
    unsafe_allow_html=True
)
