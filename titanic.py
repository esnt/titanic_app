import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# --- Page Configuration ---
st.set_page_config(
    page_title="Titanic Survival EDA",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Data Loading ---
@st.cache_data
def load_data():
    """Loads the Titanic dataset from a URL and does minor preprocessing."""
    url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
    df = pd.read_csv(url)
    # Simple preprocessing
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    # Create a more descriptive column for survival
    df['SurvivalStatus'] = df['Survived'].map({0: 'Did Not Survive', 1: 'Survived'})
    return df

df = load_data()

# --- App Title and Introduction ---
st.title("🚢 Titanic Survival Adventure: An EDA Story")
st.markdown("""
Welcome aboard! This interactive app lets you become a data detective.
We'll explore the famous Titanic dataset to uncover stories hidden within the data.
What factors influenced who survived the tragic maiden voyage? Let's investigate together!
""")

# --- Sidebar Controls ---
st.sidebar.header("🕵️‍♂️ Your Exploration Tools")

# --- Main App Body ---

# --- 1. Meet the Data Section ---
st.header("1. Meet the Passengers 🧑‍🤝‍🧑")
st.markdown("First, let's get acquainted with the dataset. Here's a glimpse of the information we have for each passenger.")

if st.checkbox("Show full passenger dataset", False):
    st.dataframe(df)
else:
    st.dataframe(df.head())

# --- 2. Survival by Demographics ---
st.header("2. Who Survived? A Look at Demographics 📊")
st.markdown("Did gender, ticket class, or port of departure play a role in survival? Select a category below to find out.")

# Dropdown to select a feature
feature_select = st.selectbox(
    "Choose a category to analyze survival rates:",
    ('Sex', 'Pclass', 'Embarked'),
    format_func=lambda x: {'Sex': 'Gender', 'Pclass': 'Ticket Class', 'Embarked': 'Port of Embarkation'}.get(x)
)

# Calculate survival rate and create chart
if feature_select:
    survival_counts = df.groupby([feature_select, 'SurvivalStatus']).size().reset_index(name='count')
    fig1 = px.bar(
        survival_counts,
        x=feature_select,
        y='count',
        color='SurvivalStatus',
        barmode='group',
        title=f"Survival Counts by {feature_select}",
        labels={
            "count": "Number of Passengers",
            feature_select: {'Sex': 'Gender', 'Pclass': 'Ticket Class', 'Embarked': 'Port of Embarkation'}.get(feature_select)
        },
        color_discrete_map={'Survived': '#2ca02c', 'Did Not Survive': '#d62728'}
    )
    fig1.update_layout(title_x=0.5, xaxis_title=None)
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown(f"**Insight:** This chart shows the raw counts of survivors and non-survivors based on the category you selected. Notice any strong patterns? It seems certain groups had a much higher chance of survival than others.")

# --- 3. Age & Fare Adventure ---
st.header("3. The Story of Age and Fare 💰")
st.markdown("Let's dig deeper into the continuous data we have: passenger age and the fare they paid. Does their distribution tell us anything?")

# Create two columns for side-by-side charts
col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Age Distribution")
    fig2 = px.histogram(
        df,
        x='Age',
        color='SurvivalStatus',
        nbins=50,
        marginal="box", # or "rug", "violin"
        title="Passenger Age Distribution by Survival Status",
        labels={"Age": "Age of Passenger"},
        color_discrete_map={'Survived': '#2ca02c', 'Did Not Survive': '#d62728'}
    )
    fig2.update_layout(title_x=0.5)
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    st.markdown("#### Fare vs. Age Scatter Plot")
    fig3 = px.scatter(
        df,
        x='Age',
        y='Fare',
        color='SurvivalStatus',
        title="Fare Paid vs. Passenger Age",
        labels={"Age": "Age of Passenger", "Fare": "Fare Paid (£)"},
        hover_name='Name',
        color_discrete_map={'Survived': '#2ca02c', 'Did Not Survive': '#d62728'}
    )
    fig3.update_layout(title_x=0.5)
    st.plotly_chart(fig3, use_container_width=True)

st.markdown("**Insight:** The histogram shows a large number of young adults on board. The scatter plot helps us see if there's a relationship between age, fare, and survival. Hover over points to see individual passenger details!")


# --- 4. Build a Passenger and Predict Survival ---
st.header("4. Could YOU Have Survived? 🤔")
st.markdown("Let's make this personal! Use the controls in the sidebar to create a hypothetical passenger profile. We'll then look at the survival rate for passengers with similar characteristics.")

# Sidebar controls for passenger creation
st.sidebar.subheader("Create Your Passenger Profile:")
p_class = st.sidebar.selectbox("Ticket Class:", (1, 2, 3))
p_sex = st.sidebar.radio("Gender:", ('male', 'female'))
p_age = st.sidebar.slider("Age:", 0, 80, 30)
p_embarked = st.sidebar.selectbox("Port of Embarkation:", ('S', 'C', 'Q'), format_func=lambda x: {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}.get(x))

# Filter data based on user input
filtered_df = df[
    (df['Pclass'] == p_class) &
    (df['Sex'] == p_sex) &
    (df['Embarked'] == p_embarked) &
    (df['Age'] >= p_age - 5) & (df['Age'] <= p_age + 5) # Age bracket
]

st.subheader("Your Passenger's Profile:")
port_name = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}.get(p_embarked)
st.markdown(f"""
- **Ticket Class:** `{p_class}`
- **Gender:** `{p_sex.capitalize()}`
- **Age:** `Around {p_age}`
- **Boarding Port:** `{port_name}`
""")

st.markdown("---")
st.subheader("Analysis of Similar Passengers:")

if not filtered_df.empty:
    survival_rate = filtered_df['Survived'].mean() * 100
    total_similar = len(filtered_df)
    survived_similar = len(filtered_df[filtered_df['Survived'] == 1])

    st.metric(
        label=f"Survival Chance for Similar Passengers ({survived_similar}/{total_similar} survived)",
        value=f"{survival_rate:.1f}%"
    )

    st.progress(int(survival_rate))

    st.markdown(f"Out of **{total_similar}** passengers with a similar profile, **{survived_similar}** survived. This gives a survival rate of **{survival_rate:.1f}%**.")

    # Show data for similar passengers
    if st.expander("See the data for these similar passengers"):
        st.dataframe(filtered_df[['Name', 'Age', 'Pclass', 'Sex', 'Embarked', 'SurvivalStatus']])
else:
    st.warning("No passengers in the dataset match your selected profile. Try adjusting the age or other criteria!")

# --- Footer ---
st.markdown("---")
st.markdown("App created for the Data Science Kickoff Event. Data exploration is the first and most important step in any data journey!")

