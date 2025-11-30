import streamlit as st
import pandas as pd
import time
import backend as backend

from st_aggrid import AgGrid
from st_aggrid.grid_options_builder import GridOptionsBuilder
from st_aggrid import GridUpdateMode, DataReturnMode

# Basic webpage setup
st.set_page_config(
    page_title="Course Recommender System",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------- Functions ------
# Load datasets
@st.cache
def load_ratings():
    return backend.load_ratings()


@st.cache
def load_course_sims():
    return backend.load_course_sims()


@st.cache
def load_courses():
    return backend.load_courses()


@st.cache
def load_bow():
    return backend.load_bow()


# Initialize the app by first loading datasets
def init__recommender_app():
    with st.spinner('Loading datasets...'):
        ratings_df = load_ratings()
        sim_df = load_course_sims()
        course_df = load_courses()
        course_bow_df = load_bow()

    # Select courses
    st.success('Datasets loaded successfully...')

    st.markdown("""---""")
    st.subheader("Select courses that you have audited or completed: ")

    # Build an interactive table for `course_df`
    gb = GridOptionsBuilder.from_dataframe(course_df)
    gb.configure_default_column(enablePivot=True, enableValue=True, enableRowGroup=True)
    gb.configure_selection(selection_mode="multiple", use_checkbox=True)
    gb.configure_side_bar()
    grid_options = gb.build()

    # Create a grid response
    response = AgGrid(
        course_df,
        gridOptions=grid_options,
        enable_enterprise_modules=True,
        update_mode=GridUpdateMode.MODEL_CHANGED,
        data_return_mode=DataReturnMode.FILTERED_AND_SORTED,
        fit_columns_on_grid_load=False,
    )

    selected_rows = response["selected_rows"]  # list of dicts

    if not selected_rows:
        # nothing selected yet
        results = pd.DataFrame(columns=["COURSE_ID", "TITLE"])
    else:
        # build DataFrame and keep only the columns we care about
        results = pd.DataFrame(selected_rows)
        # some grid configs add extra columns like '_selectedRowNodeInfo'
        keep_cols = [c for c in results.columns if c in ["COURSE_ID", "TITLE"]]
        results = results[keep_cols]

    st.subheader("Your courses: ")
    st.table(results)
    return results


def train(model_name, params):
    """
    Wrapper around backend.train so we can show Streamlit messages.
    Currently, only the 'Course Similarity' model actually trains.
    """
    if model_name == backend.models[0]:
        # Start training course similarity model
        with st.spinner('Training Course Similarity model...'):
            time.sleep(0.5)
            backend.train(model_name, params)
        st.success('Training finished! Similarity matrix (sim.csv) updated.')
    else:
        # Other models not wired to backend.train yet
        with st.spinner('Training...'):
            time.sleep(0.5)
        st.info(
            "Training is only implemented for the 'Course Similarity' model "
            "in this Streamlit demo. Other models were trained in the notebooks."
        )


def predict(model_name, user_ids, params):
    res = None
    # Start making predictions based on model name, test user ids, and parameters
    with st.spinner('Generating course recommendations...'):
        time.sleep(0.5)
        res = backend.predict(model_name, user_ids, params)
    st.success('Recommendations generated!')
    return res


# ------ UI ------
# Sidebar
st.sidebar.title('Personalized Learning Recommender')

# Initialize the app (main page)
selected_courses_df = init__recommender_app()

# Model selection selectbox
st.sidebar.subheader('1. Select recommendation models')
model_selection = st.sidebar.selectbox(
    "Select model:",
    backend.models
)

# Hyper-parameters for each model
params = {}
st.sidebar.subheader('2. Tune Hyper-parameters: ')

# Course similarity model
if model_selection == backend.models[0]:
    # Add a slider for selecting top courses
    top_courses = st.sidebar.slider(
        'Top courses',
        min_value=1, max_value=100,
        value=10, step=1
    )
    # Add a slider for choosing similarity threshold
    course_sim_threshold = st.sidebar.slider(
        'Course Similarity Threshold %',
        min_value=0, max_value=100,
        value=50, step=10
    )
    params['top_courses'] = top_courses
    params['sim_threshold'] = course_sim_threshold

# User profile model (not implemented in backend, but keep params for completeness)
elif model_selection == backend.models[1]:
    profile_sim_threshold = st.sidebar.slider(
        'User Profile Similarity Threshold %',
        min_value=0, max_value=100,
        value=50, step=10
    )
    params['profile_sim_threshold'] = profile_sim_threshold

# Clustering model (not implemented in backend, but keep params for completeness)
elif model_selection == backend.models[2]:
    cluster_no = st.sidebar.slider(
        'Number of Clusters',
        min_value=2, max_value=50,
        value=20, step=1
    )
    params['cluster_no'] = cluster_no

# Other models (KNN, NMF, Neural, Regression, Classification)
else:
    st.sidebar.caption(
        "For this demo, interactive hyper-parameters are only used for the "
        "Course Similarity, User Profile, and Clustering models."
    )

# Training
st.sidebar.subheader('3. Training: ')
training_button = st.sidebar.button("Train Model")
training_text = st.sidebar.text('')

# Start training process
if training_button:
    train(model_selection, params)

# Prediction
st.sidebar.subheader('4. Prediction')

pred_button = st.sidebar.button("Recommend New Courses")
if pred_button and selected_courses_df.shape[0] > 0:
    # Create a new id for current user session
    new_id = backend.add_new_ratings(selected_courses_df['COURSE_ID'].values)
    user_ids = [new_id]
    res_df = predict(model_selection, user_ids, params)

    if res_df is not None and not res_df.empty:
        # keep only COURSE_ID and SCORE, then merge with course info
        res_df = res_df[['COURSE_ID', 'SCORE']]
        course_df = load_courses()
        res_df = pd.merge(res_df, course_df, on=["COURSE_ID"]).drop('COURSE_ID', axis=1)
        st.subheader("Recommended courses:")
        st.table(res_df)
    else:
        st.warning("No recommendations were generated for this configuration.")
elif pred_button and selected_courses_df.shape[0] == 0:
    st.warning("Please select at least one course first before requesting recommendations.")
