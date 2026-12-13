
# ==========================================
# ASSIGNMENT 20 - TASK 6
# STREAMLIT MOVIE RECOMMENDATION APP
# ==========================================

import streamlit as st
import pandas as pd
import pickle
import os

# 1. Page Configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

# 2. Load Dataset and Similarity Matrix
@st.cache_data
def load_data():

    df = pd.read_csv("preprocessed_movies.csv")

    with open("models/similarity_matrix.pkl", "rb") as file:
        similarity_matrix = pickle.load(file)

    return df, similarity_matrix


df, similarity_matrix = load_data()

# 3. Recommendation Function
def recommend(item_name, top_n=5):

    movie_indices = df[
        df["title"].str.lower() == item_name.lower()
    ].index

    if len(movie_indices) == 0:
        return pd.DataFrame()

    movie_index = movie_indices[0]

    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = [
        item for item in similarity_scores
        if item[0] != movie_index
    ]

    top_movies = similarity_scores[:top_n]

    recommendations = []

    for index, score in top_movies:

        recommendations.append({
            "Movie": df.iloc[index]["title"],
            "Similarity Score": round(float(score), 4)
        })

    return pd.DataFrame(recommendations)


# 4. Application UI
st.title("🎬 Movie Recommendation System")

st.write(
    "Discover movies similar to your favorite movie "
    "using Content-Based Filtering and TF-IDF."
)

st.divider()

# 5. Movie Dropdown
movie_list = sorted(
    df["title"].dropna().unique().tolist()
)

selected_movie = st.selectbox(
    "Select a Movie",
    movie_list
)

# 6. Recommendation Button
if st.button("Get Recommendations", type="primary"):

    recommendations = recommend(
        selected_movie,
        top_n=5
    )

    st.subheader("Recommended Movies")

    if not recommendations.empty:

        for i, row in recommendations.iterrows():

            st.markdown(
                f"**{i + 1}. {row['Movie']}**"
            )

            st.caption(
                f"Similarity Score: {row['Similarity Score']}"
            )

    else:
        st.warning("No recommendations found.")

st.divider()

st.caption(
    "Built with Python, Pandas, Scikit-learn and Streamlit."
)
