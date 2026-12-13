
# ==========================================
# CONTENT-BASED MOVIE RECOMMENDATION SYSTEM
# STREAMLIT APPLICATION
# ==========================================

import streamlit as st
import pandas as pd
import pickle

from sklearn.metrics.pairwise import cosine_similarity

# 1. Page Configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

# 2. Load Dataset and TF-IDF Vectorizer
@st.cache_resource
def load_data():

    df = pd.read_csv("preprocessed_movies.csv")
    df = df.reset_index(drop=True)

    with open("models/tfidf_vectorizer.pkl", "rb") as file:
        tfidf = pickle.load(file)

    # Recreate TF-IDF vectors from cleaned text
    tfidf_matrix = tfidf.transform(
        df["clean_text"].fillna("")
    )

    return df, tfidf_matrix


df, tfidf_matrix = load_data()

# 3. Recommendation Function
def recommend(item_name, top_n=5):

    movie_indices = df[
        df["title"].str.lower() == item_name.lower()
    ].index

    if len(movie_indices) == 0:
        return pd.DataFrame()

    movie_index = movie_indices[0]

    # Calculate similarity only for the selected movie
    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort movie indices by similarity
    similar_indices = similarity_scores.argsort()[::-1]

    # Exclude selected movie itself
    similar_indices = [
        index for index in similar_indices
        if index != movie_index
    ]

    # Select top N movies
    top_indices = similar_indices[:top_n]

    recommendations = pd.DataFrame({
        "Movie": df.iloc[top_indices]["title"].values,
        "Similarity Score": [
            round(float(similarity_scores[index]), 4)
            for index in top_indices
        ]
    })

    return recommendations


# 4. Application UI
st.title("🎬 Movie Recommendation System")

st.write(
    "Discover movies similar to your favorite movie "
    "using TF-IDF and Content-Based Filtering."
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

    recommendations = recommend(selected_movie, top_n=5)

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
    "Built using Python, Pandas, Scikit-learn and Streamlit."
)
