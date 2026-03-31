"""
Movie Recommendation System - Streamlit Web Application
Author: Lalitaditya Tickoo
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #e74c3c;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .movie-card {
        background: linear-gradient(135deg, #232526 0%, #414345 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        margin: 0.5rem 0;
        border-left: 4px solid #e74c3c;
    }
    .movie-title {
        font-size: 1.3rem;
        font-weight: bold;
        margin-bottom: 0.3rem;
    }
    .movie-genre {
        font-size: 0.9rem;
        color: #bbb;
    }
    .movie-score {
        font-size: 0.85rem;
        color: #f39c12;
        font-weight: bold;
    }
    .rec-header {
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def load_models():
    if not os.path.exists("models/cosine_sim.joblib"):
        st.error("Models not found! Please run python src/train.py first.")
        st.stop()
    cosine_sim = joblib.load("models/cosine_sim.joblib")
    indices = joblib.load("models/movie_indices.joblib")
    movies = pd.read_csv("models/movies.csv")
    metrics = joblib.load("models/metrics.joblib")
    return cosine_sim, indices, movies, metrics


def get_content_recommendations(title, cosine_sim, indices, movies, n=10):
    if title not in indices:
        return pd.DataFrame()
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    results = []
    for movie_idx, score in sim_scores:
        results.append({
            'title': movies['title'].iloc[movie_idx],
            'genres': movies['genres'].iloc[movie_idx],
            'similarity': score
        })
    return pd.DataFrame(results)


def main():
    st.markdown('<div class="main-header">🎬 Movie Recommendation System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Get personalized movie recommendations using Content-Based & Collaborative Filtering</div>', unsafe_allow_html=True)
    st.divider()
    
    cosine_sim, indices, movies, metrics = load_models()
    
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This app recommends movies using two ML approaches:
        
        **Content-Based:** Recommends movies with similar genres using TF-IDF and Cosine Similarity.
        
        **Author:** Lalitaditya Tickoo
        """)
        st.divider()
        st.header("Dataset Stats")
        st.metric("Total Movies", f"{metrics['n_movies']:,}")
        st.metric("Total Ratings", f"{metrics['n_ratings']:,}")
        st.metric("Total Users", f"{metrics['n_users']:,}")
        st.metric("Avg Rating", f"{metrics['avg_rating']:.2f} / 5.0")
    
    st.header("Find Movie Recommendations")
    movie_list = sorted(movies['title'].unique().tolist())
    
    col1, col2 = st.columns([3, 1])
    with col1:
        selected_movie = st.selectbox("Select a movie you like:", movie_list, index=0)
    with col2:
        n_recs = st.slider("Recommendations:", 3, 15, 8)
    
    movie_info = movies[movies['title'] == selected_movie].iloc[0]
    st.markdown(f"""
    <div class="rec-header">
        <div style="font-size: 1rem;">Because you liked</div>
        <div style="font-size: 1.8rem; font-weight: bold;">{selected_movie}</div>
        <div style="font-size: 0.9rem; opacity: 0.8;">Genres: {movie_info['genres']}</div>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("Get Recommendations", use_container_width=True):
        recommendations = get_content_recommendations(
            selected_movie, cosine_sim, indices, movies, n=n_recs
        )
        if len(recommendations) == 0:
            st.warning("No recommendations found for this movie.")
        else:
            st.subheader(f"Top {len(recommendations)} Recommended Movies")
            for idx, row in recommendations.iterrows():
                similarity_pct = row['similarity'] * 100
                stars = "+" * int(round(similarity_pct / 20)) + "-" * (5 - int(round(similarity_pct / 20)))
                st.markdown(f"""
                <div class="movie-card">
                    <div class="movie-title">🎬 {row['title']}</div>
                    <div class="movie-genre">Genres: {row['genres']}</div>
                    <div class="movie-score">Match: {similarity_pct:.1f}% [{stars}]</div>
                </div>
                """, unsafe_allow_html=True)
    
    st.divider()
    with st.expander("View Dataset Analysis"):
        if os.path.exists('plots/eda_analysis.png'):
            st.image('plots/eda_analysis.png', use_container_width=True)
        if os.path.exists('plots/similarity_heatmap.png'):
            st.image('plots/similarity_heatmap.png', use_container_width=True)
    
    st.divider()
    st.markdown("<p style='text-align: center; color: #888;'>Built by Lalitaditya Tickoo | 2026</p>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()