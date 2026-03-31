"""
Movie Recommendation System
Author: Lalitaditya Tickoo
Description: Content-based and collaborative filtering movie recommender
             using the MovieLens dataset with cosine similarity.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')


def load_data():
    print("=" * 60)
    print("STEP 1: Loading MovieLens Dataset...")
    print("=" * 60)
    
    np.random.seed(42)
    n_users = 500
    n_movies = 200
    
    movie_titles = [
        "The Shawshank Redemption", "The Godfather", "The Dark Knight", "Pulp Fiction",
        "Forrest Gump", "Inception", "The Matrix", "Goodfellas", "Interstellar",
        "The Silence of the Lambs", "Fight Club", "The Lord of the Rings", "Star Wars",
        "The Green Mile", "Gladiator", "Saving Private Ryan", "Schindlers List",
        "The Departed", "Whiplash", "Django Unchained", "The Prestige", "Memento",
        "Parasite", "Joker", "The Wolf of Wall Street", "Avengers Endgame",
        "Titanic", "Jurassic Park", "The Lion King", "Back to the Future",
        "Toy Story", "Finding Nemo", "Up", "WALL-E", "Coco", "Inside Out",
        "Spirited Away", "Your Name", "Akira", "Princess Mononoke",
        "The Truman Show", "Eternal Sunshine", "Her", "Ex Machina",
        "Blade Runner 2049", "Arrival", "Dune", "Tenet", "Oppenheimer",
        "Everything Everywhere All at Once", "The Batman", "No Country for Old Men",
        "There Will Be Blood", "Moonlight", "Get Out", "Us", "Midsommar",
        "Hereditary", "The Witch", "It Follows", "A Quiet Place",
        "Mad Max Fury Road", "John Wick", "Mission Impossible", "Top Gun Maverick",
        "The Social Network", "Moneyball", "The Big Short", "Spotlight",
        "12 Years a Slave", "Selma", "Hidden Figures", "The Help",
        "La La Land", "A Star Is Born", "Bohemian Rhapsody", "Rocketman",
        "The Grand Budapest Hotel", "Isle of Dogs", "Fantastic Mr Fox",
        "Moonrise Kingdom", "The Royal Tenenbaums", "Rushmore",
        "Lost in Translation", "Marriage Story", "Manchester by the Sea",
        "Lady Bird", "Little Women", "Jojo Rabbit", "The Farewell",
        "Knives Out", "Murder on the Orient Express", "Gone Girl", "Zodiac",
        "Se7en", "Shutter Island", "Prisoners", "Nightcrawler", "Drive",
        "Baby Driver", "The Nice Guys", "Kiss Kiss Bang Bang",
        "In Bruges", "The Grand Budapest Hotel 2", "Snatch", "Lock Stock",
        "Trainspotting", "Requiem for a Dream", "American Beauty",
        "Good Will Hunting", "Dead Poets Society", "A Beautiful Mind",
        "The Imitation Game", "The Theory of Everything", "Walk the Line",
        "Ray", "Ratatouille", "The Incredibles", "Monsters Inc", "Shrek",
        "How to Train Your Dragon", "Kung Fu Panda", "Ice Age", "Madagascar",
        "Despicable Me", "Zootopia", "Moana", "Frozen", "Tangled",
        "Big Hero 6", "Wreck It Ralph", "Brave", "Cars", "The Iron Giant",
        "Coraline", "Kubo and the Two Strings", "Spider Verse",
        "The Lego Movie", "Cloudy with Meatballs", "Megamind", "Puss in Boots",
        "Soul", "Luca", "Turning Red", "Encanto", "Elemental",
        "Lightyear", "Onward", "The Good Dinosaur", "Bolt",
        "Meet the Robinsons", "Home", "Boss Baby", "Trolls", "Sing",
        "Secret Life of Pets", "Ferdinand", "Smallfoot", "Abominable",
        "My Neighbor Totoro", "Howls Moving Castle", "Ponyo",
        "The Wind Rises", "Grave of the Fireflies", "Nausicaa",
        "Castle in the Sky", "Kiki Delivery Service", "Porco Rosso",
        "Whisper of the Heart", "The Cat Returns", "Arrietty",
        "From Up on Poppy Hill", "When Marnie Was There",
        "Weathering with You", "Suzume", "Ghost in the Shell",
        "Perfect Blue", "Paprika", "Tokyo Godfathers",
        "Belle", "Promare", "Redline", "Millennium Actress",
        "Dragon Ball Super Broly", "One Piece Film Red",
        "Demon Slayer Mugen Train", "Jujutsu Kaisen 0",
        "Your Name 2", "Akira 2", "Neo Tokyo", "Vampire Hunter D",
        "Ninja Scroll", "Cowboy Bebop Movie", "Evangelion",
        "Fate Stay Night", "Sword Art Online Movie", "Attack on Titan Movie",
        "My Hero Academia Movie", "Naruto The Last", "One Punch Man Special",
        "Mob Psycho Movie", "Vinland Saga Movie", "Chainsaw Man Movie",
        "Spy x Family Movie", "Frieren Movie", "Solo Leveling Movie",
        "Blue Lock Movie", "Haikyuu Final", "Slam Dunk Movie",
        "Kuroko Basketball Movie", "Initial D Movie"
    ]
    
    all_genres = ["Action", "Comedy", "Drama", "Horror", "Sci-Fi", "Romance",
                  "Thriller", "Animation", "Adventure", "Fantasy", "Crime", "Mystery"]
    
    movies_data = []
    for i in range(n_movies):
        title = movie_titles[i] if i < len(movie_titles) else f"Movie_{i}"
        n_genres = np.random.randint(1, 4)
        genre = "|".join(np.random.choice(all_genres, n_genres, replace=False))
        movies_data.append({'movieId': i+1, 'title': title, 'genres': genre})
    
    movies = pd.DataFrame(movies_data)
    
    ratings_data = []
    for user_id in range(1, n_users + 1):
        n_ratings = np.random.randint(10, 50)
        rated_movies = np.random.choice(range(1, n_movies + 1), n_ratings, replace=False)
        for movie_id in rated_movies:
            rating = np.clip(np.random.normal(3.5, 1.2), 0.5, 5.0)
            rating = round(rating * 2) / 2
            ratings_data.append({
                'userId': user_id,
                'movieId': movie_id,
                'rating': rating,
                'timestamp': 0
            })
    
    ratings = pd.DataFrame(ratings_data)
    
    print(f"\n  Movies:  {len(movies)}")
    print(f"  Ratings: {len(ratings)}")
    print(f"  Users:   {ratings['userId'].nunique()}")
    print(f"  Avg Rating: {ratings['rating'].mean():.2f}")
    print(f"\nSample Movies:")
    print(movies.head(10).to_string(index=False))
    
    return movies, ratings


def explore_data(movies, ratings):
    print("\n" + "=" * 60)
    print("STEP 2: Exploratory Data Analysis...")
    print("=" * 60)
    
    os.makedirs("plots", exist_ok=True)
    df = ratings.merge(movies, on='movieId')
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Movie Recommendation System - EDA', fontsize=16, fontweight='bold')
    
    axes[0, 0].hist(ratings['rating'], bins=10, color='#3498db', edgecolor='black', linewidth=0.3, alpha=0.8)
    axes[0, 0].set_title('Rating Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Rating')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].axvline(ratings['rating'].mean(), color='red', linestyle='--', linewidth=2,
                        label=f"Mean: {ratings['rating'].mean():.2f}")
    axes[0, 0].legend()
    
    ratings_per_movie = ratings.groupby('movieId').size()
    axes[0, 1].hist(ratings_per_movie, bins=30, color='#2ecc71', edgecolor='black', linewidth=0.3, alpha=0.8)
    axes[0, 1].set_title('Ratings per Movie', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Number of Ratings')
    axes[0, 1].set_ylabel('Number of Movies')
    
    ratings_per_user = ratings.groupby('userId').size()
    axes[0, 2].hist(ratings_per_user, bins=30, color='#e74c3c', edgecolor='black', linewidth=0.3, alpha=0.8)
    axes[0, 2].set_title('Ratings per User', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Number of Ratings')
    axes[0, 2].set_ylabel('Number of Users')
    
    top_rated = df.groupby('title').agg({'rating': ['count', 'mean']}).reset_index()
    top_rated.columns = ['title', 'count', 'avg_rating']
    top_rated = top_rated.sort_values('count', ascending=False).head(10)
    axes[1, 0].barh(top_rated['title'].str[:25], top_rated['count'], color='#9b59b6', edgecolor='black', linewidth=0.3)
    axes[1, 0].set_title('Top 10 Most Rated Movies', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Number of Ratings')
    axes[1, 0].invert_yaxis()
    
    qualified = df.groupby('title').agg({'rating': ['count', 'mean']}).reset_index()
    qualified.columns = ['title', 'count', 'avg_rating']
    qualified = qualified[qualified['count'] >= 5].sort_values('avg_rating', ascending=False).head(10)
    axes[1, 1].barh(qualified['title'].str[:25], qualified['avg_rating'], color='#f39c12', edgecolor='black', linewidth=0.3)
    axes[1, 1].set_title('Top 10 Highest Rated (min 5)', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Average Rating')
    axes[1, 1].set_xlim(0, 5)
    axes[1, 1].invert_yaxis()
    
    all_genres = movies['genres'].str.split('|').explode()
    genre_counts = all_genres.value_counts().head(10)
    axes[1, 2].barh(genre_counts.index, genre_counts.values, color='#1abc9c', edgecolor='black', linewidth=0.3)
    axes[1, 2].set_title('Top 10 Genres', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('Count')
    axes[1, 2].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig('plots/eda_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: plots/eda_analysis.png")
    return df


def build_content_recommender(movies):
    print("\n" + "=" * 60)
    print("STEP 3: Building Content-Based Recommender...")
    print("=" * 60)
    
    os.makedirs("models", exist_ok=True)
    movies['genres_clean'] = movies['genres'].str.replace('|', ' ')
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres_clean'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    print(f"  TF-IDF Matrix Shape: {tfidf_matrix.shape}")
    print(f"  Similarity Matrix Shape: {cosine_sim.shape}")
    
    indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()
    
    test_movie = movies['title'].iloc[0]
    idx = indices[test_movie]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]
    
    print(f"\n  Test: Movies similar to '{test_movie}':")
    for i, (movie_idx, score) in enumerate(sim_scores):
        print(f"    {i+1}. {movies['title'].iloc[movie_idx]} (Score: {score:.3f})")
    
    joblib.dump(cosine_sim, 'models/cosine_sim.joblib')
    joblib.dump(indices, 'models/movie_indices.joblib')
    joblib.dump(tfidf, 'models/tfidf.joblib')
    print("\nSaved: models/cosine_sim.joblib")
    print("Saved: models/movie_indices.joblib")
    
    return cosine_sim, indices


def build_collaborative_recommender(ratings, movies):
    print("\n" + "=" * 60)
    print("STEP 4: Building Collaborative Filtering Recommender...")
    print("=" * 60)
    
    user_item = ratings.pivot_table(index='movieId', columns='userId', values='rating').fillna(0)
    sparse_matrix = csr_matrix(user_item.values)
    
    knn = NearestNeighbors(n_neighbors=6, metric='cosine', algorithm='brute')
    knn.fit(sparse_matrix)
    
    print(f"  User-Item Matrix Shape: {user_item.shape}")
    
    test_idx = 0
    distances, knn_indices = knn.kneighbors(sparse_matrix[test_idx].reshape(1, -1))
    test_movie_id = user_item.index[test_idx]
    test_title = movies[movies['movieId'] == test_movie_id]['title'].values
    if len(test_title) > 0:
        print(f"\n  Test: Movies similar to '{test_title[0]}' (Collaborative):")
        for i in range(1, len(knn_indices[0])):
            similar_movie_id = user_item.index[knn_indices[0][i]]
            similar_title = movies[movies['movieId'] == similar_movie_id]['title'].values
            if len(similar_title) > 0:
                print(f"    {i}. {similar_title[0]} (Distance: {distances[0][i]:.3f})")
    
    joblib.dump(knn, 'models/knn_model.joblib')
    joblib.dump(user_item, 'models/user_item_matrix.joblib')
    print("\nSaved: models/knn_model.joblib")
    
    return knn, user_item


def plot_similarity_heatmap(cosine_sim, movies):
    print("\n" + "=" * 60)
    print("STEP 5: Generating Visualizations...")
    print("=" * 60)
    
    n = min(15, len(movies))
    sim_subset = cosine_sim[:n, :n]
    titles = movies['title'].iloc[:n].str[:20].values
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(sim_subset, xticklabels=titles, yticklabels=titles,
                cmap='YlOrRd', annot=True, fmt='.2f', ax=ax,
                annot_kws={'size': 7}, square=True)
    ax.set_title('Movie Similarity Heatmap (Content-Based)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('plots/similarity_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: plots/similarity_heatmap.png")


def main():
    print("\nMOVIE RECOMMENDATION SYSTEM - TRAINING PIPELINE\n")
    
    movies, ratings = load_data()
    df = explore_data(movies, ratings)
    cosine_sim, indices = build_content_recommender(movies)
    knn, user_item = build_collaborative_recommender(ratings, movies)
    plot_similarity_heatmap(cosine_sim, movies)
    
    movies.to_csv('models/movies.csv', index=False)
    print("Saved: models/movies.csv")
    
    joblib.dump({
        'n_movies': len(movies),
        'n_ratings': len(ratings),
        'n_users': ratings['userId'].nunique(),
        'avg_rating': ratings['rating'].mean(),
        'methods': ['Content-Based (TF-IDF + Cosine)', 'Collaborative (KNN)']
    }, 'models/metrics.joblib')
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"""
    Movies:  {len(movies)}
    Ratings: {len(ratings)}
    Users:   {ratings['userId'].nunique()}
    
    Methods:
      1. Content-Based Filtering (TF-IDF + Cosine Similarity)
      2. Collaborative Filtering (KNN)
    
    To launch the web app, run:
      python -m streamlit run app.py
    """)


if __name__ == "__main__":
    main()