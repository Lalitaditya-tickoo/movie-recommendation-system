

\# 🎬 Movie Recommendation System



A recommendation engine that suggests movies using Content-Based Filtering (TF-IDF + Cosine Similarity) and Collaborative Filtering (KNN) with an interactive Streamlit web app.



!\[Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge\&logo=python\&logoColor=white)

!\[scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange?style=for-the-badge\&logo=scikit-learn\&logoColor=white)

!\[Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red?style=for-the-badge\&logo=streamlit\&logoColor=white)



\---



\## Demo



!\[App Demo](plots/app\_screenshot.png)



\---



\## How It Works



\### Content-Based Filtering

Recommends movies with similar genres using TF-IDF vectorization on genre tags and cosine similarity to find closest matches.



\### Collaborative Filtering

Uses K-Nearest Neighbors on the user-item rating matrix to find movies that similar users enjoyed.



\---



\## Visualizations



\### EDA Analysis

!\[EDA](plots/eda\_analysis.png)



\### Movie Similarity Heatmap

!\[Similarity](plots/similarity\_heatmap.png)



\---



\## Tech Stack



\- \*\*Language:\*\* Python 3.8+

\- \*\*ML:\*\* scikit-learn (TF-IDF, Cosine Similarity, KNN)

\- \*\*Web App:\*\* Streamlit

\- \*\*Data:\*\* pandas, NumPy, SciPy

\- \*\*Visualization:\*\* matplotlib, seaborn



\---



\## Project Structure

```

movie-recommendation-system/

├── app.py                  # Streamlit web application

├── src/

│   ├── \_\_init\_\_.py

│   └── train.py            # Training pipeline

├── models/                 # Saved models (generated)

├── plots/                  # Visualizations (generated)

├── requirements.txt

├── .gitignore

└── README.md

```



\---



\## How to Run



1\. Clone the repository

```

git clone https://github.com/Lalitaditya-tickoo/movie-recommendation-system.git

cd movie-recommendation-system

```



2\. Install dependencies

```

pip install -r requirements.txt

```



3\. Train the models

```

python src/train.py

```



4\. Launch the web app

```

python -m streamlit run app.py

```



\---



\## Key Features



\- Two recommendation approaches: Content-Based and Collaborative Filtering

\- Interactive UI with movie selection dropdown and dark-themed movie cards

\- Similarity scores shown as percentage match

\- EDA visualizations including rating distributions and genre analysis

\- Similarity heatmap showing content relationships between movies



\---



\## What I Learned



\- Content-based filtering using TF-IDF and cosine similarity

\- Collaborative filtering with KNN on sparse user-item matrices

\- Building recommendation pipelines from scratch

\- Handling sparse matrices with SciPy

\- Interactive web apps with Streamlit for ML deployment



\---



\## Author



\*\*Lalitaditya Tickoo\*\*



\*Built as part of my Machine Learning portfolio | 2026\*

