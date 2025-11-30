# Course Recommender – IBM ML Capstone 🎓

End-to-end **machine learning course recommender system** built as the final capstone project for the **IBM Machine Learning Professional Certificate**.

It combines everything I learned across the 6-course series:
- Exploratory Data Analysis (EDA) and data cleaning
- Feature engineering & preprocessing pipelines
- Regression & classification models
- Unsupervised learning (clustering, dimensionality reduction)
- Neural networks from **perceptron → MLP → CNN → RNN/LSTM**
- Advanced deep learning concepts (autoencoders, VAEs, GANs, sequence models)
- Model evaluation & deployment with a **Streamlit web app**

---

## 🔗 Live Demo

👉 **Streamlit app:** [Try the recommender here](https://your-streamlit-app-url)

> In the app, you can:
> - Select courses you’ve already completed/audited  
> - Choose a recommendation model & tune hyperparameters  
> - Train the model and get **personalized course recommendations** in real time  

---

## 📌 Project Overview

This project builds a **personalized online course recommender system** on top of a course–enrollment dataset.

The workflow:

1. **EDA & Data Preparation**
   - Inspect missing values, skewed distributions, and user/item sparsity  
   - Clean and transform ratings, course metadata, and text fields  
   - Build interaction matrices and content representations (BoW, genres, etc.)

2. **Content-Based Recommendation (Unsupervised)**
   - **User profile model** using aggregated course content/genres
   - **Course–course similarity model** using BoW vectors and cosine similarity
   - **Clustering-based recommender**:
     - Cluster users based on their course profiles
     - Recommend popular courses within each cluster

3. **Collaborative Filtering (Supervised / Latent Representation)**
   - **KNN-based collaborative filtering**
   - **NMF-based matrix factorization**
   - **Neural network embedding model**:
     - Learn user & course embeddings
     - Concatenate embeddings and feed into an ANN to predict ratings
   - Additional experiments:
     - Regression with embedding features
     - Classification with embedding features

4. **Evaluation**
   - Train/test split on historical ratings
   - Compute **RMSE** for KNN CF, NMF CF, and neural embedding CF
   - Compare models and analyze which approach works best for this dataset

5. **Streamlit App**
   - Interactive interface to:
     - Select previously taken courses
     - Choose model + hyperparameters (e.g., top-N, similarity threshold)
     - Trigger training (for course similarity) and generate recommendations
   - Built with:
     - `streamlit`
     - `streamlit-aggrid` for interactive course selection table

---

## 🧠 Key ML Concepts Covered

- **Supervised Learning**
  - Linear / nonlinear regression
  - Logistic regression, tree-based models, ensemble methods
- **Unsupervised Learning**
  - Clustering (e.g., KMeans)
  - Dimensionality reduction (PCA, etc.)
- **Neural Networks & Deep Learning**
  - Perceptron, MLP
  - CNNs, RNNs, LSTMs
  - Representation learning with embeddings
- **Recommender Systems**
  - Content-based filtering
  - User-based and model-based collaborative filtering
  - Matrix factorization (NMF)
  - Neural embedding-based recommenders

---

## 🏗️ Tech Stack

- **Language:** Python
- **ML & Data:** `pandas`, `numpy`, `scikit-learn`, `scipy`
- **Recommender Logic:** custom content-based + CF implementations
- **Web App:** `streamlit`, `streamlit-aggrid`
- **Visualization:** `matplotlib`, `seaborn`

---

## 📁 Repository Structure

```text
.
├─ streamlit_recommender_app/
│   ├─ recommender_app.py      # Streamlit UI
│   ├─ backend.py              # Recommendation logic for the app
│   ├─ ratings.csv             # (Sample) ratings / interactions
│   ├─ course_processed.csv    # Cleaned course metadata
│   ├─ courses_bows.csv        # BoW features for content-based similarity
│   └─ sim.csv                 # Precomputed course–course similarity matrix
├─ notebooks/
│   ├─ 01_eda.ipynb
│   ├─ 02_content_user_profile.ipynb
│   ├─ 03_content_course_similarity.ipynb
│   ├─ 04_clustering_recommender.ipynb
│   ├─ 05_cf_knn_nmf.ipynb
│   └─ 06_cf_neural_embeddings.ipynb
├─ requirements.txt
└─ README.md
