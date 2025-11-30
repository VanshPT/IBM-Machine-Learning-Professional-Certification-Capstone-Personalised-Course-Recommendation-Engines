import pandas as pd
import numpy as np

models = ("Course Similarity",
          "User Profile",
          "Clustering",
          "Clustering with PCA",
          "KNN",
          "NMF",
          "Neural Network",
          "Regression with Embedding Features",
          "Classification with Embedding Features")


def load_ratings():
    return pd.read_csv("ratings.csv")


def load_course_sims():
    return pd.read_csv("sim.csv")


def load_courses():
    df = pd.read_csv("course_processed.csv")
    df['TITLE'] = df['TITLE'].str.title()
    return df


def load_bow():
    return pd.read_csv("courses_bows.csv")


def add_new_ratings(new_courses):
    res_dict = {}
    if len(new_courses) > 0:
        # Create a new user id, max id + 1
        ratings_df = load_ratings()
        new_id = ratings_df['user'].max() + 1
        users = [new_id] * len(new_courses)
        ratings = [3.0] * len(new_courses)
        res_dict['user'] = users
        res_dict['item'] = new_courses
        res_dict['rating'] = ratings
        new_df = pd.DataFrame(res_dict)
        updated_ratings = pd.concat([ratings_df, new_df])
        updated_ratings.to_csv("ratings.csv", index=False)
        return new_id


def get_doc_dicts():
    bow_df = load_bow()
    # group by doc_index + doc_id to remove duplicates
    grouped_df = (
        bow_df.groupby(['doc_index', 'doc_id'])
              .max()
              .reset_index(drop=False)
              .sort_values('doc_index')
    )

    # ensure doc_id is string so it matches 'item' in ratings
    grouped_df['doc_id'] = grouped_df['doc_id'].astype(str)

    # index -> course_id
    idx_id_dict = grouped_df.set_index('doc_index')['doc_id'].to_dict()
    # course_id -> index
    id_idx_dict = {v: k for k, v in idx_id_dict.items()}

    del grouped_df
    return idx_id_dict, id_idx_dict



def course_similarity_recommendations(idx_id_dict, id_idx_dict, enrolled_course_ids, sim_matrix):
    all_courses = set(idx_id_dict.values())
    unselected_course_ids = all_courses.difference(enrolled_course_ids)
    # Create a dictionary to store your recommendation results
    res = {}
    # First find all enrolled courses for user
    for enrolled_course in enrolled_course_ids:
        for unselect_course in unselected_course_ids:
            if enrolled_course in id_idx_dict and unselect_course in id_idx_dict:
                idx1 = id_idx_dict[enrolled_course]
                idx2 = id_idx_dict[unselect_course]
                sim = sim_matrix[idx1][idx2]
                if unselect_course not in res:
                    res[unselect_course] = sim
                else:
                    if sim >= res[unselect_course]:
                        res[unselect_course] = sim
    res = {k: v for k, v in sorted(res.items(), key=lambda item: item[1], reverse=True)}
    return res


def train(model_name, params=None):
    """
    For now we only 'train' the Course Similarity model by
    recomputing the course–course similarity matrix (sim.csv)
    from the BoW features.
    """
    if model_name != models[0]:
        # no training implemented for other models yet
        return

    # 1) Load BoW features
    bow_df = load_bow()

    # Make sure rows are in doc_index order
    bow_df = bow_df.sort_values(["doc_index"])

    # 2) Select only feature columns (exclude id / index cols)
    feature_cols = [c for c in bow_df.columns if c not in ["doc_index", "doc_id"]]

    # Convert all selected columns to numeric; non-numeric (like 'iot') become NaN -> 0
    X = (
        bow_df[feature_cols]
        .apply(pd.to_numeric, errors="coerce")  # turn strings into NaN
        .fillna(0.0)                            # replace NaN with 0
        .to_numpy(dtype=float)
    )

    # 3) Cosine similarity: normalize rows then dot product
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = X / (norms + 1e-8)       # avoid division by zero
    sim_matrix = X_norm @ X_norm.T    # (n_courses x n_courses)

    # 4) Save to sim.csv so predict() can use it
    sim_df = pd.DataFrame(sim_matrix)
    sim_df.to_csv("sim.csv", index=False)



def predict(model_name, user_ids, params):
    # 1) Hyper-parameters (with defaults)
    sim_threshold = 0.6  # default similarity threshold
    if "sim_threshold" in params:
        # slider is 0–100; convert to 0.0–1.0
        sim_threshold = params["sim_threshold"] / 100.0

    top_k = None
    if "top_courses" in params:
        top_k = int(params["top_courses"])

    # 2) Load mappings and similarity matrix
    idx_id_dict, id_idx_dict = get_doc_dicts()
    sim_matrix = load_course_sims().to_numpy()

    # 3) Collect all recommendations in a list of dicts
    records = []

    for user_id in user_ids:
        # ------- Course Similarity model -------
        if model_name == models[0]:
            ratings_df = load_ratings()

            # make sure we treat course IDs as strings, consistent with doc_id
            user_ratings = ratings_df[ratings_df['user'] == user_id].copy()
            user_ratings['item'] = user_ratings['item'].astype(str)

            enrolled_course_ids = user_ratings['item'].tolist()
            if not enrolled_course_ids:
                continue

            # get similarity-based recommendations
            res = course_similarity_recommendations(
                idx_id_dict,
                id_idx_dict,
                enrolled_course_ids,
                sim_matrix
            )

            # res is already sorted by similarity (desc)
            for course_id, score in res.items():
                if score >= sim_threshold:
                    records.append({
                        "USER": user_id,
                        "COURSE_ID": course_id,
                        "SCORE": float(score),
                    })

        # ------- TODO: other models (User Profile, Clustering, etc.) -------
        elif model_name == models[1]:
            # User Profile model not implemented in backend yet
            # (use notebooks for now)
            pass
        elif model_name in (models[2], models[3], models[4],
                            models[5], models[6], models[7], models[8]):
            # Other models not yet wired into this Streamlit backend
            pass

    # 4) Build DataFrame
    if not records:
        return pd.DataFrame(columns=['USER', 'COURSE_ID', 'SCORE'])

    res_df = pd.DataFrame.from_records(records)

    # 5) If top_k is set, keep only top_k per user
    if top_k is not None and top_k > 0:
        res_df = (
            res_df.sort_values(["USER", "SCORE"], ascending=[True, False])
                  .groupby("USER")
                  .head(top_k)
                  .reset_index(drop=True)
        )

    return res_df
