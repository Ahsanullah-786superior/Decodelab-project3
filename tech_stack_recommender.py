"""
DecodeLabs - Project 3: AI Recommendation Logic
Tech Stack Recommender

Maps a user's raw skills / career goals to the most relevant job roles
using Content-Based Filtering: TF-IDF feature weighting + Cosine Similarity.

Pipeline (Input -> Process -> Output):
    1. Ingestion  : capture user skills (min 3 inputs)
    2. Scoring    : TF-IDF vectorize + cosine similarity vs every job role
    3. Sorting    : rank roles by descending similarity score
    4. Filtering  : truncate to Top-N (default 3) to avoid choice overload

Also handles the "Cold Start" problem: if a user's skills share no
vocabulary with any role in the dataset (score = 0 everywhere), the
engine falls back to a Trending/Popular roles list instead of returning
an empty or meaningless result.
"""

import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TechStackRecommender:
    def __init__(self, dataset_path: str = "raw_skills.csv", top_n: int = 3):
        self.dataset_path = dataset_path
        self.top_n = top_n
        self.df = None
        self.vectorizer = None
        self.role_vectors = None
        self._load_and_fit()

    # ---------- Setup ----------
    def _load_and_fit(self):
        """Load the dataset and fit the shared TF-IDF vocabulary space."""
        self.df = pd.read_csv(self.dataset_path)
        self.df["skills"] = self.df["skills"].str.lower()

        # Shared vocabulary space: item (job role) documents are fit first,
        # the same vectorizer will later transform the user profile so both
        # live in the exact same numerical dimensions.
        self.vectorizer = TfidfVectorizer(token_pattern=r"[A-Za-z0-9\+\#\.]+")
        self.role_vectors = self.vectorizer.fit_transform(self.df["skills"])

        # "Trending" fallback for the Cold Start problem: most globally
        # common skills act as a proxy for "popular" roles.
        self.trending_roles = self.df["job_role"].head(3).tolist()

    # ---------- Step 1: Ingestion ----------
    @staticmethod
    def ingest(skills: list[str]) -> list[str]:
        """Capture and validate the user state (min 3 skills required)."""
        cleaned = [s.strip() for s in skills if s and s.strip()]
        if len(cleaned) < 3:
            raise ValueError(
                f"Project 3 requires a minimum of 3 user inputs for accurate "
                f"matching. Received {len(cleaned)}: {cleaned}"
            )
        return cleaned

    # ---------- Step 2: Scoring ----------
    def score(self, user_skills: list[str]) -> pd.Series:
        """Transform the user profile into the shared vector space and
        calculate Cosine Similarity against every job role."""
        user_doc = " ".join(user_skills).lower()
        user_vector = self.vectorizer.transform([user_doc])

        similarities = cosine_similarity(user_vector, self.role_vectors).flatten()
        return pd.Series(similarities, index=self.df["job_role"])

    # ---------- Step 3 & 4: Sorting + Filtering ----------
    def recommend(self, skills: list[str]) -> pd.DataFrame:
        user_skills = self.ingest(skills)
        scores = self.score(user_skills)

        ranked = scores.sort_values(ascending=False)

        # Cold Start check: user's vocabulary has zero overlap with dataset
        if ranked.iloc[0] == 0:
            fallback = pd.DataFrame({
                "job_role": self.trending_roles,
                "match_score": [None] * len(self.trending_roles),
                "note": ["Trending fallback (Cold Start)"] * len(self.trending_roles),
            })
            return fallback

        top = ranked.head(self.top_n).reset_index()
        top.columns = ["job_role", "match_score"]
        top["match_score"] = (top["match_score"] * 100).round(1).astype(str) + "%"
        return top


def main():
    engine = TechStackRecommender("raw_skills.csv", top_n=3)

    print("=" * 60)
    print(" DecodeLabs Tech Stack Recommender")
    print("=" * 60)

    # If skills are passed as CLI args, use them; otherwise prompt.
    if len(sys.argv) > 1:
        user_skills = sys.argv[1:]
    else:
        raw = input(
            "Enter at least 3 skills, comma-separated "
            "(e.g. Python, Cloud Computing, Automation): "
        )
        user_skills = raw.split(",")

    try:
        results = engine.recommend(user_skills)
    except ValueError as e:
        print(f"\nInput Error: {e}")
        sys.exit(1)

    print(f"\nInput skills: {[s.strip() for s in user_skills]}\n")

    if "note" in results.columns:
        print("No direct skill overlap found (Cold Start) -- showing trending roles:\n")
        for i, row in results.iterrows():
            print(f"  {i + 1}. {row['job_role']}")
    else:
        print("Top recommended career paths:\n")
        for i, row in results.iterrows():
            print(f"  {i + 1}. {row['job_role']:<28} {row['match_score']}")
    print()


if __name__ == "__main__":
    main()
