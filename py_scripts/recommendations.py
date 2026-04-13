import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score
from scipy.sparse import csr_matrix, lil_matrix
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import implicit
import gc
from .utils import (
    count_keyword_in_text,
    count_weighted_keywords,
    prepare_sentences_from_mxm
)


class Recommendations:
    def __init__(self, mxm, tracks, triplets, tagtraum):
        self.mxm = mxm
        self.tracks = tracks
        self.triplets = triplets
        self.tagtraum = tagtraum
        self.listenings = None
        self.word2vec_model = None
    
    def join_data(self):
        agg_triplets = self.triplets.groupby('song_id')['play_count'].sum().reset_index()
        
        self.listenings = agg_triplets.merge(self.tracks[['song_id', 'artist', 'title', 'track_id']], on='song_id')
        
        self.listenings = self.listenings.merge(self.tagtraum[['track_id', 'majority_genre', 'minority_genre']], on='track_id', how='left')
    
    def top_250(self):
        result = (self.listenings.groupby(['artist', 'title'])['play_count']
                  .sum()
                  .sort_values(ascending=False)
                  .head(250)
                  .reset_index())
        result.index = range(1, len(result) + 1)
        return result[['artist', 'title', 'play_count']]
    
    def top_100_by_genres(self, genre):
        genre_tracks = self.listenings[(self.listenings['majority_genre'] == genre)]
        result = (genre_tracks.groupby(['artist', 'title'])['play_count']
                                            .sum()
                                            .sort_values(ascending=False)
                                            .head(100)
                                            .reset_index())
        
        result.index = range(1, len(result) + 1)
        return result[['artist', 'title', 'play_count']]
    
    def collections_base(self, keyword):
        merged = self.mxm.merge(self.listenings[['track_id', 'artist', 'title', 'play_count']],on='track_id',how='inner')
        merged['keyword_count'] = merged['word_count_str'].apply(lambda x: count_keyword_in_text(x, keyword))
        filtered = merged[merged['keyword_count'] > 0]
        
        result = (filtered.sort_values('keyword_count', ascending=False).drop_duplicates(['artist', 'title']).head(50))
        result = result.sort_values('play_count', ascending=False).reset_index(drop=True)

        result.index = range(1, len(result) + 1)

        return result[['artist', 'title', 'play_count']]
    
    def collections_word2vec(self, keyword):
        sentences = prepare_sentences_from_mxm(self.mxm)
        self.word2vec_model = Word2Vec(
                                sentences=sentences,
                                vector_size=100,
                                window=5,
                                min_count=3,
                                workers=4,
                                sg=1,
                                epochs=10
                            )
        
        word_weights = {keyword.lower(): 1.0}

        try:
            similar_words = self.word2vec_model.wv.most_similar(keyword.lower(), topn=15)
            for word, similarity in similar_words:
                word_weights[word] = similarity
        except KeyError:
            pass
        
        merged = self.mxm.merge(self.listenings[['track_id', 'artist', 'title', 'play_count']], on='track_id', how='inner')
        merged['weighted_score'] = merged['word_count_str'].apply(lambda x: count_weighted_keywords(x, word_weights))
        
        result = (merged[merged['weighted_score'] > 0]
                  .drop_duplicates(['artist', 'title'])
                  .sort_values('weighted_score', ascending=False)
                  .head(50))
        result = result.sort_values('play_count', ascending=False).reset_index(drop=True)

        if result.empty:
            return pd.DataFrame(columns=['artist', 'title', 'play_count'])
        
        result.index = range(1, len(result) + 1)
        return result[['artist', 'title', 'play_count']]
    
    def collections_classification(self, keyword, threshold=6, sample_size=10000):
        merged = self.mxm.merge(
            self.listenings[['track_id', 'artist', 'title', 'play_count']], 
            on='track_id', 
            how='inner'
        )
        
        merged['keyword_count'] = merged['word_count_str'].apply(lambda x: count_keyword_in_text(x, keyword))
        
        pos_samples = merged[merged['keyword_count'] >= threshold]
        neg_samples = merged[merged['keyword_count'] == 0]
        
        if len(pos_samples) == 0:
            print(f"Нет треков с keyword '{keyword}' (threshold={threshold})")
            return pd.DataFrame(columns=['artist', 'title', 'play_count'])
        
        neg_samples = neg_samples.sample(n=min(len(pos_samples) * 2, len(neg_samples), sample_size))
        train_data = pd.concat([pos_samples, neg_samples])
        
        def extract_words(text):
            if pd.isna(text):
                return []
            words = []
            for pair in text.split(','):
                if ':' in pair:
                    word, _ = pair.split(':')
                    words.append(word.lower())
            return ' '.join(words)
        
        train_data['text'] = train_data['word_count_str'].apply(extract_words)
        
        vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2))
        X = vectorizer.fit_transform(train_data['text'])
        y = (train_data['keyword_count'] >= threshold).astype(int)
        
        clf = LogisticRegression(max_iter=500, random_state=21, C=0.1)
        clf.fit(X, y)
        
        candidate_tracks = merged[merged['keyword_count'] > 0].copy()
        if len(candidate_tracks) > 5000:
            candidate_tracks = candidate_tracks.nlargest(5000, 'keyword_count')
        
        candidate_tracks['text'] = candidate_tracks['word_count_str'].apply(extract_words)
        X_pred = vectorizer.transform(candidate_tracks['text'])
        candidate_tracks['probability'] = clf.predict_proba(X_pred)[:, 1]
        
        result = (candidate_tracks
                .sort_values(['probability', 'play_count'], ascending=[False, False])
                .head(50)
                .reset_index(drop=True))
        
        result.index = range(1, len(result) + 1)
        return result[['artist', 'title', 'play_count']]

    def prepare_sparse_matrix(self):
        users = self.triplets['user_id'].unique()
        songs = self.triplets['song_id'].unique()
        
        user_to_idx = {u: i for i, u in enumerate(users)}
        song_to_idx = {s: i for i, s in enumerate(songs)}
        
        rows = [user_to_idx[u] for u in self.triplets['user_id']]
        cols = [song_to_idx[s] for s in self.triplets['song_id']]
        data = self.triplets['play_count'].values.astype(np.float32)
        
        matrix = csr_matrix((data, (rows, cols)), shape=(len(users), len(songs)))
        
        del self.triplets
        gc.collect()

        return matrix, users, songs, user_to_idx, song_to_idx
    
    def train_als_model(self, sparse_matrix, factors=50, iterations=15):
        model = implicit.als.AlternatingLeastSquares(factors=factors, iterations=iterations)
        model.fit(sparse_matrix)
        return model
    
    def get_recommendations(self, model, sparse_matrix, users, user_id, k=10):
        mask = users == user_id
        if not mask.any():
            print("Пользователь не найден")
            return None
        
        user_idx = np.where(mask)[0][0]
        recommendations = model.recommend(user_idx, sparse_matrix[user_idx], N=k)
        return recommendations
    
    def get_similar_tracks(self, model, songs, track_id, k=10):
        track_info = self.tracks[self.tracks['song_id'] == track_id]
        if track_info.empty:
            print("Трек не найден")
            return None
        
        song_id = track_info.iloc[0]['song_id']
        
        mask = songs == song_id
        if not mask.any():
            print("Трек не найден в матрице")
            return None
        
        song_idx = np.where(mask)[0][0]
        similar = model.similar_items(song_idx, N=k+1)
        
        indices = similar[0][1:]  
        scores = similar[1][1:]  
        return (indices, scores)  
    
    def format_recommendations(self, recommendations, songs):
        if recommendations is None:
            return pd.DataFrame(columns=['artist', 'title'])
        
        indices = recommendations[0]  
        scores = recommendations[1]   

        result = []
        for i in range(len(indices)):
            idx = indices[i]
            song_id = songs[idx]
            score = scores[i]
            track_info = self.tracks[self.tracks['song_id'] == song_id]
            if not track_info.empty:
                result.append({
                    'artist': track_info.iloc[0]['artist'],
                    'title': track_info.iloc[0]['title'],
                    'likelihood': float(score)
                })
        
        df = pd.DataFrame(result)
        df.index = range(1, len(df) + 1)
        return df[['artist', 'title', 'likelihood']]
    
    def calculate_precision(self, model, train_matrix, test_matrix, k=10, num_users=100):
        precisions = []
        
        for user_idx in range(min(num_users, train_matrix.shape[0])):
            if test_matrix[user_idx].nnz == 0:
                continue
            
            recommendations = model.recommend(
                user_idx, 
                train_matrix[user_idx], 
                N=k,
                filter_already_liked_items=True
            )
            
            rec_indices = recommendations[0]
            test_indices = test_matrix[user_idx].nonzero()[1]
            
            hits = len(set(rec_indices) & set(test_indices))
            precision = hits / k
            precisions.append(precision)
        
        avg_precision = np.mean(precisions) if precisions else 0
        print(f"Average Precision@{k}: {avg_precision:.2%} (based on {len(precisions)} users)")
        
        return avg_precision