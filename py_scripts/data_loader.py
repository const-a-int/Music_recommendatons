import pandas as pd
from collections import defaultdict
import gc

class DataLoad():
    def __init__(self):
        self.unique_tracks = None
        self.mxm_dataset = None
        self.msd_tagtraum = None
        self.train_triplets = None

    def data_load(self, path = "data"):   
        chunk_iter = pd.read_csv(f"{path}/train_triplets.txt",
                                sep='\t', 
                                header=None, 
                                names=['user_id', 'song_id', 'play_count'],
                                chunksize=5000000)
        
        for chunk in chunk_iter:
            self.train_triplets = pd.concat([self.train_triplets, chunk], ignore_index=True)
            del chunk
            gc.collect()

        self.unique_tracks = pd.read_csv(f"{path}/p02_unique_tracks.txt", sep="<SEP>", header=None, names=['track_id','song_id','artist','title'], engine = 'python')

        self.msd_tagtraum = pd.read_csv(f"{path}/p02_msd_tagtraum_cd2.cls", sep='\t', comment='#', names=['track_id', 'majority_genre', 'minority_genre'])

        words_ = []
        data_raws = []

        with open(f"{path}/mxm_dataset_train.txt", 'r') as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith('#'):
                    continue
                elif stripped.startswith('%'):
                    words_ = line[1:].split(',')
                else:
                    data_raws.append(line)

        def parse_mxm(line):
            line_splited = line.split(',')
            track_id = line_splited[0]
            mxm_track_id = line_splited[1]
            word_dict = defaultdict(int)
            for pars in line_splited[2:]:
                if ":" in pars:
                    idx, cnt = pars.split(":")
                    word_dict[int(idx)] = int(cnt)
            word_count = ",".join(f"{words_[idx-1]}:{cnt}" for idx, cnt in word_dict.items())
            return track_id, mxm_track_id, word_count
            
        self.mxm_dataset = [parse_mxm(line) for line in data_raws]
        self.mxm_dataset = pd.DataFrame(self.mxm_dataset, columns=["track_id","mxm_track_id", "word_count_str"])
        self.mxm_dataset.dropna(inplace=True)

        return self.mxm_dataset, self.unique_tracks, self.msd_tagtraum, self.train_triplets