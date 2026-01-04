from data_manager.base_data_manager import BaseDataManager
import h5py
from torch.utils.data import DataLoader
import logging
import numpy as np
from tqdm import tqdm

class SequenceTaggingDataManager(BaseDataManager):
    
    def __init__(self, args, model_args, preprocessor, process_id=0, num_workers=1):

        super(SequenceTaggingDataManager, self).__init__(args, model_args, process_id, num_workers)
        self.attributes = self.load_attributes(args.data_file_path)
        self.preprocessor = preprocessor

    def read_instance_from_h5(self, data_file, index_list, desc=""):
        X = list()
        y = list()
        for idx in tqdm(index_list, desc="Loading data from h5 file." + desc):
            X.append([s.decode("utf-8") for s in data_file["X"][str(idx)][()]])
            y.append([s.decode("utf-8") for s in data_file["Y"][str(idx)][()]])
        return {"X": X, "y": y}
