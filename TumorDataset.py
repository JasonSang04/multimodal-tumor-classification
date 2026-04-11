import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertModel
from sklearn.preprocessing import StandardScaler

class TumorDataset(Dataset):
    def __init__(self, json_path, radiomics_dir, scaler=None, feature_dim=2048):
        with open(json_path, 'r') as f:
            self.data = json.load(f)
            
        self.patients = list(self.data.values())
        self.modalities = ['ax_t1', 'ax_t1c', 'ax_t2', 'ax_t2f']
        self.feature_dim = feature_dim
        
        self.class_map = {
            'Meningioma': 0,
            'Brain Metastase Tumour': 1,
            'Glioma': 2,
            'Tumors of the sellar region': 3,
            'Pineal tumour and Choroid plexus tumour': 4
        }
        
        self.radiomics_dir = radiomics_dir
        self.radiomics_data = self._load_radiomics()
        
        self.scaler = scaler
        if self.scaler is None:
            self._fit_radiomics_scaler()
        
        model_name = 'emilyalsentzer/Bio_ClinicalBERT'
        
        print(f"Loading {model_name}...")
        
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.text_encoder = BertModel.from_pretrained(model_name)
        
        self.device = torch.device('cpu')
        self.text_encoder.to(self.device)
        self.text_encoder.eval()
        
    def _load_radiomics(self):
        radiomics_dict = {}
        
        for mod in self.modalities:
            if 'train' in self.radiomics_dir:
                csv_path = os.path.join(self.radiomics_dir, f'{mod}_radiomics_train.csv')
            elif 'val' in self.radiomics_dir:
                csv_path = os.path.join(self.radiomics_dir, f'{mod}_radiomics_val.csv')
            else:
                csv_path = os.path.join(self.radiomics_dir, f'{mod}_radiomics_test.csv')
        
            df = pd.read_csv(csv_path)
            
            for col in ['rad_firstorder_Mean', 'rad_firstorder_Entropy', 
                    'rad_firstorder_90Percentile', 'rad_glcm_Contrast', 
                    'rad_glcm_JointEntropy']:
                df[col] = df[col].fillna(df[col].mean())
            
            radiomics_dict[mod] = df
        
        return radiomics_dict
        
    def _get_radiomics_for_patient(self, idx, mod):
        df = self.radiomics_data[mod]
        row = df.iloc[idx]
        
        features = [
            float(row['rad_firstorder_Mean']),
            float(row['rad_firstorder_Entropy']),
            float(row['rad_firstorder_90Percentile']),
            float(row['rad_glcm_Contrast']),
            float(row['rad_glcm_JointEntropy'])
        ]

        return features
    
    def _fit_radiomics_scaler(self):
        all_features = []
        for idx in range(len(self.patients)):
            features = []
            for mod in self.modalities:
                features.extend(self._get_radiomics_for_patient(idx, mod))
            all_features.append(features)
        
        self.scaler = StandardScaler()
        self.scaler.fit(np.array(all_features))
        print(f"Scaler fitted on {len(all_features)} samples.")
        
    def _extract_radiomics(self, idx):
        features = []
        for mod in self.modalities:
            features.extend(self._get_radiomics_for_patient(idx, mod))
        
        features = np.array(features)
        
        if self.scaler is not None:
            features = self.scaler.transform(features.reshape(1, -1))[0]
        
        return torch.tensor(features, dtype=torch.float)
    
    def __len__(self):
        return len(self.patients)
        
    def __getitem__(self, idx):
        patient = self.patients[idx]
        available_paths = patient['image_path']
        
        path_map = {}
        for p in available_paths:
            modality_name = p.split('/')[-2]
            path_map[modality_name] = p
            
        all_features = []
        for mod in self.modalities:
            if mod in path_map:
                file_path = path_map[mod]
                if os.path.exists(file_path):
                    data = np.load(file_path)
                    all_features.append(data)
                else:
                    all_features.append(np.zeros(self.feature_dim, dtype=np.float32))
            else:
                all_features.append(np.zeros(self.feature_dim, dtype=np.float32))
        
        image_tensor = np.concatenate(all_features)
        image_tensor = torch.from_numpy(image_tensor).float()
        
        report_text = patient['report'].lower()
        
        inputs = self.tokenizer(
            report_text,
            return_tensors='pt',
            padding='max_length',
            max_length=256,
            truncation=True
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.text_encoder(**inputs)
            text_embedding = outputs.last_hidden_state[:, 0, :]
            
        text_embedding = text_embedding.cpu().squeeze()
        
        radiomics_tensor = self._extract_radiomics(idx)
        
        label_str = patient['Overall_class']
        label_id = self.class_map.get(label_str, -1)
        label_tensor = torch.tensor(label_id, dtype=torch.long)
        
        final_input = torch.cat([image_tensor, text_embedding, radiomics_tensor])
        
        return final_input, label_tensor