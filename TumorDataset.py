import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertModel
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
import re

class TumorDataset(Dataset):
    def __init__(self, json_path, radiomics_dir, clinical_path, scaler=None, clinical_encoder=None, feature_dim=2048, 
                 image_pca=None, bert_pca=None, image_pca_dim=128, bert_pca_dim=64):
        with open(json_path, 'r') as f:
            self.data = json.load(f)
            
        clinical_df = pd.read_csv(clinical_path)
        self.case_ids = clinical_df['case_id'].tolist()
        
        self.case_id_to_patient = {}
        for case_id, patient in self.data.items():
            self.case_id_to_patient[int(case_id)] = patient
            
        self.patients = []
        for case_id in self.case_ids:
            self.patients.append(self.case_id_to_patient[case_id])
        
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
            
        self.clinical_path = clinical_path
        self.clinical_encoder = clinical_encoder
        self.clinical_data = self._load_clinical_info()
        
        model_name = 'emilyalsentzer/Bio_ClinicalBERT'
        
        print(f"Loading {model_name}...")
        
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.text_encoder = BertModel.from_pretrained(model_name)
        
        self.device = torch.device('cpu')
        self.text_encoder.to(self.device)
        self.text_encoder.eval()
        
        self.image_pca = image_pca
        self.bert_pca = bert_pca
        self.image_pca_dim = image_pca_dim
        self.bert_pca_dim = bert_pca_dim
        
        self.image_features = self._precompute_image()
        self.bert_embeddings = self._precompute_bert()
        
    def _precompute_image(self):
        all_images = []
    
        for idx, case_id in enumerate(self.case_ids):
            patient = self.patients[idx]
            available_paths = patient.get('image_path', [])
        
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
        
            image_features = np.concatenate(all_features)
            all_images.append(image_features)
    
        all_images = np.array(all_images)
    
        if self.image_pca is None:
            self.image_pca = PCA(n_components=self.image_pca_dim, random_state=42)
            all_images = self.image_pca.fit_transform(all_images)
        else:
            all_images = self.image_pca.transform(all_images)
    
        return torch.from_numpy(all_images).float()
    
    def _extract_report_text(self, report_data):
        if report_data is None:
            return ''
        if isinstance(report_data, dict):
            return ' '.join(str(v) for v in report_data.values())
        return str(report_data)
    
    def _precompute_bert(self):
        embeddings = []
        for patient in self.patients:
            report_data = patient.get('report', '')
            report = self._extract_report_text(report_data).lower()
            
            inputs = self.tokenizer(report, return_tensors='pt', padding='max_length', max_length=256, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                output = self.text_encoder(**inputs)
                embedding = output.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(embedding.squeeze())
    
        embeddings = np.array(embeddings)
    
        if self.bert_pca is None:
            self.bert_pca = PCA(n_components=self.bert_pca_dim, random_state=42)
            embeddings = self.bert_pca.fit_transform(embeddings)
        else:
            embeddings = self.bert_pca.transform(embeddings)
    
        print(f"BERT: {embeddings.shape[1]} dim, explained variance: {self.bert_pca.explained_variance_ratio_.sum():.3f}")
        return torch.from_numpy(embeddings).float()
        
    def _extract_report_features(self, report_data):
        report = self._extract_report_text(report_data).lower()
        
        features = [
            len(report),  # report_len
            1 if 'edema' in report else 0,
            1 if 'midline' in report else 0,
            1 if 'hydrocephalus' in report else 0,
            1 if 'multiple' in report else 0,
            1 if re.search(r'dura|dural|extra-axial|meningeal|falx', report) else 0,
            1 if re.search(r'broad base|dural tail', report) else 0,
            1 if re.search(r'metastasis|metastases', report) else 0,
            1 if re.search(r'ring enhancing|necrosis', report) else 0,
            1 if re.search(r'infiltrative|ill-defined', report) else 0,
            1 if re.search(r'cystic|cyst', report) else 0,
            1 if re.search(r'sellar|suprasellar|pituitary', report) else 0,
            1 if re.search(r'pineal|choroid plexus', report) else 0
        ]
        
        return torch.tensor(features, dtype=torch.float)
        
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
                
            case_id_to_row = {}
            for _, row in df.iterrows():
                case_id = int(row['case_id'])
                case_id_to_row[case_id] = row
            
            radiomics_dict[mod] = case_id_to_row
        
        return radiomics_dict
        
    def _get_radiomics_for_patient(self, case_id, mod):
        case_id_to_row = self.radiomics_data[mod]
        row = case_id_to_row[case_id]
        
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
        for case_id in self.case_ids:
            features = []
            for mod in self.modalities:
                features.extend(self._get_radiomics_for_patient(case_id, mod))
            all_features.append(features)
        
        self.scaler = StandardScaler()
        self.scaler.fit(np.array(all_features))
        print(f"Scaler fitted on {len(all_features)} samples.")
        
    def _extract_radiomics(self, idx):
        case_id = self.case_ids[idx]
        features = []
        for mod in self.modalities:
            features.extend(self._get_radiomics_for_patient(case_id, mod))
        
        features = np.array(features)
        
        if self.scaler is not None:
            features = self.scaler.transform(features.reshape(1, -1))[0]
        
        return torch.tensor(features, dtype=torch.float)
    
    def _get_location_parts(self, location):
        if pd.isna(location):
            return []
        loc = str(location).lower()
        parts = [p.strip() for p in re.split(',|and', loc)]
        return parts
    
    def _get_single_category(self, loc):
        if 'frontal' in loc:
            return 'Frontal_Lobe'
        if 'temporal' in loc:
            return 'Temporal_Lobe'
        if 'parietal' in loc:
            return 'Parietal_Lobe'
        if 'occipital' in loc:
            return 'Occipital_Lobe'
        if 'cerebellum' in loc or 'posterior fossa' in loc:
            return 'Cerebellum_PosteriorFossa'
        if 'ventricle' in loc or 'trigone' in loc:
            return 'Ventricular'
        if 'sellar' in loc or 'suprasellar' in loc:
            return 'Sellar_Suprasellar'
        if 'falx' in loc or 'mening' in loc or 'sinus' in loc or 'tentorium' in loc:
            return 'Meningeal_Falx'
        if 'cranial fossa' in loc or 'skull base' in loc or 'clinoid' in loc or 'petrous' in loc:
            return 'SkullBase_CranialFossa'
        if 'cerebellopontine' in loc:
            return 'Cerebellopontine_Angle'
        if 'basal ganglia' in loc or 'thalamus' in loc or 'corpus callosum' in loc:
            return 'Deep_Brain'
        if 'brainstem' in loc or 'pons' in loc or 'medulla' in loc:
            return 'Brainstem'
        return 'Other'
    
    def _aggregate_tumor_location(self, location):
        if pd.isna(location):
            return 'Unknown'
        parts = self._get_location_parts(location)
        if len(parts) == 1:
            return self._get_single_category(location)
        categories = set()
        for part in parts:
            categories.add(self._get_single_category(part))
        if len(categories) == 1:
            return categories.pop()
        else:
            return 'Multiple_Regions'
    
    def _load_clinical_info(self):
        df = pd.read_csv(self.clinical_path)
        
        df = df.set_index('case_id').reindex(self.case_ids).reset_index()
        
        df['Sex'] = df['Sex'].fillna('unknown')
        
        signal_cols = df.iloc[:, -4:]
        location_categories = df['Tumor Location'].apply(self._aggregate_tumor_location)
        
        categorical_df = pd.concat([df['Sex'], signal_cols, location_categories.rename('location_category')], axis=1)
        
        if self.clinical_encoder is None:
            self.clinical_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded = self.clinical_encoder.fit_transform(categorical_df)
        else:
            encoded = self.clinical_encoder.transform(categorical_df)
        
        age_median = df['Age'].median()
        age_col = df['Age'].fillna(age_median).values.reshape(-1, 1)
        
        location_count = df['Tumor Location'].apply(lambda x: len(self._get_location_parts(x))).values.reshape(-1, 1)
        
        regions = ['frontal', 'temporal', 'parietal', 'occipital', 
               'cerebellum', 'ventricle', 'falx', 'sellar', 'brainstem']
    
        region_features = []
        for region in regions:
            region_features.append(df['Tumor Location'].apply(
                lambda x: 1 if pd.notna(x) and region in str(x).lower() else 0
            ).values)
    
        location_stats = np.column_stack([location_count] + region_features)
        clinical_features = np.column_stack([age_col, encoded, location_stats])
        
        return clinical_features.astype(np.float32)
    
    def __len__(self):
        return len(self.patients)
        
    def __getitem__(self, idx):
        patient = self.patients[idx]
        
        image_tensor = self.image_features[idx]
        text_embedding = self.bert_embeddings[idx]
        
        report_data = patient.get('report', '')
        handcrafted_features = self._extract_report_features(report_data)
        
        radiomics_tensor = self._extract_radiomics(idx)
        
        clinical_tensor = torch.from_numpy(self.clinical_data[idx])
        
        label_str = patient.get('Overall_class', '-1')
        label_id = self.class_map.get(label_str, -1)
        label_tensor = torch.tensor(label_id, dtype=torch.long)
        
        final_input = torch.cat([image_tensor, text_embedding, handcrafted_features, radiomics_tensor, clinical_tensor])
        
        return final_input, label_tensor