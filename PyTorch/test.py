import torch
import pandas as pd
import numpy as np
from config import Config
from model import MultiModalClassifier
from TumorDataset import TumorDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

def test():
    cfg = Config()
    device = cfg.device
    print(f"Using device: {device}")
    
    train_dataset = TumorDataset(
        json_path=cfg.json_paths['train'],
        radiomics_dir=cfg.radiomics_paths['train'],
        clinical_path=cfg.clinical_paths['train'],
        image_pca_dim=cfg.image_pca_dim,
        bert_pca_dim=cfg.bert_pca_dim
    )
    
    test_dataset = TumorDataset(
        json_path=cfg.json_paths['test'],
        radiomics_dir=cfg.radiomics_paths['test'],
        clinical_path=cfg.clinical_paths['test'],
        scaler=train_dataset.scaler,
        clinical_encoder=train_dataset.clinical_encoder,
        image_pca=train_dataset.image_pca,
        bert_pca=train_dataset.bert_pca,
        image_pca_dim=cfg.image_pca_dim,
        bert_pca_dim=cfg.bert_pca_dim
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )
    
    model = MultiModalClassifier(
        input_dim=cfg.input_dim,
        num_classes=cfg.num_classes
    ).to(device)
    
    checkpoint = torch.load(os.path.join(cfg.save_dir, 'best_model.pth'), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    id_to_class = {v: k for k, v in train_dataset.class_map.items()}
    
    all_preds = []
    
    with torch.no_grad():
        for inputs, _ in tqdm(test_loader, desc='Testing'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            
    all_case_ids = test_dataset.case_ids
    pred_class_names = [id_to_class[p] for p in all_preds]
    
    submission = pd.DataFrame({
        'case_id': all_case_ids,
        'Overall_class': pred_class_names
    })
    
    submission.to_csv('submission_pt.csv', index=False)
    print(f"\nSubmission saved to submission_pt.csv")
    print(f"Test samples: {len(submission)}")
    
    return submission

if __name__ == '__main__':
    submission = test()