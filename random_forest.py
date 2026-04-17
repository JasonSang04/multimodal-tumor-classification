import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report
from TumorDataset import TumorDataset
from imblearn.over_sampling import SMOTE
from config import Config
import pandas as pd

def main():
    cfg = Config()
    
    print("Loading data...")
    train_dataset = TumorDataset(
        json_path=cfg.json_paths['train'],
        radiomics_dir=cfg.radiomics_paths['train'],
        clinical_path=cfg.clinical_paths['train'],
    )
    
    val_dataset = TumorDataset(
        json_path=cfg.json_paths['val'],
        radiomics_dir=cfg.radiomics_paths['val'],
        clinical_path=cfg.clinical_paths['val'],
        scaler=train_dataset.scaler,
        clinical_encoder=train_dataset.clinical_encoder,
        image_pca=train_dataset.image_pca,
        bert_pca=train_dataset.bert_pca,
    )
    
    test_dataset = TumorDataset(
        json_path=cfg.json_paths['test'],
        radiomics_dir=cfg.radiomics_paths['test'],
        clinical_path=cfg.clinical_paths['test'],
        scaler=train_dataset.scaler,
        clinical_encoder=train_dataset.clinical_encoder,
        image_pca=train_dataset.image_pca,
        bert_pca=train_dataset.bert_pca,
    )
    
    print("Extracting features...")
    X_train, y_train = [], []
    for i in range(len(train_dataset)):
        feat, label = train_dataset[i]
        X_train.append(feat.numpy())
        y_train.append(label)
    
    X_val, y_val = [], []
    for i in range(len(val_dataset)):
        feat, label = val_dataset[i]
        X_val.append(feat.numpy())
        y_val.append(label)
        
    X_test = []
    for i in range(len(test_dataset)):
        feat, _ = test_dataset[i]
        X_test.append(feat.numpy())
    test_case_ids = test_dataset.case_ids
    
    X_train = np.array(X_train)
    X_val = np.array(X_val)
    X_test = np.array(X_test)
    y_train = np.array(y_train)
    y_val = np.array(y_val)
    
    print(f"Train set: {X_train.shape}, Validation set: {X_val.shape}, Test set: {X_test.shape}")
    
    print("SMOTE oversampling...")
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    
    print("Training Random Forest classifier...")
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=4)
    rf.fit(X_train_bal, y_train_bal)
    
    # ========== 新增：打印权重最大的20个特征 ==========
    feature_importances = rf.feature_importances_
    sorted_indices = np.argsort(feature_importances)[::-1]

    print("\n" + "="*60)
    print("Feature Importance Analysis (by index):")
    print("="*60)

    # 1. 打印Top 20索引
    print(f"\n{'Rank':<6} {'Index':<10} {'Importance':<12} {'Cumulative'}")
    print("-"*45)
    cumsum = 0
    for i, idx in enumerate(sorted_indices[:20], 1):
        cumsum += feature_importances[idx]
        print(f"{i:<6} {idx:<10} {feature_importances[idx]:<12.6f} {cumsum:.2%}")

    # 2. 统计信息
    print(f"\n{'Statistics':-^45}")
    print(f"Total features: {len(feature_importances)}")
    print(f"Top 1 index: {sorted_indices[0]} (importance: {feature_importances[sorted_indices[0]]:.6f})")
    print(f"Top 20 cumulative: {cumsum:.2%}")
    print(f"Zero importance features: {(feature_importances == 0).sum()}")
    
    
    print("Evaluating on validation set...")
    y_pred = rf.predict(X_val)
    print(f"Weighted F1: {f1_score(y_val, y_pred, average='weighted'):.4f}")
    print(classification_report(y_val, y_pred))
    
    print("Predicting on test set...")
    test_pred = rf.predict(X_test)
    
    label_reverse_map = {
        0: 'Meningioma',
        1: 'Brain Metastase Tumour',
        2: 'Glioma',
        3: 'Tumors of the sellar region',
        4: 'Pineal tumour and Choroid plexus tumour'
    }
    test_pred_labels = [label_reverse_map[p] for p in test_pred]
    
    submission = pd.DataFrame({
        'case_id': test_case_ids,
        'Overall_class': test_pred_labels
    })
    
    submission.to_csv('submission.csv', index=False)
    print("Predictions saved to submission.csv")

if __name__ == '__main__':
    main()