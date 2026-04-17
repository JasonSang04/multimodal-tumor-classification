import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, classification_report
from TumorDataset import TumorDataset
from config import Config
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE

def main():
    print("="*50)
    print("PCA + 随机森林 (含 Radiomics)")
    print("="*50)
    
    cfg = Config()
    
    # 1. 加载训练集和验证集
    print("\n加载训练数据...")
    train_dataset = TumorDataset(
        json_path=cfg.json_paths['train'],
        radiomics_dir=cfg.radiomics_paths['train'],
        clinical_path=cfg.clinical_paths['train'],
        scaler=None,
        clinical_encoder=None
        )
    
    print("加载验证数据...")
    val_dataset = TumorDataset(
        json_path=cfg.json_paths['val'],
        radiomics_dir=cfg.radiomics_paths['val'],
        clinical_path=cfg.clinical_paths['val'],
        scaler=train_dataset.scaler,
        clinical_encoder=train_dataset.clinical_encoder
        )
    
    # 2. 提取训练集特征
    print("\n提取训练集特征...")
    X_img_train = []
    X_txt_train = []
    X_rad_train = []
    X_cli_train = []
    y_train = []
    
    for i in range(len(train_dataset)):
        feat, label = train_dataset[i]
        image_part = feat[:8192].numpy()
        text_part = feat[8192:8960].numpy()
        radiomics_part = feat[8960:8980].numpy()
        clinical_part = feat[8980:].numpy()
        X_img_train.append(image_part)
        X_txt_train.append(text_part)
        X_rad_train.append(radiomics_part)
        X_cli_train.append(clinical_part)
        y_train.append(label)
        
        if (i+1) % 100 == 0:
            print(f"  训练集: 已处理 {i+1}/{len(train_dataset)}")
    
    # 3. 提取验证集特征
    print("\n提取验证集特征...")
    X_img_val = []
    X_txt_val = []
    X_rad_val = []
    X_cli_val = []
    y_val = []
    
    for i in range(len(val_dataset)):
        feat, label = val_dataset[i]
        image_part = feat[:8192].numpy()
        text_part = feat[8192:8960].numpy()
        radiomics_part = feat[8960:8980].numpy()
        clinical_part = feat[8980:].numpy()
        X_img_val.append(image_part)
        X_txt_val.append(text_part)
        X_rad_val.append(radiomics_part)
        X_cli_val.append(clinical_part)
        y_val.append(label)
        
        if (i+1) % 100 == 0:
            print(f"  验证集: 已处理 {i+1}/{len(val_dataset)}")
    
    X_img_train = np.array(X_img_train)
    X_txt_train = np.array(X_txt_train)
    X_rad_train = np.array(X_rad_train)
    X_cli_train = np.array(X_cli_train)
    X_img_val = np.array(X_img_val)
    X_txt_val = np.array(X_txt_val)
    X_rad_val = np.array(X_rad_val)
    X_cli_val = np.array(X_cli_val)
    y_train = np.array(y_train)
    y_val = np.array(y_val)
    
    print(f"\n训练集形状: 图像 {X_img_train.shape}, 文本 {X_txt_train.shape}, Radiomics {X_rad_train.shape}, Clinical {X_cli_train.shape}")
    print(f"验证集形状: 图像 {X_img_val.shape}, 文本 {X_txt_val.shape}, Radiomics {X_rad_val.shape}, Clinical {X_cli_val.shape}")
    
    # 4. PCA 降维（只在训练集上拟合）
    print("\n进行 PCA 降维...")
    
    # 图像: 8192 → 256
    print("  图像特征 8192 → 256...")
    pca_image = PCA(n_components=256, random_state=50)
    X_img_train_pca = pca_image.fit_transform(X_img_train)
    X_img_val_pca = pca_image.transform(X_img_val)
    img_var = pca_image.explained_variance_ratio_.sum()
    print(f"    保留方差: {img_var:.2%}")
    
    # 文本: 768 → 256
    print("  文本特征 768 → 256...")
    pca_text = PCA(n_components=256, random_state=50)
    X_txt_train_pca = pca_text.fit_transform(X_txt_train)
    X_txt_val_pca = pca_text.transform(X_txt_val)
    txt_var = pca_text.explained_variance_ratio_.sum()
    print(f"    保留方差: {txt_var:.2%}")
    
    # 拼接
    X_train_pca = np.concatenate([X_img_train_pca, X_txt_train_pca, X_rad_train, X_cli_train], axis=1)
    X_val_pca = np.concatenate([X_img_val_pca, X_txt_val_pca, X_rad_val, X_cli_val], axis=1)
    print(f"\n拼接后特征维度: {X_train_pca.shape[1]}")
    
    print(f"原始训练集分布: {np.bincount(y_train)}")
    
    # SMOTE 过采样
    print("\n应用 SMOTE...")
    smote = SMOTE(random_state=50)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_pca, y_train)
    print(f"平衡后分布: {np.bincount(y_train_balanced)}")

    # 计算权重
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, weights))
    print(f"类别权重: {class_weight_dict}")
    
    # 5. 训练随机森林
    print("\n训练随机森林...")
    rf = RandomForestClassifier(
        n_estimators=200,        # 更多树，更稳定
        max_depth=15,            # 稍深一点
        min_samples_split=5,     # 内部节点再划分所需最小样本数
        min_samples_leaf=2,      # 叶子节点最少样本数
        max_features='sqrt',     # 每次分裂考虑 sqrt(512)≈22 个特征
        class_weight='balanced',
        random_state=50,
        n_jobs=4
    )
    rf.fit(X_train_balanced, y_train_balanced)
    
    # 6. 在验证集上评估
    print("\n评估结果:")
    y_pred = rf.predict(X_val_pca)
    f1 = f1_score(y_val, y_pred, average='weighted')
    
    print(f"\n{'='*50}")
    print(f"加权 F1 分数: {f1:.4f}")
    print(f"{'='*50}")
    
    print("\n各类别详细结果:")
    class_names = ['Meningioma', 'Metastase', 'Glioma', 'Sellar', 'Pineal']
    print(classification_report(y_val, y_pred, target_names=class_names))
    
    # 7. 可选：测试不同的维度分配
    print("\n" + "="*50)
    print("测试不同维度分配 (总维度512):")
    print("="*50)
    
    dim_configs = [
        (64, 448,  "图像64 + 文本448"),
        (256, 256, "图像256 + 文本256"),
        (320, 192, "图像320 + 文本192"),
        (384, 128, "图像384 + 文本128"),
        (448, 64,  "图像448 + 文本64"),
        (128, 128, "图像128 + 文本128"),
        (64, 64, "图像64 + 文本64"),
    ]
    
    for img_dim, txt_dim, name in dim_configs:
        pca_img = PCA(n_components=img_dim, random_state=50)
        pca_txt = PCA(n_components=txt_dim, random_state=50)
        
        X_img_train_pca = pca_img.fit_transform(X_img_train)
        X_img_val_pca = pca_img.transform(X_img_val)
        X_txt_train_pca = pca_txt.fit_transform(X_txt_train)
        X_txt_val_pca = pca_txt.transform(X_txt_val)
        
        X_train_pca_temp = np.concatenate([X_img_train_pca, X_txt_train_pca, X_rad_train, X_cli_train], axis=1)
        X_val_pca_temp = np.concatenate([X_img_val_pca, X_txt_val_pca, X_rad_val, X_cli_val], axis=1)
        
        smote_temp = SMOTE(random_state=42)
        X_train_balanced_temp, y_train_balanced_temp = smote_temp.fit_resample(X_train_pca_temp, y_train)
        
        rf_temp = RandomForestClassifier(
            n_estimators=200, 
            max_depth=15, 
            min_samples_split=5,     
            min_samples_leaf=2,     
            max_features='sqrt',    
            class_weight='balanced',
            random_state=50,
            n_jobs=4
        )
        
        rf_temp.fit(X_train_balanced_temp, y_train_balanced_temp)
        y_pred_temp = rf_temp.predict(X_val_pca_temp)
        f1_temp = f1_score(y_val, y_pred_temp, average='weighted')
        
        print(f"{name}: F1 = {f1_temp:.4f}")
    
    print("\n完成!")

if __name__ == '__main__':
    main()