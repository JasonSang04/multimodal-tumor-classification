import torch

class Config:
    json_paths = {
        'train': './data/train.json',
        'val': './data/val.json',
        'test': './data/test.json'
    }
    radiomics_paths = {
        'train': './radiomics_info/train',
        'val': './radiomics_info/val',
        'test': './radiomics_info/test'
    }
    clinical_paths = {
        'train': './clinical_information/train_patient_info.csv',
        'val': './clinical_information/val_patient_info.csv',
        'test': './clinical_information/test_patient_info.csv'
    }
    save_dir = './output/'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_workers = 4
    
    batch_size = 32
    num_epochs = 50
    warmup_epochs = 5
    learning_rate = 1e-3
    min_lr = 1e-6
    num_classes = 5
    weight_decay = 1e-4
    
    image_dim = 2048
    num_modalities = 4
    image_pca_dim = 128
    
    text_dim = 768
    bert_pca_dim = 64
    
    handcrafted_dim = 13
    radiomics_dim = 20
    clinical_dim = 49

    @property
    def input_dim(self):
        return self.image_pca_dim + self.bert_pca_dim + self.handcrafted_dim + self.radiomics_dim + self.clinical_dim