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
        'test': './radiomics_info/test',
    }
    save_dir = './output/'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_workers = 4
    
    batch_size = 16
    num_epochs = 50
    warmup_epochs = 5
    learning_rate = 1e-4
    min_lr = 1e-6
    num_classes = 5
    
    image_dim = 2048
    num_modalities = 4
    text_dim = 768

    @property
    def input_dim(self):
        return self.num_modalities * self.image_dim + self.text_dim