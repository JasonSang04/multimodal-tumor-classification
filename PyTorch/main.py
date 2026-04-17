from config import Config
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from model import MultiModalClassifier
from TumorDataset import TumorDataset
from runner import train_one_epoch, validate
import time
import os
import wandb
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

def main():
    start_time = time.time()
    
    cfg = Config()
    
    wandb.init(
        project="tumor-classification",
        name=f"multimodal_{time.strftime('%Y%m%d_%H%M%S')}",
        config={
            "batch_size": cfg.batch_size,
            "num_epochs": cfg.num_epochs,
            "warmup_epochs": cfg.warmup_epochs,
            "learning_rate": cfg.learning_rate,
            "min_lr": cfg.min_lr,
            "input_dim": cfg.input_dim,
            "num_classes": cfg.num_classes,
            "optimizer": "Adam",
            "scheduler": "Warmup+CosineAnnealing",
        }
    )

    device = cfg.device
    print(f"Using device: {device}")
    
    train_dataset = TumorDataset(
        json_path=cfg.json_paths['train'],
        radiomics_dir=cfg.radiomics_paths['train'],
        clinical_path=cfg.clinical_paths['train'],
        image_pca_dim=cfg.image_pca_dim,
        bert_pca_dim=cfg.bert_pca_dim
    )
    
    train_labels = [train_dataset.class_map[p['Overall_class']] for p in train_dataset.patients]
    class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    
    val_dataset = TumorDataset(
        json_path=cfg.json_paths['val'],
        radiomics_dir=cfg.radiomics_paths['val'],
        clinical_path=cfg.clinical_paths['val'],
        scaler=train_dataset.scaler,
        clinical_encoder=train_dataset.clinical_encoder,
        image_pca=train_dataset.image_pca,
        bert_pca=train_dataset.bert_pca,
        image_pca_dim=cfg.image_pca_dim,
        bert_pca_dim=cfg.bert_pca_dim
    )
    
    dataloaders = {}
    
    dataloaders['train'] = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers
    )
    
    dataloaders['val'] = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )

    model = MultiModalClassifier(
        input_dim=cfg.input_dim,
        num_classes=cfg.num_classes
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=cfg.warmup_epochs
    )
    
    main_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=cfg.num_epochs - cfg.warmup_epochs,
        eta_min=cfg.min_lr
    )

    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[cfg.warmup_epochs]
    )
        
    best_f1 = 0.0
    best_epoch = -1

    for epoch in range(cfg.num_epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{cfg.num_epochs}")
        print(f"{'='*50}")
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning Rate: {current_lr:.2e}")
    
        train_loss = train_one_epoch(model, dataloaders['train'], optimizer, criterion, device)
    
        val_loss, val_acc, val_f1 = validate(model, dataloaders['val'], criterion, device)
    
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f} | Val F1 Score: {val_f1:.4f}")

        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_f1": val_f1,
            "learning_rate": current_lr,
        })

        scheduler.step()
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            
            model_path = os.path.join(cfg.save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'val_f1': val_f1,
            }, model_path)

            print(f"Best model saved (Epoch {epoch+1}), F1 Score: {val_f1}")
            
            wandb.log({
                "best_f1": best_f1,
                "best_epoch": epoch + 1,
            })
            
    end_time = time.time()
    total_time = (end_time - start_time) / 60
    
    print(f"\nTraining complete! Total training time: {total_time:.2f} minutes")
    print(f"Best F1 Score: {best_f1:.4f}")
    
    wandb.log({
        "total_training_time_minutes": total_time,
        "final_best_f1": best_f1,
    })
    
    wandb.finish()
    
if __name__ == '__main__':
    main()