# micro.py
# DenseNet121, DenseNet169, Xception, EfficientNetV2B3
# Transfer Learning + Stratified K-Fold Cross Validation (PyTorch Version)
# Microplastics and Algae dataset

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import time
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Select GPU or CPU device (Forced to GPU)
if not torch.cuda.is_available():
    raise RuntimeError(
        "Erro: CUDA (GPU) não está disponível! O treino foi configurado para rodar APENAS na GPU.\n"
        "Verifique se o driver da NVIDIA e a versão do PyTorch com suporte a CUDA estão instalados.\n"
        "Comando recomendado para instalação:\n"
        "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --force-reinstall"
    )
device = torch.device("cuda")
print("Dispositivo ativo para treino:", device)
print("GPU ativa:", torch.cuda.get_device_name(0))

def save_table(df, folder, base_name):
    """Salva um DataFrame do Pandas em formato CSV e também como TXT formatado de forma legível."""
    os.makedirs(folder, exist_ok=True)
    csv_path = os.path.join(folder, f"{base_name}.csv")
    df.to_csv(csv_path, index=False)
    
    txt_path = os.path.join(folder, f"{base_name}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(df.to_string(index=False))

# Dataset location - dynamic resolution: look in local workspace first, then fall back to Downloads
current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
local_dataset_dir = os.path.join(current_dir, "Microplastics and algae")

if os.path.exists(local_dataset_dir):
    dataset_dir = local_dataset_dir
    print(f"Dataset localizado no diretório local do projeto: {dataset_dir}")
else:
    dataset_dir = r"c:\Users\luisl\Downloads\Microplastic images and Automatic classification by deep learning\Microplastic images and Automatic classification by deep learning\Microplastics and algae"
    print(f"Usando caminho alternativo do dataset (Downloads): {dataset_dir}")

if not os.path.exists(dataset_dir):
    raise Exception(f"Pasta do dataset não encontrada: {dataset_dir}")

# Load file paths and labels
data = []
for class_name in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, class_name)
    if os.path.isdir(class_path):
        for fname in os.listdir(class_path):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp')):
                img_path = os.path.join(class_path, fname)
                data.append({
                    "filename": img_path,
                    "label": class_name
                })

df = pd.DataFrame(data)
print(f"Dataset carregado com {len(df)} imagens.")
CLASSES = sorted(df['label'].unique().tolist())
NUM_CLASSES = len(CLASSES)
print(f"Classes encontradas ({NUM_CLASSES}): {CLASSES}")
print(df['label'].value_counts())

IMG_SIZE = (224, 224)
BATCH_SIZE = 32 
N_SPLITS = 5 # 5-Fold 
EPOCHS = 30 
EARLY_STOPPING_PATIENCE = 5 

# Definição e criação de pastas de saída organizadas
OUTPUT_DIR = "resultados_treino"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "graficos")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tabelas")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

# Hiperparâmetros de Otimização e Fine-Tuning
LR_BACKBONE = 1e-4
LR_CLASSIFIER = 1e-3

# Parâmetros de Aumento de Dados e Normalização
AUG_ROTATION = 20
AUG_HORIZONTAL_FLIP = True
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# Mapeamento para nomes de modelos na biblioteca timm
TIMM_MODEL_NAMES = {
    "DenseNet121": "densenet121",
    "DenseNet169": "densenet169",
    "Xception": "xception",
    "EfficientNetV2B3": "tf_efficientnetv2_b3"
}

# Label to numeric mapping for y_true calculation
class_to_idx = {cls: idx for idx, cls in enumerate(CLASSES)}
y_true = df['label'].map(class_to_idx).values

class MicroplasticsDataset(Dataset):
    def __init__(self, filenames, labels, transform=None):
        self.filenames = filenames
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.filenames)
        
    def __getitem__(self, idx):
        img_path = self.filenames[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_transforms(model_name, is_train=True):
    resize_transform = T.Resize(IMG_SIZE)
    normalize = T.Normalize(mean=NORM_MEAN, std=NORM_STD)
        
    if is_train:
        transforms_list = [resize_transform]
        if AUG_ROTATION > 0:
            transforms_list.append(T.RandomRotation(AUG_ROTATION))
        if AUG_HORIZONTAL_FLIP:
            transforms_list.append(T.RandomHorizontalFlip())
        transforms_list.extend([T.ToTensor(), normalize])
        return T.Compose(transforms_list)
    else:
        return T.Compose([
            resize_transform,
            T.ToTensor(),
            normalize
        ])

def build_model(model_key, num_classes):
    timm_name = TIMM_MODEL_NAMES[model_key]
    model = timm.create_model(timm_name, pretrained=True)
    
    # Congelar todos os parâmetros do modelo base (Transfer Learning inicial)
    for param in model.parameters():
        param.requires_grad = False
        
    # Reinicializar o classificador para a quantidade correta de classes
    model.reset_classifier(num_classes=num_classes)
    
    # Descongelar seletivamente as últimas camadas para Fine-tuning
    if model_key in ["DenseNet121", "DenseNet169"]:
        for name, param in model.named_parameters():
            if "features.denseblock4" in name or "features.norm5" in name:
                param.requires_grad = True
    elif model_key == "Xception":
        for name, param in model.named_parameters():
            if "conv4" in name or "bn4" in name:
                param.requires_grad = True
    elif model_key == "EfficientNetV2B3":
        for name, param in model.named_parameters():
            if "blocks.5" in name or "conv_head" in name or "bn2" in name:
                param.requires_grad = True
    
    return model

class EarlyStopping:
    def __init__(self, patience=5, verbose=False):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} de {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

results = []
predictions = {}
class_results = []
fold_results = []  # Store metrics for each individual fold
class_fold_results = []  # Store per-class metrics for each individual fold
model_params = {}  # Store total, trainable, and frozen parameters for each model

for model_name in TIMM_MODEL_NAMES.keys():
    print(f"\n==================================================")
    print(f"Treinando {model_name} com {N_SPLITS}-Fold Cross Validation")
    print(f"==================================================")

    # Definição e criação de subpastas específicas do modelo
    model_dir = os.path.join(OUTPUT_DIR, model_name)
    model_checkpoint_dir = os.path.join(model_dir, "checkpoints")
    model_plots_dir = os.path.join(model_dir, "graficos")
    model_tables_dir = os.path.join(model_dir, "tabelas")
    
    os.makedirs(model_checkpoint_dir, exist_ok=True)
    os.makedirs(model_plots_dir, exist_ok=True)
    os.makedirs(model_tables_dir, exist_ok=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    
    # Array para armazenar as probabilidades Out-Of-Fold
    oof_probs = np.zeros((len(df), NUM_CLASSES))
    fold_times = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df['filename'], df['label']), 1):
        print(f"\n--- {model_name} - Fold {fold}/{N_SPLITS} ---")
        
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        
        # Datasets & Dataloaders do PyTorch
        train_transform = get_transforms(model_name, is_train=True)
        val_transform = get_transforms(model_name, is_train=False)
        
        train_dataset = MicroplasticsDataset(
            filenames=train_df['filename'].values,
            labels=train_df['label'].map(class_to_idx).values,
            transform=train_transform
        )
        val_dataset = MicroplasticsDataset(
            filenames=val_df['filename'].values,
            labels=val_df['label'].map(class_to_idx).values,
            transform=val_transform
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,  # Definido como 0 para evitar problemas de multithreading no Windows
            pin_memory=True if device.type == 'cuda' else False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=True if device.type == 'cuda' else False
        )
        
        # Construir o modelo
        model = build_model(model_name, NUM_CLASSES)
        
        # Guardar número de parâmetros apenas uma vez por modelo
        if model_name not in model_params:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            frozen_params = total_params - trainable_params
            model_params[model_name] = {
                "total": total_params,
                "trainable": trainable_params,
                "frozen": frozen_params
            }
            
        model = model.to(device)
        
        criterion = nn.CrossEntropyLoss()
        # Otimizar com taxas de aprendizado diferenciais: LR_BACKBONE para o backbone descongelado, LR_CLASSIFIER para a cabeça do classificador
        backbone_params = []
        classifier_params = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                if "classifier" in name:
                    classifier_params.append(param)
                else:
                    backbone_params.append(param)
                    
        optimizer = optim.Adam([
            {"params": backbone_params, "lr": LR_BACKBONE},
            {"params": classifier_params, "lr": LR_CLASSIFIER}
        ])
        
        # GradScaler para habilitar precisão mista automática (AMP)
        scaler = torch.amp.GradScaler('cuda', enabled=True)
        
        early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, verbose=True)
        best_val_loss = float('inf')
        checkpoint_path = os.path.join(model_checkpoint_dir, f"{model_name}_fold{fold}.pth")
        
        start_time = time.time()
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        for epoch in range(1, EPOCHS + 1):
            # Fase de Treinamento
            model.train()
            running_loss = 0.0
            correct_train = 0
            total_train = 0
            
            for imgs, lbls in train_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                
                optimizer.zero_grad()
                
                # Executa o forward pass em precisão mista (AMP)
                with torch.amp.autocast('cuda', enabled=True):
                    outputs = model(imgs)
                    loss = criterion(outputs, lbls)
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                running_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                correct_train += (preds == lbls).sum().item()
                total_train += lbls.size(0)
                
            epoch_train_loss = running_loss / total_train
            epoch_train_acc = correct_train / total_train
            
            # Fase de Validação
            model.eval()
            running_val_loss = 0.0
            correct_val = 0
            total_val = 0
            
            with torch.no_grad():
                for imgs, lbls in val_loader:
                    imgs, lbls = imgs.to(device), lbls.to(device)
                    
                    with torch.amp.autocast('cuda', enabled=True):
                         outputs = model(imgs)
                         loss = criterion(outputs, lbls)
                         
                    running_val_loss += loss.item() * imgs.size(0)
                    _, preds = torch.max(outputs, 1)
                    correct_val += (preds == lbls).sum().item()
                    total_val += lbls.size(0)
                    
            epoch_val_loss = running_val_loss / total_val
            epoch_val_acc = correct_val / total_val
            
            history['train_loss'].append(epoch_train_loss)
            history['train_acc'].append(epoch_train_acc)
            history['val_loss'].append(epoch_val_loss)
            history['val_acc'].append(epoch_val_acc)
            
            print(f"Epoch {epoch:02d}/{EPOCHS:02d} | Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")
            
            # Salvar melhor modelo (Checkpoint)
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                torch.save(model.state_dict(), checkpoint_path)
                
            # Early Stopping
            early_stopping(epoch_val_loss)
            if early_stopping.early_stop:
                print("Early stopping ativado!")
                break
                
        elapsed = time.time() - start_time
        fold_times.append(elapsed)
        
        # Carregar o melhor checkpoint para predição OOF do fold
        if os.path.exists(checkpoint_path):
            model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
            
        model.eval()
        fold_preds = []
        with torch.no_grad():
            for imgs, _ in val_loader:
                imgs = imgs.to(device)
                with torch.amp.autocast('cuda', enabled=True):
                    outputs = model(imgs)
                    # Aplica Softmax para transformar logits em probabilidades
                    probs = torch.softmax(outputs, dim=1)
                fold_preds.append(probs.cpu().numpy())
                
        fold_preds = np.concatenate(fold_preds, axis=0)
        oof_probs[val_idx] = fold_preds
        
        # Calcular métricas para este fold
        fold_true = y_true[val_idx]
        fold_pred_class = np.argmax(fold_preds, axis=1)
        
        fold_acc = accuracy_score(fold_true, fold_pred_class)
        fold_prec = precision_score(fold_true, fold_pred_class, average='weighted', zero_division=0)
        fold_rec = recall_score(fold_true, fold_pred_class, average='weighted', zero_division=0)
        fold_f1 = f1_score(fold_true, fold_pred_class, average='weighted', zero_division=0)
        fold_kappa = cohen_kappa_score(fold_true, fold_pred_class)
        
        fold_class_prec = precision_score(fold_true, fold_pred_class, average=None, labels=range(NUM_CLASSES), zero_division=0)
        fold_class_rec = recall_score(fold_true, fold_pred_class, average=None, labels=range(NUM_CLASSES), zero_division=0)
        fold_class_f1 = f1_score(fold_true, fold_pred_class, average=None, labels=range(NUM_CLASSES), zero_division=0)
        
        # Gerar e salvar Matriz de Confusão específica para este fold
        cm_fold = confusion_matrix(fold_true, fold_pred_class)
        fig, ax = plt.subplots(figsize=(8, 8))
        disp_fold = ConfusionMatrixDisplay(confusion_matrix=cm_fold, display_labels=CLASSES)
        disp_fold.plot(ax=ax, cmap=plt.cm.Blues)
        plt.title(f"Matriz de Confusão - {model_name} (Fold {fold})")
        plt.tight_layout()
        plt.savefig(os.path.join(model_plots_dir, f"matriz_confusao_fold{fold}.png"))
        plt.close()
        
        epochs_trained = len(history['train_loss'])
        train_loss_val = history['train_loss'][-1]
        train_acc_val = history['train_acc'][-1]
        val_loss_val = history['val_loss'][-1]
        val_acc_val = history['val_acc'][-1]
        
        fold_results.append({
            "Modelo": model_name,
            "Fold": fold,
            "Epochs_Trained": epochs_trained,
            "Train_Loss": train_loss_val,
            "Train_Acc": train_acc_val,
            "Val_Loss": val_loss_val,
            "Val_Acc": val_acc_val,
            "Fold_Accuracy": fold_acc,
            "Fold_Precision": fold_prec,
            "Fold_Recall": fold_rec,
            "Fold_F1": fold_f1,
            "Fold_Kappa": fold_kappa,
            "Tempo(s)": elapsed,
            "Epoch_History": history,
            "Class_Precision": fold_class_prec,
            "Class_Recall": fold_class_rec,
            "Class_F1": fold_class_f1
        })
        
        # Salvar métricas por classe detalhadas deste fold
        for i, class_name in enumerate(CLASSES):
            class_fold_results.append({
                "Modelo": model_name,
                "Fold": fold,
                "Classe": class_name,
                "Precision": fold_class_prec[i],
                "Recall": fold_class_rec[i],
                "F1-Score": fold_class_f1[i]
            })
        
        # Limpar memória do modelo e esvaziar cache da GPU
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()
        
    # Salvar predições finais OOF do modelo
    predictions[model_name] = oof_probs
    
    # Calcular métricas globais Out-Of-Fold
    oof_pred_class = np.argmax(oof_probs, axis=1)
    
    acc = accuracy_score(y_true, oof_pred_class)
    prec = precision_score(y_true, oof_pred_class, average='weighted', zero_division=0)
    rec = recall_score(y_true, oof_pred_class, average='weighted', zero_division=0)
    f1 = f1_score(y_true, oof_pred_class, average='weighted', zero_division=0)
    kappa = cohen_kappa_score(y_true, oof_pred_class)
    
    # Calcular média e desvio padrão das métricas sobre os folds
    model_folds = [f for f in fold_results if f["Modelo"] == model_name]
    fold_accs = [f["Fold_Accuracy"] for f in model_folds]
    fold_precs = [f["Fold_Precision"] for f in model_folds]
    fold_recs = [f["Fold_Recall"] for f in model_folds]
    fold_f1s = [f["Fold_F1"] for f in model_folds]
    fold_kappas = [f["Fold_Kappa"] for f in model_folds]
    
    # Calcular média e desvio padrão por classe sobre os folds
    class_fold_metrics = {cls: {"precs": [], "recs": [], "f1s": []} for cls in CLASSES}
    for mf in model_folds:
        for i, class_name in enumerate(CLASSES):
            class_fold_metrics[class_name]["precs"].append(mf["Class_Precision"][i])
            class_fold_metrics[class_name]["recs"].append(mf["Class_Recall"][i])
            class_fold_metrics[class_name]["f1s"].append(mf["Class_F1"][i])
            
    # Salvar métricas por classe
    for class_name in CLASSES:
        mean_prec = np.mean(class_fold_metrics[class_name]["precs"])
        std_prec = np.std(class_fold_metrics[class_name]["precs"])
        
        mean_rec = np.mean(class_fold_metrics[class_name]["recs"])
        std_rec = np.std(class_fold_metrics[class_name]["recs"])
        
        mean_f1 = np.mean(class_fold_metrics[class_name]["f1s"])
        std_f1 = np.std(class_fold_metrics[class_name]["f1s"])
        
        class_results.append({
            "Modelo": model_name,
            "Classe": class_name,
            "Precision_Mean": mean_prec,
            "Precision_Std": std_prec,
            "Recall_Mean": mean_rec,
            "Recall_Std": std_rec,
            "F1-Score_Mean": mean_f1,
            "F1-Score_Std": std_f1
        })
        
    total_time = sum(fold_times)
    results.append([
        model_name,
        np.mean(fold_accs),
        np.std(fold_accs),
        np.mean(fold_precs),
        np.std(fold_precs),
        np.mean(fold_recs),
        np.std(fold_recs),
        np.mean(fold_f1s),
        np.std(fold_f1s),
        np.mean(fold_kappas),
        np.std(fold_kappas),
        np.mean(fold_times),
        np.std(fold_times),
        total_time,
        BATCH_SIZE,
        f"{IMG_SIZE[0]}x{IMG_SIZE[1]}",
        EPOCHS,
        LR_BACKBONE,
        LR_CLASSIFIER,
        AUG_ROTATION,
        AUG_HORIZONTAL_FLIP,
        str(NORM_MEAN),
        str(NORM_STD)
    ])
    
    print(f"\n>>> Resultados OOF para {model_name}:")
    print(f"Accuracy: {acc:.4f} | F1-Score: {f1:.4f} | Kappa: {kappa:.4f}")
    print(f"Tempo Total de Treino: {total_time:.2f}s (Média por fold: {np.mean(fold_times):.2f}s)")

    # 1. Tabela com todos os valores dos folds (valores_folds.csv / valores_folds.txt)
    fold_results_model_df = pd.DataFrame([fr for fr in fold_results if fr["Modelo"] == model_name])
    fold_cols = ["Fold", "Epochs_Trained", "Train_Loss", "Train_Acc", "Val_Loss", "Val_Acc", "Fold_Accuracy", "Fold_Precision", "Fold_Recall", "Fold_F1", "Fold_Kappa", "Tempo(s)"]
    save_table(fold_results_model_df[fold_cols], model_tables_dir, "valores_folds")
    
    # 2. Tabela com a média dos folds e a variação std deles (medias_desvios_folds.csv / medias_desvios_folds.txt)
    medias_desvios_model_df = pd.DataFrame([{
        "Accuracy_Mean": np.mean(fold_accs),
        "Accuracy_Std": np.std(fold_accs),
        "Precision_Mean": np.mean(fold_precs),
        "Precision_Std": np.std(fold_precs),
        "Recall_Mean": np.mean(fold_recs),
        "Recall_Std": np.std(fold_recs),
        "F1_Mean": np.mean(fold_f1s),
        "F1_Std": np.std(fold_f1s),
        "Kappa_Mean": np.mean(fold_kappas),
        "Kappa_Std": np.std(fold_kappas),
        "Tempo_Medio": np.mean(fold_times),
        "Tempo_Std": np.std(fold_times)
    }])
    save_table(medias_desvios_model_df, model_tables_dir, "medias_desvios_folds")
    
    # 3. Tabela com as classes individuais e a variação delas (desempenho_por_classe.csv / desempenho_por_classe.txt)
    class_results_model_df = pd.DataFrame([cr for cr in class_results if cr["Modelo"] == model_name])
    class_cols = ["Classe", "Precision_Mean", "Precision_Std", "Recall_Mean", "Recall_Std", "F1-Score_Mean", "F1-Score_Std"]
    save_table(class_results_model_df[class_cols], model_tables_dir, "desempenho_por_classe")
    
    # 4. Tabela com o desempenho de cada classe em cada fold individual (desempenho_por_classe_folds.csv / desempenho_por_classe_folds.txt)
    class_fold_results_model_df = pd.DataFrame([cfr for cfr in class_fold_results if cfr["Modelo"] == model_name])
    class_fold_cols = ["Fold", "Classe", "Precision", "Recall", "F1-Score"]
    save_table(class_fold_results_model_df[class_fold_cols], model_tables_dir, "desempenho_por_classe_folds")
    
    # 5. Tabela com os hiperparâmetros (hiperparametros.csv / hiperparametros.txt)
    hiperparametros_model_df = pd.DataFrame([{
        "Batch_Size": BATCH_SIZE,
        "Img_Size": f"{IMG_SIZE[0]}x{IMG_SIZE[1]}",
        "Epochs_Max": EPOCHS,
        "Early_Stopping_Patience": EARLY_STOPPING_PATIENCE,
        "LR_Backbone": LR_BACKBONE,
        "LR_Classifier": LR_CLASSIFIER,
        "Aug_Rotation_Deg": AUG_ROTATION,
        "Aug_Horizontal_Flip": AUG_HORIZONTAL_FLIP,
        "Norm_Mean": str(NORM_MEAN),
        "Norm_Std": str(NORM_STD)
    }])
    save_table(hiperparametros_model_df, model_tables_dir, "hiperparametros")
    
    # 6. Tabela com o histórico de treino por época (historico_treino_epocas.csv / historico_treino_epocas.txt)
    history_rows = []
    for mf in model_folds:
        history = mf["Epoch_History"]
        for ep in range(mf["Epochs_Trained"]):
            history_rows.append({
                "Fold": mf["Fold"],
                "Epoch": ep + 1,
                "Train_Loss": history["train_loss"][ep],
                "Train_Acc": history["train_acc"][ep],
                "Val_Loss": history["val_loss"][ep],
                "Val_Acc": history["val_acc"][ep]
            })
    historico_df = pd.DataFrame(history_rows)
    save_table(historico_df, model_tables_dir, "historico_treino_epocas")
    


    # 3. Gerar e salvar Matriz de Confusão específica do modelo
    cm = confusion_matrix(y_true, oof_pred_class)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    plt.title(f"Matriz de Confusão OOF - {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(model_plots_dir, "matriz_confusao.png"))
    plt.close()

    # 4. Gerar e salvar curvas de aprendizado (Loss e Accuracy) por fold
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))
    model_folds = [fr for fr in fold_results if fr["Modelo"] == model_name]
    for fold_idx, fr in enumerate(model_folds, 1):
        history = fr["Epoch_History"]
        epochs_range = range(1, len(history['train_loss']) + 1)
        
        ax_loss.plot(epochs_range, history['train_loss'], label=f"Treino Fold {fold_idx}", linestyle="--")
        ax_loss.plot(epochs_range, history['val_loss'], label=f"Val Fold {fold_idx}")
        
        ax_acc.plot(epochs_range, history['train_acc'], label=f"Treino Fold {fold_idx}", linestyle="--")
        ax_acc.plot(epochs_range, history['val_acc'], label=f"Val Fold {fold_idx}")
        
    ax_loss.set_title(f"Curvas de Perda (Loss) - {model_name}")
    ax_loss.set_xlabel("Época")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax_loss.grid(True, linestyle=":", alpha=0.6)
    
    ax_acc.set_title(f"Curvas de Acurácia (Accuracy) - {model_name}")
    ax_acc.set_xlabel("Época")
    ax_acc.set_ylabel("Acurácia")
    ax_acc.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax_acc.grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(model_plots_dir, "curvas_aprendizado.png"), bbox_inches="tight")
    plt.close()

    # 5. Gerar e salvar relatório em texto individual para o modelo
    model_report = []
    model_report.append("=================================================================================")
    model_report.append(f"            RELATÓRIO INDIVIDUAL DE TREINAMENTO - {model_name}            ")
    model_report.append("=================================================================================")
    model_report.append(f"Modelo: {model_name}")
    model_report.append(f"Dispositivo de Treinamento: {device}")
    if device.type == 'cuda':
        model_report.append(f"GPU utilizada: {torch.cuda.get_device_name(0)}")
    model_report.append("")
    
    params_info = model_params[model_name]
    model_report.append("DETALHES DOS PARÂMETROS DA ARQUITETURA:")
    model_report.append(f"  Parâmetros Totais:    {params_info['total']:,}")
    model_report.append(f"  Parâmetros Treináveis: {params_info['trainable']:,}")
    model_report.append(f"  Parâmetros Congelados:  {params_info['frozen']:,}")
    model_report.append("")
    
    model_report.append("TABELA DE COMPARAÇÃO DOS FOLDS:")
    model_report.append(f"{'Fold':<6} | {'Épocas':<6} | {'Train Loss':<10} | {'Train Acc':<9} | {'Val Loss':<8} | {'Val Acc':<7} | {'Fold F1':<8} | {'Tempo (s)':<9}")
    model_report.append("-" * 78)
    for mf in model_folds:
        model_report.append(
            f"Fold {mf['Fold']:<2} | "
            f"{mf['Epochs_Trained']:<6} | "
            f"{mf['Train_Loss']:<10.4f} | "
            f"{mf['Train_Acc']:<9.4f} | "
            f"{mf['Val_Loss']:<8.4f} | "
            f"{mf['Val_Acc']:<7.4f} | "
            f"{mf['Fold_F1']:<8.4f} | "
            f"{mf['Tempo(s)']:<9.2f}"
        )
    model_report.append("-" * 78)
    
    fold_accs = [f["Fold_Accuracy"] for f in model_folds]
    fold_precs = [f["Fold_Precision"] for f in model_folds]
    fold_recs = [f["Fold_Recall"] for f in model_folds]
    fold_f1s = [f["Fold_F1"] for f in model_folds]
    fold_kappas = [f["Fold_Kappa"] for f in model_folds]
    
    model_report.append("")
    model_report.append("DESEMPENHO GERAL COMPILADO (MÉDIA ± DESVIO PADRÃO DOS FOLDS):")
    model_report.append(f"  Acurácia Média:  {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
    model_report.append(f"  Precisão Média:  {np.mean(fold_precs):.4f} ± {np.std(fold_precs):.4f}")
    model_report.append(f"  Recall Médio:     {np.mean(fold_recs):.4f} ± {np.std(fold_recs):.4f}")
    model_report.append(f"  F1-Score Médio:  {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}")
    model_report.append(f"  Kappa Médio:     {np.mean(fold_kappas):.4f} ± {np.std(fold_kappas):.4f}")
    model_report.append(f"  Tempo Total:     {total_time:.2f} segundos")
    model_report.append("")
    

    
    model_report.append("MÉTRICAS FINAIS POR CLASSE (MÉDIA ± DESVIO PADRÃO DOS FOLDS):")
    model_report.append(f"  {'Classe':<15} | {'Precision':<17} | {'Recall':<17} | {'F1-Score':<17}")
    model_report.append("  " + "-" * 75)
    model_classes = [c for c in class_results if c["Modelo"] == model_name]
    for mc in model_classes:
        model_report.append(
            f"  {mc['Classe']:<15} | "
            f"{mc['Precision_Mean']:.4f} ± {mc['Precision_Std']:.4f} | "
            f"{mc['Recall_Mean']:.4f} ± {mc['Recall_Std']:.4f} | "
            f"{mc['F1-Score_Mean']:.4f} ± {mc['F1-Score_Std']:.4f}"
        )
    model_report.append("")
    
    with open(os.path.join(model_dir, f"relatorio_{model_name}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(model_report))

# Exportar resultados gerais compilados
results_df = pd.DataFrame(
    results,
    columns=[
        "Modelo",
        "Accuracy_Mean",
        "Accuracy_Std",
        "Precision_Mean",
        "Precision_Std",
        "Recall_Mean",
        "Recall_Std",
        "F1_Mean",
        "F1_Std",
        "Kappa_Mean",
        "Kappa_Std",
        "Tempo_Medio",
        "Tempo_Std",
        "Tempo_Total(s)",
        "Batch_Size",
        "Img_Size",
        "Epochs",
        "LR_Backbone",
        "LR_Classifier",
        "Aug_Rotation_Deg",
        "Aug_Horizontal_Flip",
        "Norm_Mean",
        "Norm_Std"
    ]
)
results_df.sort_values("Accuracy_Mean", ascending=False, inplace=True)

# 1. Tabela Global com todos os valores dos folds (valores_folds.csv / valores_folds.txt)
fold_results_df = pd.DataFrame(fold_results)
fold_cols = ["Modelo", "Fold", "Epochs_Trained", "Train_Loss", "Train_Acc", "Val_Loss", "Val_Acc", "Fold_Accuracy", "Fold_Precision", "Fold_Recall", "Fold_F1", "Fold_Kappa", "Tempo(s)"]
save_table(fold_results_df[fold_cols], TABLES_DIR, "valores_folds")

# 2. Tabela Global com as médias e desvios padrão (medias_desvios_folds.csv / medias_desvios_folds.txt)
save_table(results_df, TABLES_DIR, "medias_desvios_folds")

# 3. Tabela Global com as classes e desvios (desempenho_por_classe.csv / desempenho_por_classe.txt)
class_results_df = pd.DataFrame(class_results)
class_results_cols = ["Modelo", "Classe", "Precision_Mean", "Precision_Std", "Recall_Mean", "Recall_Std", "F1-Score_Mean", "F1-Score_Std"]
save_table(class_results_df[class_results_cols], TABLES_DIR, "desempenho_por_classe")

# 4. Tabela Global com o desempenho individual de cada classe por fold (desempenho_por_classe_folds.csv / desempenho_por_classe_folds.txt)
class_fold_results_df = pd.DataFrame(class_fold_results)
class_fold_results_cols = ["Modelo", "Fold", "Classe", "Precision", "Recall", "F1-Score"]
save_table(class_fold_results_df[class_fold_results_cols], TABLES_DIR, "desempenho_por_classe_folds")

# 5. Tabela Global com os hiperparâmetros (hiperparametros.csv / hiperparametros.txt)
global_hiperparametros = []
for model_name in TIMM_MODEL_NAMES.keys():
    global_hiperparametros.append({
        "Modelo": model_name,
        "Batch_Size": BATCH_SIZE,
        "Img_Size": f"{IMG_SIZE[0]}x{IMG_SIZE[1]}",
        "Epochs_Max": EPOCHS,
        "Early_Stopping_Patience": EARLY_STOPPING_PATIENCE,
        "LR_Backbone": LR_BACKBONE,
        "LR_Classifier": LR_CLASSIFIER,
        "Aug_Rotation_Deg": AUG_ROTATION,
        "Aug_Horizontal_Flip": AUG_HORIZONTAL_FLIP,
        "Norm_Mean": str(NORM_MEAN),
        "Norm_Std": str(NORM_STD)
    })
hiperparametros_df = pd.DataFrame(global_hiperparametros)
save_table(hiperparametros_df, TABLES_DIR, "hiperparametros")

# 6. Tabela Global com o histórico de treinamento por época (historico_treino_epocas.csv / historico_treino_epocas.txt)
global_history_rows = []
for model_name in TIMM_MODEL_NAMES.keys():
    model_folds = [fr for fr in fold_results if fr["Modelo"] == model_name]
    for mf in model_folds:
        history = mf["Epoch_History"]
        for ep in range(mf["Epochs_Trained"]):
            global_history_rows.append({
                "Modelo": model_name,
                "Fold": mf["Fold"],
                "Epoch": ep + 1,
                "Train_Loss": history["train_loss"][ep],
                "Train_Acc": history["train_acc"][ep],
                "Val_Loss": history["val_loss"][ep],
                "Val_Acc": history["val_acc"][ep]
            })
global_historico_df = pd.DataFrame(global_history_rows)
save_table(global_historico_df, TABLES_DIR, "historico_treino_epocas")

print("\nTabela Geral de Resultados OOF:")
print(results_df)

# ==========================================
# GERAR RELATÓRIO EM TEXTO (.TXT) ULTRA DETALHADO
# ==========================================
from datetime import datetime
import torchvision

report_lines = []
report_lines.append("=================================================================================")
report_lines.append("            RELATÓRIO DE TREINAMENTO ULTRA DETALHADO - MICROPLÁSTICOS            ")
report_lines.append("=================================================================================")
report_lines.append(f"Data de Execução: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report_lines.append(f"Dispositivo de Treinamento: {device}")
if device.type == 'cuda':
    report_lines.append(f"GPU utilizada: {torch.cuda.get_device_name(0)}")
report_lines.append(f"Versão do PyTorch: {torch.__version__}")
report_lines.append(f"Versão do Torchvision: {torchvision.__version__}")
report_lines.append(f"Versão do timm: {timm.__version__}")
report_lines.append("")

report_lines.append("---------------------------------------------------------------------------------")
report_lines.append("DISTRIBUIÇÃO E METADADOS DO DATASET")
report_lines.append("---------------------------------------------------------------------------------")
report_lines.append(f"Caminho do Dataset: {dataset_dir}")
report_lines.append(f"Total de Imagens: {len(df)}")
report_lines.append("Imagens por Classe:")
counts = df['label'].value_counts()
for name, val in counts.items():
    report_lines.append(f"  - {name}: {val} imagens")
report_lines.append("")
report_lines.append(f"Número de Classes: {NUM_CLASSES} ({CLASSES})")
report_lines.append(f"Esquema de Validação: {N_SPLITS}-Fold Stratified Cross Validation")
report_lines.append(f"Tamanho Médio de Validação por Fold: ~{len(df) // N_SPLITS} imagens")
report_lines.append("")

report_lines.append("---------------------------------------------------------------------------------")
report_lines.append("HIPERPARÂMETROS E CONFIGURAÇÕES GERAIS")
report_lines.append("---------------------------------------------------------------------------------")
report_lines.append(f"Tamanho de Entrada da Imagem: {IMG_SIZE}")
report_lines.append(f"Batch Size (Tamanho do Lote): {BATCH_SIZE}")
report_lines.append(f"Max Epochs (Épocas Máximas por Fold): {EPOCHS}")
report_lines.append("Otimizador: Adam (betas=(0.9, 0.999), weight_decay=0)")
report_lines.append(f"  - Taxa de Aprendizado do Backbone (Fine-Tuning): {LR_BACKBONE}")
report_lines.append(f"  - Taxa de Aprendizado do Classificador: {LR_CLASSIFIER}")
report_lines.append("Função de Perda: CrossEntropyLoss()")
report_lines.append("Critério de Parada Antecipada (Early Stopping): Ativo (Monitoramento: Val Loss, Paciência = 3)")
report_lines.append("Automatic Mixed Precision (AMP): Ativado (torch.amp.autocast/GradScaler)")
report_lines.append("")
report_lines.append("AUMENTO DE DADOS (DATA AUGMENTATION) & NORMALIZAÇÃO:")
report_lines.append(f"  - Rotação Aleatória (Random Rotation): {AUG_ROTATION}° (Máximo)")
report_lines.append(f"  - Espelhamento Horizontal Aleatório (Random Horizontal Flip): {'Ativo (p=0.5)' if AUG_HORIZONTAL_FLIP else 'Inativo'}")
report_lines.append(f"  - Normalização da Imagem (ImageNet):")
report_lines.append(f"      - Média (Mean): {NORM_MEAN}")
report_lines.append(f"      - Desvio Padrão (Std): {NORM_STD}")
report_lines.append("")

for model_name in TIMM_MODEL_NAMES.keys():
    report_lines.append("=================================================================================")
    report_lines.append(f"MODELO: {model_name}")
    report_lines.append("=================================================================================")
    
    # Parâmetros da rede
    params_info = model_params[model_name]
    report_lines.append("DETALHES DOS PARÂMETROS DA ARQUITETURA:")
    report_lines.append(f"  Parâmetros Totais:    {params_info['total']:,}")
    report_lines.append(f"  Parâmetros Treináveis: {params_info['trainable']:,} (Cabeça de classificação + últimas camadas descongeladas)")
    report_lines.append(f"  Parâmetros Congelados:  {params_info['frozen']:,} (Camadas convolucionais base congeladas)")
    report_lines.append("")
    
    # Filtrar resultados dos folds para este modelo
    model_folds = [f for f in fold_results if f["Modelo"] == model_name]
    

        
    report_lines.append("TABELA DE COMPARAÇÃO DOS FOLDS:")
    report_lines.append(f"{'Fold':<6} | {'Épocas':<6} | {'Train Loss':<10} | {'Train Acc':<9} | {'Val Loss':<8} | {'Val Acc':<7} | {'Fold F1':<8} | {'Tempo (s)':<9}")
    report_lines.append("-" * 78)
    for mf in model_folds:
        report_lines.append(
            f"Fold {mf['Fold']:<2} | "
            f"{mf['Epochs_Trained']:<6} | "
            f"{mf['Train_Loss']:<10.4f} | "
            f"{mf['Train_Acc']:<9.4f} | "
            f"{mf['Val_Loss']:<8.4f} | "
            f"{mf['Val_Acc']:<7.4f} | "
            f"{mf['Fold_F1']:<8.4f} | "
            f"{mf['Tempo(s)']:<9.2f}"
        )
    report_lines.append("-" * 78)
    
    # Calcular média e desvio padrão das métricas sobre os folds
    fold_accs = [f["Fold_Accuracy"] for f in model_folds]
    fold_precs = [f["Fold_Precision"] for f in model_folds]
    fold_recs = [f["Fold_Recall"] for f in model_folds]
    fold_f1s = [f["Fold_F1"] for f in model_folds]
    fold_kappas = [f["Fold_Kappa"] for f in model_folds]
    model_overall = results_df[results_df["Modelo"] == model_name].iloc[0]
    
    report_lines.append("")
    report_lines.append("DESEMPENHO GERAL COMPILADO (MÉDIA ± DESVIO PADRÃO DOS FOLDS):")
    report_lines.append(f"  Acurácia Média:  {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
    report_lines.append(f"  Precisão Média:  {np.mean(fold_precs):.4f} ± {np.std(fold_precs):.4f}")
    report_lines.append(f"  Recall Médio:     {np.mean(fold_recs):.4f} ± {np.std(fold_recs):.4f}")
    report_lines.append(f"  F1-Score Médio:  {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}")
    report_lines.append(f"  Kappa Médio:     {np.mean(fold_kappas):.4f} ± {np.std(fold_kappas):.4f}")
    report_lines.append(f"  Tempo Total:     {model_overall['Tempo_Total(s)']:.2f} segundos")
    report_lines.append("")
    

    
    report_lines.append("MÉTRICAS FINAIS POR CLASSE (MÉDIA ± DESVIO PADRÃO DOS FOLDS):")
    report_lines.append(f"  {'Classe':<15} | {'Precision':<17} | {'Recall':<17} | {'F1-Score':<17}")
    report_lines.append("  " + "-" * 75)
    model_classes = [c for c in class_results if c["Modelo"] == model_name]
    for mc in model_classes:
        report_lines.append(
            f"  {mc['Classe']:<15} | "
            f"{mc['Precision_Mean']:.4f} ± {mc['Precision_Std']:.4f} | "
            f"{mc['Recall_Mean']:.4f} ± {mc['Recall_Std']:.4f} | "
            f"{mc['F1-Score_Mean']:.4f} ± {mc['F1-Score_Std']:.4f}"
        )
    report_lines.append("")

# Adicionar tabela comparativa final de desempenho de todos os modelos
report_lines.append("===============================================================================================================================")
report_lines.append("                               TABELA COMPARATIVA DE DESEMPENHO DOS MODELOS (MÉDIA ± STD)                                      ")
report_lines.append("===============================================================================================================================")
report_lines.append(f"{'Modelo':<16} | {'Acurácia':<17} | {'Precisão':<17} | {'Recall':<17} | {'F1-Score':<17} | {'Cohen Kappa':<17} | {'Tempo Médio (s)':<17}")
report_lines.append("-" * 127)

for _, row in results_df.iterrows():
    report_lines.append(
        f"{row['Modelo']:<16} | "
        f"{row['Accuracy_Mean']:.4f} ± {row['Accuracy_Std']:.4f} | "
        f"{row['Precision_Mean']:.4f} ± {row['Precision_Std']:.4f} | "
        f"{row['Recall_Mean']:.4f} ± {row['Recall_Std']:.4f} | "
        f"{row['F1_Mean']:.4f} ± {row['F1_Std']:.4f} | "
        f"{row['Kappa_Mean']:.4f} ± {row['Kappa_Std']:.4f} | "
        f"{row['Tempo_Medio']:.2f} ± {row['Tempo_Std']:.2f}"
    )
report_lines.append("-" * 127)
report_lines.append("")

# Salvar relatório no arquivo de texto
with open(os.path.join(OUTPUT_DIR, "relatorio_treinamento.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\nRelatório em texto '{os.path.join(OUTPUT_DIR, 'relatorio_treinamento.txt')}' gerado com sucesso!")

# Plotar gráfico de comparação de acurácias com barras de erro (desvio padrão)
plt.figure(figsize=(8, 5))
plt.bar(
    results_df["Modelo"], 
    results_df["Accuracy_Mean"], 
    yerr=results_df["Accuracy_Std"], 
    capsize=5, 
    color='skyblue', 
    edgecolor='black'
)
plt.ylabel("Accuracy")
plt.title("Comparação de Acurácia (Média ± Desvio Padrão) dos Modelos")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "comparacao_modelos_kfold.png"))
plt.close()

# Identificar o melhor modelo e gerar matriz de confusão correspondente
best_model = results_df.iloc[0]["Modelo"]
best_pred = np.argmax(predictions[best_model], axis=1)

cm = confusion_matrix(y_true, best_pred)
fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
disp.plot(ax=ax, cmap=plt.cm.Blues)
plt.title(f"Matriz de Confusão OOF - Melhor Modelo ({best_model})")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "matriz_confusao_kfold.png"))
plt.close()

# ==========================================
# DESTACAR E COPIAR O MELHOR CHECKPOINT DE TODOS
# ==========================================
import shutil

# Encontrar o fold com a maior acurácia de validação (Fold_Accuracy)
best_fold_info = max(fold_results, key=lambda x: x["Fold_Accuracy"])
best_model_name = best_fold_info["Modelo"]
best_fold_num = best_fold_info["Fold"]

# Definir a pasta de destino
best_model_dest_dir = os.path.join(OUTPUT_DIR, "melhor_modelo_geral")
os.makedirs(best_model_dest_dir, exist_ok=True)

# Caminho do checkpoint original
best_checkpoint_src = os.path.join(OUTPUT_DIR, best_model_name, "checkpoints", f"{best_model_name}_fold{best_fold_num}.pth")

# Caminho de destino para os pesos
best_checkpoint_dest = os.path.join(best_model_dest_dir, f"melhor_modelo_{best_model_name}_fold{best_fold_num}.pth")

# Copiar os pesos se o arquivo existir
if os.path.exists(best_checkpoint_src):
    shutil.copy2(best_checkpoint_src, best_checkpoint_dest)
    print(f"\nMelhor modelo de todos destacado: {best_model_name} (Fold {best_fold_num}) copiado para '{best_checkpoint_dest}'")

# Criar arquivo de texto explicativo sobre o melhor modelo de todos
best_info_lines = [
    "=================================================================================",
    "            INFORMAÇÕES DO MELHOR MODELO E FOLD ENCONTRADOS NO TREINO            ",
    "=================================================================================",
    f"Modelo:                  {best_model_name}",
    f"Fold Destaque:           {best_fold_num}",
    f"Acurácia de Validação:   {best_fold_info['Fold_Accuracy']:.4f}",
    f"Precisão de Validação:   {best_fold_info['Fold_Precision']:.4f}",
    f"Recall de Validação:      {best_fold_info['Fold_Recall']:.4f}",
    f"F1-Score de Validação:   {best_fold_info['Fold_F1']:.4f}",
    f"Cohen's Kappa:           {best_fold_info['Fold_Kappa']:.4f}",
    f"Tempo de Treino do Fold: {best_fold_info['Tempo(s)']:.2f} segundos",
    f"Épocas Treinadas:        {best_fold_info['Epochs_Trained']}",
    "",
    "Esse é o checkpoint com os melhores pesos recomendados para uso em inferência e predições."
]

with open(os.path.join(best_model_dest_dir, "info_melhor_modelo.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(best_info_lines))

# Copiar a matriz de confusão correspondente a esse fold
best_cm_src = os.path.join(OUTPUT_DIR, best_model_name, "graficos", f"matriz_confusao_fold{best_fold_num}.png")
best_cm_dest = os.path.join(best_model_dest_dir, "matriz_confusao_melhor_modelo.png")
if os.path.exists(best_cm_src):
    shutil.copy2(best_cm_src, best_cm_dest)

# ==========================================
# COPIAR RESULTADOS PARA A PASTA RELATÓRIO FINAL
# ==========================================
print("\nCopiando resultados finais consolidados para a pasta 'relatorio_final' na raiz...")
final_report_dir = "relatorio_final"
if os.path.exists(final_report_dir):
    shutil.rmtree(final_report_dir)
os.makedirs(final_report_dir, exist_ok=True)

# Copiar relatorio_treinamento.txt
shutil.copy2(os.path.join(OUTPUT_DIR, "relatorio_treinamento.txt"), os.path.join(final_report_dir, "relatorio_treinamento.txt"))

# Copiar a pasta de tabelas
shutil.copytree(TABLES_DIR, os.path.join(final_report_dir, "tabelas"))

# Copiar gráficos consolidados
final_plots_dir = os.path.join(final_report_dir, "graficos")
os.makedirs(final_plots_dir, exist_ok=True)
shutil.copy2(os.path.join(PLOTS_DIR, "comparacao_modelos_kfold.png"), os.path.join(final_plots_dir, "comparacao_modelos_kfold.png"))
shutil.copy2(os.path.join(PLOTS_DIR, "matriz_confusao_kfold.png"), os.path.join(final_plots_dir, "matriz_confusao_kfold.png"))

# Copiar a pasta do melhor modelo geral
shutil.copytree(best_model_dest_dir, os.path.join(final_report_dir, "melhor_modelo_geral"))

print("Resultados copiados com sucesso para a pasta 'relatorio_final/'!")

print("\nProcesso concluído com sucesso!")

