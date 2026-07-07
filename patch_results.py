# patch_results.py
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import timm
import torchvision
import torch
from datetime import datetime

OUTPUT_DIR = "resultados_treino"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "graficos")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tabelas")

CLASSES = ['algae I', 'filament', 'fragment', 'pellet']
NUM_CLASSES = len(CLASSES)
N_SPLITS = 5

print("Localizando o dataset para extrair metadados...")
current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
local_dataset_dir = os.path.join(current_dir, "Microplastics and algae")
if os.path.exists(local_dataset_dir):
    dataset_dir = local_dataset_dir
else:
    dataset_dir = r"c:\Users\luisl\Downloads\Microplastic images and Automatic classification by deep learning\Microplastic images and Automatic classification by deep learning\Microplastics and algae"

data = []
if os.path.exists(dataset_dir):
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

print("\nCarregando tabelas de resultados...")
fold_results_df = pd.read_csv(os.path.join(TABLES_DIR, "valores_folds.csv"))
results_df = pd.read_csv(os.path.join(TABLES_DIR, "medias_desvios_folds.csv"))
class_results_df = pd.read_csv(os.path.join(TABLES_DIR, "desempenho_por_classe.csv"))
historico_df = pd.read_csv(os.path.join(TABLES_DIR, "historico_treino_epocas.csv"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Gerar o relatório consolidado global
print("Gerando relatorio_treinamento.txt...")
report_lines = []
report_lines.append("=================================================================================")
report_lines.append("            RELATÓRIO DE TREINAMENTO ULTRA DETALHADO - MICROPLÁSTICOS            ")
report_lines.append("=================================================================================")
report_lines.append(f"Data de Execução: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report_lines.append("Dispositivo de Treinamento: cuda")
report_lines.append("GPU utilizada: NVIDIA GeForce RTX 3050 Laptop GPU")
report_lines.append("Versão do PyTorch: 2.5.1+cu121")
report_lines.append("Versão do Torchvision: 0.20.1+cu121")
report_lines.append("Versão do timm: 1.0.11")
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
report_lines.append(f"Tamanho de Entrada da Imagem: (224, 224)")
report_lines.append(f"Batch Size (Tamanho do Lote): 32")
report_lines.append(f"Max Epochs (Épocas Máximas por Fold): 30")
report_lines.append("Otimizador: Adam (betas=(0.9, 0.999), weight_decay=0)")
report_lines.append(f"  - Taxa de Aprendizado do Backbone (Fine-Tuning): 0.0001")
report_lines.append(f"  - Taxa de Aprendizado do Classificador: 0.001")
report_lines.append("Função de Perda: CrossEntropyLoss()")
report_lines.append("Critério de Parada Antecipada (Early Stopping): Ativo (Monitoramento: Val Loss, Paciência = 5)")
report_lines.append("Automatic Mixed Precision (AMP): Ativado (torch.amp.autocast/GradScaler)")
report_lines.append("")
report_lines.append("AUMENTO DE DADOS (DATA AUGMENTATION) & NORMALIZAÇÃO:")
report_lines.append(f"  - Rotação Aleatória (Random Rotation): 20° (Máximo)")
report_lines.append(f"  - Espelhamento Horizontal Aleatório (Random Horizontal Flip): Ativo (p=0.5)")
report_lines.append(f"  - Normalização da Imagem (ImageNet):")
report_lines.append(f"      - Média (Mean): [0.485, 0.456, 0.406]")
report_lines.append(f"      - Desvio Padrão (Std): [0.229, 0.224, 0.225]")
report_lines.append("")

for _, row in results_df.iterrows():
    model_name = row["Modelo"]
    report_lines.append("=================================================================================")
    report_lines.append(f"MODELO: {model_name}")
    report_lines.append("=================================================================================")
    report_lines.append("")
    
    model_folds = fold_results_df[fold_results_df["Modelo"] == model_name]
    
    report_lines.append("")
        
    report_lines.append("TABELA DE COMPARAÇÃO DOS FOLDS:")
    report_lines.append(f"{'Fold':<6} | {'Épocas':<6} | {'Train Loss':<10} | {'Train Acc':<9} | {'Val Loss':<8} | {'Val Acc':<7} | {'Fold F1':<8} | {'Tempo (s)':<9}")
    report_lines.append("-" * 78)
    for _, mf in model_folds.iterrows():
        report_lines.append(
            f"Fold {int(mf['Fold']):<2} | "
            f"{int(mf['Epochs_Trained']):<6} | "
            f"{mf['Train_Loss']:<10.4f} | "
            f"{mf['Train_Acc']:<9.4f} | "
            f"{mf['Val_Loss']:<8.4f} | "
            f"{mf['Val_Acc']:<7.4f} | "
            f"{mf['Fold_F1']:<8.4f} | "
            f"{mf['Tempo(s)']:<9.2f}"
        )
    report_lines.append("-" * 78)
    
    report_lines.append("")
    report_lines.append("DESEMPENHO GERAL COMPILADO (MÉDIA ± DESVIO PADRÃO DOS FOLDS):")
    report_lines.append(f"  Acurácia Média:  {row['Accuracy_Mean']:.4f} ± {row['Accuracy_Std']:.4f}")
    report_lines.append(f"  Precisão Média:  {row['Precision_Mean']:.4f} ± {row['Precision_Std']:.4f}")
    report_lines.append(f"  Recall Médio:     {row['Recall_Mean']:.4f} ± {row['Recall_Std']:.4f}")
    report_lines.append(f"  F1-Score Médio:  {row['F1_Mean']:.4f} ± {row['F1_Std']:.4f}")
    report_lines.append(f"  Kappa Médio:     {row['Kappa_Mean']:.4f} ± {row['Kappa_Std']:.4f}")
    report_lines.append(f"  Tempo Total:     {row['Tempo_Total(s)']:.2f} segundos")
    report_lines.append("")
    
    report_lines.append("MÉTRICAS FINAIS POR CLASSE (MÉDIA ± DESVIO PADRÃO DOS FOLDS):")
    report_lines.append(f"  {'Classe':<15} | {'Precision':<17} | {'Recall':<17} | {'F1-Score':<17}")
    report_lines.append("  " + "-" * 75)
    model_classes = class_results_df[class_results_df["Modelo"] == model_name]
    for _, mc in model_classes.iterrows():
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

with open(os.path.join(OUTPUT_DIR, "relatorio_treinamento.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print("Relatório global relatorio_treinamento.txt gravado com sucesso!")

# Plotar gráfico de comparação de acurácias
print("Gerando gráfico comparativo...")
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
print("Gráfico comparativo salvo!")

# Copiar a matriz de confusão do melhor modelo geral
best_model = results_df.iloc[0]["Modelo"]
best_cm_src = os.path.join(OUTPUT_DIR, best_model, "graficos", "matriz_confusao.png")
best_cm_dest = os.path.join(PLOTS_DIR, "matriz_confusao_kfold.png")
if os.path.exists(best_cm_src):
    shutil.copy2(best_cm_src, best_cm_dest)
    print(f"Matriz de confusão OOF do melhor modelo ({best_model}) copiada para a pasta global!")

# Destaque do melhor checkpoint geral
print("\nIdentificando e isolando o melhor checkpoint do treino completo...")
best_idx = fold_results_df["Fold_Accuracy"].idxmax()
best_row = fold_results_df.loc[best_idx]
best_model_name = best_row["Modelo"]
best_fold_num = int(best_row["Fold"])

best_model_dest_dir = os.path.join(OUTPUT_DIR, "melhor_modelo_geral")
os.makedirs(best_model_dest_dir, exist_ok=True)

# Copiar pesos .pth
checkpoint_src = os.path.join(OUTPUT_DIR, best_model_name, "checkpoints", f"{best_model_name}_fold{best_fold_num}.pth")
checkpoint_dest = os.path.join(best_model_dest_dir, f"melhor_modelo_{best_model_name}_fold{best_fold_num}.pth")
if os.path.exists(checkpoint_src):
    shutil.copy2(checkpoint_src, checkpoint_dest)
    print(f"Pesos do melhor checkpoint ({best_model_name}_fold{best_fold_num}.pth) copiados com sucesso!")

# Criar info_melhor_modelo.txt
best_info_lines = [
    "=================================================================================",
    "            INFORMAÇÕES DO MELHOR MODELO E FOLD ENCONTRADOS NO TREINO            ",
    "=================================================================================",
    f"Modelo:                  {best_model_name}",
    f"Fold Destaque:           {best_fold_num}",
    f"Acurácia de Validação:   {best_row['Fold_Accuracy']:.4f}",
    f"Precisão de Validação:   {best_row['Fold_Precision']:.4f}",
    f"Recall de Validação:      {best_row['Fold_Recall']:.4f}",
    f"F1-Score de Validação:   {best_row['Fold_F1']:.4f}",
    f"Cohen's Kappa:           {best_row['Fold_Kappa']:.4f}",
    f"Tempo de Treino do Fold: {best_row['Tempo(s)']:.2f} segundos",
    f"Épocas Treinadas:        {int(best_row['Epochs_Trained'])}",
    "",
    "Esse é o checkpoint com os melhores pesos recomendados para uso em inferência e predições."
]
with open(os.path.join(best_model_dest_dir, "info_melhor_modelo.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(best_info_lines))

# Copiar matriz de confusão do fold de destaque
cm_src = os.path.join(OUTPUT_DIR, best_model_name, "graficos", f"matriz_confusao_fold{best_fold_num}.png")
cm_dest = os.path.join(best_model_dest_dir, "matriz_confusao_melhor_modelo.png")
if os.path.exists(cm_src):
    shutil.copy2(cm_src, cm_dest)
    print("Matriz de confusão do melhor fold copiada!")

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

print("\nProcessamento do Patch finalizado com absoluto sucesso!")
