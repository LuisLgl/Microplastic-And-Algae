# predict.py
# Script de inferência para classificar novas imagens de microplásticos e algas

import os
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np

# Configurações do modelo
IMG_SIZE = (224, 224)
CLASSES = ['algae I', 'filament', 'fragment', 'pellet']
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# Mapeamento para nomes de modelos na biblioteca timm
import timm
TIMM_MODEL_NAMES = {
    "DenseNet121": "densenet121",
    "DenseNet169": "densenet169",
    "Xception": "xception",
    "EfficientNetV2B3": "tf_efficientnetv2_b3"
}

def build_model(model_key, num_classes):
    timm_name = TIMM_MODEL_NAMES[model_key]
    # Carrega a arquitetura básica (pretrained=False pois vamos carregar os pesos locais)
    model = timm.create_model(timm_name, pretrained=False)
    model.reset_classifier(num_classes=num_classes)
    return model

def predict_image(image_path, model_name, weights_path):
    # 1. Verificar se a imagem e os pesos existem
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Pesos do modelo (.pth) não encontrados: {weights_path}")

    # 2. Configurar o dispositivo (GPU se disponível)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # 3. Construir o modelo e carregar os pesos
    print(f"Carregando modelo {model_name}...")
    model = build_model(model_name, len(CLASSES))
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    # 4. Pré-processar a imagem
    transform = T.Compose([
        T.Resize(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])
    
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)  # Adiciona a dimensão do batch (1, C, H, W)
    input_tensor = input_tensor.to(device)

    # 5. Fazer a inferência
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    # 6. Exibir e retornar resultados
    predicted_idx = np.argmax(probs)
    predicted_class = CLASSES[predicted_idx]
    confidence = probs[predicted_idx]

    print("\n" + "="*40)
    print(f"Resultado para: {os.path.basename(image_path)}")
    print(f"Classe Predita: {predicted_class} ({confidence*100:.2f}% de confiança)")
    print("-"*40)
    for cls, prob in zip(CLASSES, probs):
        print(f"  - {cls}: {prob*100:.2f}%")
    print("="*40 + "\n")
    
    return predicted_class, probs

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predição de Microplásticos/Algas usando modelos treinados.")
    parser.add_argument("--img", type=str, required=True, help="Caminho para a imagem a ser classificada.")
    parser.add_argument("--model", type=str, default="DenseNet121", choices=list(TIMM_MODEL_NAMES.keys()), help="Nome do modelo.")
    parser.add_argument("--weights", type=str, required=True, help="Caminho para o arquivo .pth de pesos.")
    
    args = parser.parse_args()
    
    predict_image(args.img, args.model, args.weights)
