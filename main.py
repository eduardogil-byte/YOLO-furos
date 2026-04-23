from ultralytics import YOLO

# 1. Carrega o modelo base (Nano é o ideal para velocidade)
model = YOLO('yolov8n.pt') 

# 2. Treina (apontando para o arquivo .yaml que o Roboflow gera)
model.train(data='caminho/do/seu/dataset/data.yaml', epochs=50, imgsz=640)

def obter_cliques_automaticos(imagem_path, model_path='best.pt'):
    model = YOLO(model_path)
    results = model(imagem_path)
    
    pontos_para_matriz = []

    for r in results:
        for box in r.boxes:
            # Pegamos o centro da "caixa" que a YOLO desenhou no furo
            x_centro, y_centro, w, h = box.xywh[0].tolist()
            conf = box.conf[0].item()

            if conf > 0.6: # Só aceita se tiver certeza
                pontos_para_matriz.append((x_centro, y_centro))
    
    return pontos_para_matriz