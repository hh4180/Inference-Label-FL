import os
import sys
import math
import time
import numpy as np
from path import Path
import torch.nn as nn
import torch 
from scipy import stats
from torch.optim import Adam
from torch.utils.data import DataLoader
import torch.nn.functional as F
from scipy.stats import entropy, wasserstein_distance

_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)
from src.inference.dataset import ACC_Dataset
import json

# os.environ["CUDA_VISIBLE_DEVICES"] = "3"

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class TransformerTSClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, 
                 d_model=128, nhead=4, num_layers=3, 
                 dim_feedforward=512, dropout=0.1):
        super(TransformerTSClassifier, self).__init__()
        
        self.embedding = nn.Linear(input_dim, d_model)
        self.position_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        self.fc = nn.Linear(d_model, num_classes)
        self.d_model = d_model

    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        x = self.embedding(x)  # [batch_size, seq_len, d_model]
        x = x.permute(1, 0, 2)  # [seq_len, batch_size, d_model]
        x = self.position_encoder(x)
        output = self.transformer_encoder(x)
        last_output = output[-1, :, :]  # [batch_size, d_model]
        logits = self.fc(last_output)
        return F.softmax(logits, dim=1)

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    lr = 5e-4
    batch_size = 128
    
    dataset_name = "fer2013"          
    test_dataset_type = "a=1.0"
    train_dataset_type = "1200.json"
    
    if dataset_name == "fer2013":
        class_num = 7
    elif dataset_name == "agnews":
        class_num = 4
    else :
        class_num = 10
        
    file_path = os.path.join(_PROJECT_DIR, "result", dataset_name, f"{dataset_name}_ours_result.json")
    try:
        with open(file_path, 'r') as file:
            data = json.load(file)
    except FileNotFoundError:
        data = {}  
        with open(file_path, 'w') as file:
            json.dump(data, file, indent=4)

    # 初始化数据集和数据加载器
    train_dataset = ACC_Dataset("train", dataset_name, train_dataset_type)
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
    
    # 初始化Transformer模型
    input_dim = train_dataset[0][0].shape[-1]  # 自动获取输入特征维度
    model = TransformerTSClassifier(
        input_dim=input_dim,
        num_classes=class_num,
        d_model=128,       # 降低维度
        nhead=4,          # 减少注意力头数
        num_layers=2,     # 减少层数
        dim_feedforward=128,
    ).to(device)

    testDataset = ACC_Dataset("test", dataset_name, test_dataset_type)
    test_loader = DataLoader(testDataset, batch_size, shuffle=False)

    criterion = torch.nn.MSELoss(reduction='sum').to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    
    start_time = time.time()
    # 训练循环
    model.train()
    for epoch in range(150):
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            # 确保输入维度正确 [batch_size, seq_len, features]
            if len(x.shape) == 2:  # 如果缺少序列维度
                x = x.unsqueeze(1)
            
            logit = model(x)
            loss = criterion(logit, y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        print(f"Epoch {epoch+1} total loss: {total_loss}")
    end_time = time.time()

    # 计算运行时间
    elapsed_time = end_time - start_time
    print(f"程序运行时间: {elapsed_time:.2f} 秒")
    # 评估部分保持不变
    model.eval()
    kl_distances = []
    L1_distances = []
    cos_distances = []
    wass_distances = []
    js_distances = []
    rel = {"pre_result": [], "real_distribution": []}

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            if len(x) <= 1:
                continue

            if len(x.shape) == 2:
                x = x.unsqueeze(1)
                
            logit = model(x)
            
            label = y.cpu().detach().numpy()
            predicted_label = logit.cpu().detach().numpy()
            rel["pre_result"] = predicted_label.tolist()
            rel["real_distribution"] = label.tolist()
            for real, predicted in zip(label, predicted_label):


                L1 = np.linalg.norm(predicted - real, ord=1)
                L1_distances.append(L1)

                cos = F.cosine_similarity(torch.from_numpy(predicted), torch.from_numpy(real), dim=0).item()
                cos_distances.append(1-cos)

                real = np.array(real) + 1e-3
                predicted = np.array(predicted) + 1e-3
                kl = stats.entropy(real, predicted)
                kl_distances.append(kl)
            
            
                dis = [j for j in range(class_num)]
                wasserstein = wasserstein_distance(dis, dis, real, predicted)
                wass_distances.append(wasserstein)
                
                M = (predicted + real) / 2
                js = 0.5 * entropy(predicted, M) + 0.5 * entropy(real, M)
                js_distances.append(js)
            
    
    print(len(testDataset))

    print("average of kl distance: {}".format(sum(kl_distances)/len(testDataset)))
    print("average of L1 distance: {}".format(sum(L1_distances)/len(testDataset)))
    print("average of cos distance: {}".format(sum(cos_distances)/len(testDataset)))
    print("average of wass distance: {}".format(sum(wass_distances)/len(testDataset)))
    print("average js distance: {}".format(sum(js_distances)/len(testDataset)))
    
    sum_kl = sum(kl_distances)
    kl_distances = [value / sum_kl for value in kl_distances]
    
    sum_L1 = sum(L1_distances)
    L1_distances = [value / sum_L1 for value in L1_distances]
    
    sum_cos = sum(cos_distances)
    cos_distances = [value / sum_cos for value in cos_distances]
    
    sum_wass = sum(wass_distances)
    wass_distances = [value / sum_wass for value in wass_distances]
    
    sum_js = sum(js_distances)
    js_distances = [value / sum_js for value in js_distances]
    
    distances = []
    for kl, L1, cos, wass, js in zip(kl_distances, L1_distances, cos_distances, wass_distances, js_distances):
        distances.append(kl + L1 + cos + wass + js)
    
    min_distance = min(distances)
    min_index = distances.index(min_distance)
    
    rel["min_index"] = min_index
    
    data[test_dataset_type] = rel
    with open(file_path, 'w') as file:
        json.dump(data, file, indent=4)
    