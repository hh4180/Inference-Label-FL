import os
import sys
import time
import numpy as np
from path import Path
import torch 
from scipy import stats
from torch.optim import Adam
from torch.utils.data import DataLoader
import torch.nn.functional as F
from scipy.stats import entropy, wasserstein_distance
_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)
from lstm import LSTM
from src.inference.dataset import ACC_Dataset
import json

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    loss = []
    lr = 3e-2
    batch_size = 128
    
    dataset_name = "mnist"          
    test_dataset_type = "a=0.5"
    train_dataset_type = "a=0.5"
    
    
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
            print("create file")


    train_dataset = ACC_Dataset("train", dataset_name, train_dataset_type)
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
    model = LSTM(class_num,  20, class_num, batch_size).to(device)
    # model = RNNNet(input_size=10, hidden_size=50, batch_size=batch_size).to(device)

    testDataset = ACC_Dataset("test", dataset_name, test_dataset_type)
    test_loader = DataLoader(testDataset, batch_size, shuffle=False)

    # criterion = torch.nn.CrossEntropyLoss(reduction='sum').to(device)
    criterion = torch.nn.MSELoss(reduction='sum').to(device)
    # criterion = torch.nn.L1Loss(reduction='sum').to(device)
    optimizer = Adam(model.parameters(), lr=lr)

    start_time = time.time()
    model.train()

    for _ in range(150):
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            # if len(x) <= 1:
            #     continue

            logit = model(x)
            loss = criterion(logit, y)
            optimizer.zero_grad()
            loss.backward()

            total_loss += loss.item()

            optimizer.step()

        print("total loss: {}".format(total_loss))
    end_time = time.time()

    # 计算运行时间
    elapsed_time = end_time - start_time
    print(f"程序运行时间: {elapsed_time:.2f} 秒")
    model.eval()
    kl_distances = [] 
    L1_distances = []
    cos_distances = []
    wass_distances = []
    js_distances = []
    rel = {}
    rel["pre_result"] = []
    rel["real_distribution"] = []

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        if len(x) <= 1:
            continue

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
    
    
    
    
