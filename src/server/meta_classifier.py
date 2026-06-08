import json

import numpy as np
from scipy import stats
import torch
from path import Path
from torch import nn
from torch.optim import SGD, Adam
from torch.utils.data import Dataset, DataLoader
from scipy.stats import entropy, wasserstein_distance
import torch.nn.functional as F
_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
class Classifier(nn.Module):
    def __init__(self, dataset: str, *args, **kwargs):
        config = {
            "mnist": 10,
            "fmnist": 10,
            "cifar10": 10,
            "agnews": 4,
            "fer2013": 7,
        }
        super().__init__(*args, **kwargs)
        self.classifier = nn.Linear(config[dataset], config[dataset])
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x = self.classifier(x)
        out = self.softmax(x)
        return out


class Dataset_PPA(Dataset):

    def __init__(self, dataset, type, file_name):
        self.targets = None
        self.data = None


        data = []
        target = []
        if type == "train":
            with open(
                    _PROJECT_DIR / "ppa" / dataset / file_name, "r", encoding="utf-8") as f:
                train = json.load(f)

            for i in range(len(train)):
                y = i
                for x in train[str(i)]:
                    x_max = max(x)
                    x_min = min(x)
                    x = [(value - x_min) / (x_max - x_min) for value in x]
                    data.append(x)
                    target.append([0 if value != y else 1 for value in range(len(x))])

            data = np.array(data)
            target = np.array(target)

        else:
            with open(
                    _PROJECT_DIR / "ppa" / dataset / file_name, "r", encoding="utf-8") as f:
                test = json.load(f)
            for i in range(len(test)):
                x = test[i]["data"]
                x_max = max(x)
                x_min = min(x)
                x = [(value - x_min) / (x_max - x_min) for value in x]
                data.append(x)
                target.append(test[i]["distribution"])

            data = np.array(data)
            target = np.array(target)



        self.targets = torch.tensor(target, dtype=torch.float)
        self.data = torch.tensor(data, dtype=torch.float)

    def __getitem__(self, index):
        data, target = self.data[index], self.targets[index]
        return data, target

    def __len__(self):
        return len(self.targets)

def meta_classifier():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    func = "FedAvg"
    dataset = "fmnist"
    parameter = "a=2.0"
    pruning_ratio = 0.3
    train_name = f"{func}_ppa_train_result_prune_{pruning_ratio}_{parameter}.json"
    test_name = f"{func}_ppa_test_result_prune_{pruning_ratio}_{parameter}.json"   

    lr = 1e-1 
    model = Classifier(dataset).to(device)

    criterion = nn.CrossEntropyLoss().to(device)

    optimizer = Adam(
        model.parameters(),
        lr,
    )

    train_dataset = Dataset_PPA(dataset, "train", train_name)
    test_dataset = Dataset_PPA(dataset, "test", test_name)

    train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=128)


    model.train()
    for i in range(100):
        for x, y in train_dataloader:
            x, y = x.to(device), y.to(device)
            if len(x) <= 1:
                continue
            optimizer.zero_grad()

            logit = model(x)
            loss = criterion(logit, y)
            loss.backward()
            optimizer.step()

    pre_dis = None
    rel_dis = None
    model.eval()
    for x, y in test_dataloader:

        x, y = x.to(device), y.to(device)
        if len(x) <= 1:
            continue

        logit = model(x)
        pre_dis = logit.cpu().detach().numpy().tolist()
        rel_dis = y.cpu().detach().numpy().tolist()
        
    kl_distances = []
    L1_distances = []
    cos_distances = []
    wass_distances = []
    js_distances = []
    result = []
    
    for i in range(len(pre_dis)):
        total = sum(pre_dis[i])
        pre_dis[i] = [round(value/total, 4) for value in pre_dis[i]]
        rel_dis[i] = [round(value, 4) for value in rel_dis[i]]

        rel = {"pre_distribution": pre_dis[i], "real_distribution": rel_dis[i]}
        result.append(rel)
        
        real = np.array(rel_dis[i])
        predicted = np.array(pre_dis[i]) 
        
        L1 = np.linalg.norm(predicted - real, ord=1)
        L1_distances.append(L1)

        cos = F.cosine_similarity(torch.from_numpy(predicted), torch.from_numpy(real), dim=0).item()
        cos_distances.append(1-cos)

        real = np.array(real) + 1e-4
        predicted = np.array(predicted) + 1e-4
        kl = stats.entropy(real, predicted)
        kl_distances.append(kl)
        
        
        dis = [j for j in range(10)]
        wasserstein = wasserstein_distance(dis, dis, real, predicted)
        wass_distances.append(wasserstein)
        
        M = (predicted + real) / 2
        js = 0.5 * entropy(predicted, M) + 0.5 * entropy(real, M)
        js_distances.append(js)
        
        # formatted_output = ", ".join(
        #         [f"{x:.{4}f}" for x in tmp])
        # self.logger.log(
        #     "init: " + formatted_output + "  hhh"
        # )
        
        # formatted_output = ", ".join(
        #         [f"{x:.{4}f}" for x in real])
        # self.logger.log(
        #     "real: " + formatted_output
        # )
        # print(" ")

    print("average of wass distance: {}".format(sum(wass_distances)/len(pre_dis)))
    print("average of kl distance: {}".format(sum(kl_distances)/len(pre_dis)))
    print("average js distance: {}".format(sum(js_distances)/len(pre_dis)))
    print("average of L1 distance: {}".format(sum(L1_distances)/len(pre_dis)))
    print("average of cos distance: {}".format(sum(cos_distances)/len(pre_dis)))

    with open(
            _PROJECT_DIR / "result" / dataset / f"{func}_ppa_result_prune_{pruning_ratio}_{parameter}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)


def show_performance(self, fun_name, predicted_dis):
        kl_distances = []
        L1_distances = []
        cos_distances = []
        wass_distances = []
        js_distances = []
    

        for i in range(self.client_num_in_total):

            predicted = predicted_dis[i]
            real = self.client_distribution[i]
        
            




if __name__ == "__main__":
    meta_classifier()







