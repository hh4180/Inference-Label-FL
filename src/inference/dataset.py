import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset


class ACC_Dataset(Dataset):

    def __init__(self, type, dataset_name, dataset_type):
        self.targets = None
        self.data = None
        if dataset_name == "agnews":
            classes_num = 4
        elif dataset_name == "fer2013":
            classes_num = 7
        else :
            classes_num = 10
        # clients_distributin = np.empty((clients_num, 10))
        # clients_acc = np.empty((clients_num, 100, 10))

        clients_distributin = []
        clients_acc = []
        clients_logit = []
        if type == "test":
            folder_path = os.path.abspath('result/'+dataset_name)
        else :
            folder_path = os.path.abspath('result/acc_data/'+ dataset_name)
        file_list = os.listdir(folder_path)

        if type == "test":
            hh = "test_logit_20_"+dataset_type+".json"
        else:
            # hh =  "_1200.json"
            hh = "qianyi2.json" 

        for file_name in file_list:
            if (hh in file_name and type == "train") or (type == "test" and "test_logit_20_"+dataset_type+".json" == file_name):

                with open(folder_path + "//" + file_name, "r", encoding="utf-8") as f:
                    data = json.load(f)

                for i in range(len(data)):

                    clients_distributin.append(data[i]["distribution"])
                    clients_acc.append(data[i]["acc"])

                    
                    logits_list = []
                    for logits in data[i]["logit"]:
                    # for j in range(0,100):
                        total = sum(logits)
                        # min_value = min(logits)
                        
                        # max_vauel = max(logits) 
                        logits = [value/200 for value in logits]
                        # logits = [(value-min_value)/(max_vauel-min_value) for value in logits]
                        # logits = [value/total for value in logits]
                        logits_list.append(logits) 
                    
                    clients_logit.append(logits_list)

        # clients_distributin = np.array(clients_distributin)
        clients_acc = np.array(clients_acc)
        clients_logit = np.array(clients_logit)
        # if type == "test": 
        if type != "test":
            for data in clients_acc:
                gaussian_noise = np.random.normal(0, 5e-3, (100, classes_num))
                data += gaussian_noise
            
            for data in clients_logit:
                gaussian_noise = np.random.normal(0, 5e-3, (100, classes_num))
                data += gaussian_noise
                
        

        self.targets = torch.tensor(clients_distributin, dtype=torch.float)
        # self.data = torch.tensor(clients_acc, dtype=torch.float)
        self.data = torch.tensor(clients_logit, dtype=torch.float)

    def __getitem__(self, index):
        data, target = self.data[index], self.targets[index]# type: ignore
        return data, target

    def __len__(self):
        return len(self.targets) # type: ignore
