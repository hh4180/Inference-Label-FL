
from path import Path
import sys
import warnings

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 只显示 ERROR，屏蔽 INFO 和 WARNING

from memory_profiler import profile
_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)
import time

import numpy as np
from opacus.validators import ModuleValidator

from torch.optim import SGD, Adam

from torchvision.transforms import Compose, Normalize
import torch.nn.functional as F
import pickle

import json
import os
import random
from argparse import Namespace
from collections import OrderedDict
from copy import deepcopy
from typing import Dict, List
from scipy.optimize import nnls
import torch
from torch.utils.data import Subset, DataLoader
from visdom import Visdom

from rich.console import Console
from rich.progress import track
from tqdm import tqdm
from torchvision import models, transforms
# from src.config.resnet import CustomResNet
import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True) 
# from src.client.fedavg import FedAvgClient



from src.config.vgg import VGG
from data.utils.constants import MEAN, STD
from data.utils.datasets import DATASETS
from src.config.utils import LOG_DIR, fix_random_seed, trainable_params
from src.config.models import MODEL_DICT, ResNet18
from src.config.args import get_ppa_argparser



# os.environ["CUDA_VISIBLE_DEVICES"] = "3"
class PPA:
    def __init__(
            self,
            algo: str = "ppa_train",
            args: Namespace = None,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  

        self.args = get_ppa_argparser().parse_args() if args is None else args
        self.client_num_in_total = 20
        self.algo = algo
        fix_random_seed(self.args.seed)


        self.dataset_type = ''
        if not self.args.iid:
            if self.args.alpha != 0:  # Dirichlet(alpha)
                self.dataset_type = 'a=' + str(self.args.alpha)
            elif self.args.classes != 0:  # randomly assign classes
                self.dataset_type = 'c=' + str(self.args.classes)
        else:
            self.dataset_type = 'iid'
        print(self.dataset_type)
        self.model_name = f"model_{self.dataset_type}.pt"

        # print(self.dataset_type)

        with open(_PROJECT_DIR / "data" / self.args.dataset / "args_" + self.dataset_type + ".json", "r") as f:
            self.args.dataset_args = json.load(f)

        if self.args.dataset == "cifar10":
            self.model = ResNet18(10).to(self.device)
            # self.model = CustomResNet("resnet18", False, 10).to(self.device)    
        elif self.args.dataset == "fer2013":
            self.model = VGG('VGG16', 7).to(self.device)
            # self.model = ResNet18(7).to(self.device)
        elif self.args.dataset == "tiny_imagenet":
            self.model = VGG('VGG16', output_dim=50).to(self.device)
        # elif self.args.dataset == "gtsrb":
        #     self.model = CustomResNet("resnet34", False, 43).to(self.device)
            # self.model = TrafficSignNet().to(self.device) 
        else:
            self.model = MODEL_DICT[self.args.model](self.args.dataset).to(self.device)

        # self.model.check_avaliability()
        self.trainable_params_name, init_trainable_params = trainable_params(
            self.model, requires_name=True
        )

        self.global_params_dict: OrderedDict[str, torch.nn.Parameter] = OrderedDict(
            zip(self.trainable_params_name, deepcopy(init_trainable_params))
        )


        self.logger = Console(record=self.args.log, log_path=False, log_time=False)

        self.train_progress_bar = (
            track(
                range(self.args.global_epoch),
                "[bold green]Training...",
                console=self.logger,
            )
            if not self.args.log
            else tqdm(range(self.args.global_epoch), "Training...")
        )


        self.logger.log("=" * 20, "ALGORITHM:", self.algo, "=" * 20)
        self.logger.log("Experiment Arguments:", dict(self.args._get_kwargs()))

        if self.args.dataset == 'cifar10':
            transform = Compose([  # 数据增强操作，训练集的预处理
                transforms.ToPILImage(),
                transforms.RandomCrop(32, padding=4),  # 随机剪裁，大小为32*32，添加4个像素的填充内容
                transforms.RandomHorizontalFlip(),  # 随机垂直方向的翻转
                transforms.ToTensor(),
                transforms.Normalize(MEAN[self.args.dataset], STD[self.args.dataset])  #
            ])
            target_transform = None
        elif self.args.dataset == "imdb" or self.args.dataset == "agnews":
            transform = None
            target_transform = None
        elif self.args.dataset == "fer2013" :
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(5),
                transforms.ToTensor(),
            ])
            target_transform = None
        elif self.args.dataset == "gtsrb":
            transform = Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ])
            target_transform = None
        else:
            transform = Compose(
                [Normalize(MEAN[self.args.dataset], STD[self.args.dataset])]
            )
            target_transform = None
            

        self.dataset = DATASETS[self.args.dataset](
            root=_PROJECT_DIR / "data" / self.args.dataset,
            args=self.args.dataset_args,
            transform=transform,
            target_transform=target_transform,
        )

        self.num_class = len(self.dataset.classes)

        self.class_datas = [[0 for i in range(self.num_class)] for j in range(self.num_class)]


        # 辅助数据集数量
        self.samples_per_class = 200


        self.optimizer = SGD(
            trainable_params(self.model),
            self.args.local_lr,
            self.args.momentum,
            self.args.weight_decay,
        )
        self.criterion = torch.nn.CrossEntropyLoss().to(self.device)

        # 记录预测成功率

        self.total_correct_num = 0
        self.total_num = 0


        if self.args.dataset_args['iid']:
            self.iid = True
        else:
            self.iid = False

        if self.args.dataset == "agnews":
            def collate_batch(batch):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                label_list, text_list, offsets = [], [], [0]
                for _text, _label in batch:
                    label_list.append(_label)
                    processed_text = torch.tensor(_text, dtype=torch.int64)
                    text_list.append(processed_text)
                    offsets.append(processed_text.size(0))
                label_list = torch.tensor(label_list, dtype=torch.int64)
                offsets = torch.tensor(offsets[:-1]).cumsum(dim=0)
                text_list = torch.cat(text_list)
                return (text_list.to(device), offsets.to(device)), label_list.to(device)

            self.collate_batch = collate_batch
        else:
            def collate_batch(batch):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                data_list = []
                label_list = []
                for x, y in batch:
                    x, y = x.to(device), y.to(device)
                    data_list.append(x)
                    label_list.append(y)
                data_list = torch.stack(data_list)
                label_list = torch.tensor(label_list)
                return data_list.to(device), label_list.to(device)
            self.collate_batch = None
        
        if self.args.dp_epsilon != 0:
            self.dataset_type = self.dataset_type + f"_dp={self.args.dp_epsilon}"


    # @profile(precision=4) 
    def ppa_train(self):
        # train_data, test_date = self.get_server_dataset()
        # dataloader = self.indices_to_dataloader(train_data)
        # self.model.train()
        
        # for i in range(50):
        
        #     for x, y in dataloader:
        #         if self.args.dataset != "agnews":
        #             x, y = x.to(self.device), y.to(self.device)
        #         if len(x) <= 1:
        #             continue
        #         self.optimizer.zero_grad()
        
        #         logit = self.model(x)
        #         loss = self.criterion(logit, y)
        #         loss.backward()
        #         self.optimizer.step()
        
        # os.makedirs(_PROJECT_DIR / "models", exist_ok=True)
        
        # torch.save(
        #     self.model.state_dict(), _PROJECT_DIR / "ppa" / self.args.dataset / self.model_name
        # )

        train_result = {}
        for m in range(self.num_class):
            user = self.get_client_dataset_part_fake(m)
            delta_list = []
            for train_indices, test_indices in user:
                weight = torch.load(_PROJECT_DIR / "ppa" / self.args.dataset/ f"{self.args.func}_model_prune_{self.args.pruning_rate}_{self.dataset_type}.pt", self.device)
                w = self.train_model(weight, train_indices, test_indices)
                delta_list.append(w)
                
            weight_list = [1 for _ in range(len(delta_list))]
            new_weights = self.aggregate(delta_list, weight_list)
            g_be = self.get_train_input(new_weights)
            delta = self.train_model(new_weights, *user[0])

            w = self.get_origin_model(new_weights, delta)
            g = self.get_train_input(w)

            rel = []
            for i in range(len(g)):
                tmp = g_be[i]- g[i]
                rel.append(tmp.tolist())

            train_result[m] = rel

        with open(
                _PROJECT_DIR / "ppa" / self.args.dataset / f"{self.args.func}_ppa_train_result_prune_{self.args.pruning_rate}_{self.dataset_type}.json", "w", encoding="utf-8") as f:
            json.dump(train_result, f)



    def ppa_test(self):

        global_weight = torch.load(_PROJECT_DIR / "ppa" / self.args.dataset/ f"{self.args.func}_model_prune_{self.args.pruning_rate}_{self.dataset_type}.pt", self.device)
        
        delta_list = torch.load(_PROJECT_DIR / "ppa" / self.args.dataset / f"{self.args.func}_delta_list_prune_{self.args.pruning_rate}_{self.dataset_type}.pt", self.device)

        g_be = self.get_test_input(global_weight)
        client_distribution = None
        
        with open(_PROJECT_DIR / "ppa" / self.args.dataset / f"client_distribution_prune_{self.args.pruning_rate}_{self.dataset_type}.json", "r",encoding="utf-8") as f:
            client_distribution = json.load(f)

        test_result = []
        for i in range(len(delta_list)):
            original_model = self.get_origin_model(global_weight, delta_list[i])
            g = self.get_test_input(original_model)
            rel = {}
            for j in range(len(g)):
                tmp = g_be[j]- g[j]
                rel["data"] = tmp.tolist()
                rel["distribution"] = client_distribution[i]
            test_result.append(rel)


        with open(
                _PROJECT_DIR / "ppa" / self.args.dataset / f"{self.args.func}_ppa_test_result_prune_{self.args.pruning_rate}_{self.dataset_type}.json", "w", encoding="utf-8") as f:
            json.dump(test_result, f)


    def get_class_indices(self):
        ori_dataset = self.dataset

        print(ori_dataset.classes)
        num_classes = len(ori_dataset.classes)

        targets_numpy = self.dataset.targets
        total_num = len(targets_numpy)
        index = int(total_num * 0.1)
        class_samples = [[] for _ in range(self.num_class)]
        train_indices = [[] for _ in range(self.num_class)]
        test_indices = [[] for _ in range(self.num_class)]
        for i in range(total_num):
            class_samples[targets_numpy[i].item()].append(i)

        for i in range(num_classes):
            num = int(len(class_samples[i]))
            train_indices[i] = class_samples[i][:num]
            test_indices[i] = class_samples[i][num:]

        self.class_datas = class_samples
        self.train_indices = train_indices
        self.test_indices = test_indices

    def get_server_dataset(self, num=200):
        x_server = []
        for i in range(self.num_class):
            for j in range(num):
                x_server.append(self.train_indices[i][j])
        # print(f"x:{x_server.shape}, y:{y_server.shape}")
        return x_server, x_server

    def get_server_dataset_expend(self, num=200):
        x_server = []

        for i in range(self.num_class):
            for j in range(num * 5):
                x_server.append(self.train_indices[i][j % num])
        # print(f"x:{x_server.shape}, y:{y_server.shape}")
        return x_server

    # def get_client_dataset_fake(self):
    #     x_train, _ = self.get_server_dataset(200)
    #     client_list_fake = []
    #     for s in range(10):
    #         x_client_fake = []
    #         for i in range(10):
    #             if i == s:
    #                 for j in range(3000):
    #                     x_client_fake.append(x_train[i * 200 + j % 200])
    #             else:
    #                 for j in range(200):
    #                     x_client_fake.append(x_train[i * 200 + j % 200])
    #         x_client_fake = np.array(x_client_fake)
    #         cl_fake = (x_client_fake, x_client_fake)
    #         client_list_fake.append(cl_fake)
    #     return client_list_fake

    def get_client_dataset_part_fake(self, k):
        x_train, _ = self.get_server_dataset(200)
        client_list_fake = []
        for n in range(3):
            x_client_fake = []
            if n == 0:
                for i in range(self.num_class):
                    if i == k:
                        for j in range(300):
                            x_client_fake.append(x_train[i * 200 + j % 200])
                    else:
                        for j in range(20):
                            x_client_fake.append(x_train[i * 200 + j % 200])
            else:
                for i in range(self.num_class):
                    if i == k:
                        continue
                    else:
                        for j in range(50):
                            x_client_fake.append(x_train[i * 200 + j % 200])
            cl_fake = (x_client_fake, x_client_fake)
            client_list_fake.append(cl_fake)
        return client_list_fake

    def get_test_input(self, weights):
        print("get test input...")
        train_indices = self.get_server_dataset_expend(200)

        Sum = []
        # grad_list = []
        for j in range(1):
            sum_a = []
            # grad = []
            for h in range(self.num_class):
                self.model.load_state_dict(OrderedDict(weights), strict=False)
                b = h * 1000 + 8 * j
                grad_sum_a = self.train_sgd(self.model, train_indices[b:b + 128])
                sum_a.append(grad_sum_a)
            
                # grad.append(grad_a)
            sum_a = np.array(sum_a)
            # grad = np.array(grad)
            # print(sum_a.shape)
            Sum.append(sum_a)
            # grad_list.append(grad)
        return Sum
    
    
    # @profile(precision=4) 
    def get_train_input(self, weights):
        print("get train input...")
        train_indices = self.get_server_dataset_expend(200)

        Sum = []
        grad_list = []
        
        # for j in range(100):
        #     start_time = time.time()
        #     sum_a = []
        #     # grad = []
        #     for h in range(self.num_class):
        #         self.model.load_state_dict(OrderedDict(weights), strict=False)
        #         b = h * 1000 + 8 * j
        #         grad_sum_a, grad_a = self.train_sgd(self.model, train_indices[b:b + 128])
        #         sum_a.append(grad_sum_a)
        #         # grad.append(grad_a)
        #     sum_a = np.array(sum_a)
        #     # grad = np.array(grad)
        #     # print(sum_a.shape)
        #     Sum.append(sum_a)   
        #     # grad_list.append(grad)
        #     end_time = time.time()
        #     print(f"Time taken for get_train_input: {end_time - start_time} seconds")
        #     print("epoch ", j, " finished")
        
        
        for j in range(100):
            start_time = time.time()
            sum_a = []
            # grad = []

            for h in range(self.num_class):
                # processes = []
                # result_queue = mp.Queue()
                # for k in range(1,5):
                #     b = h * 1000 + 8 * (j*20 + k)
                #     device = torch.device(f"cuda:{0}")
                #     model = deepcopy(self.model).to(device)
                #     model.load_state_dict(OrderedDict(weights), strict=False)
                #     p = mp.Process(target=train_sgd, args=(self.args, self.dataset, model, train_indices[b:b + 128], device, result_queue))
                #     p.start()
                #     processes.append(p)
                                
                # for p in processes:
                #     p.join()
                #     # sum_a[k-1].append(grad_sum_a)
                    
                # results = []
                # k = 0
                # while not result_queue.empty():
                #     grad_sum_a = result_queue.get()
                #     sum_a[k].append(grad_sum_a)
                #     k += 1
                results = []

         
                b = h * 1000 + 8 * j 
                device = torch.device(f"cuda:{0}")
                model = deepcopy(self.model).to(device)
                model.load_state_dict(OrderedDict(weights), strict=False)

                # ✅ 直接调用函数并返回结果
                grad_sum_a = train_sgd(
                    self.args,
                    self.dataset,
                    model,
                    train_indices[b:b + 128],
                    device
                )
                sum_a.append(grad_sum_a)
                # 保存结果
            sum_a = np.array(sum_a)
            Sum.append(sum_a)

                # grad.append(grad_a)
            # print(sum_a)

            # grad = np.array(grad)
            # print(sum_a.shape)
            # Sum.extend(sum_a)
            # grad_list.append(grad)
            end_time = time.time()
            # print(f"Time taken for get_train_input: {end_time - start_time} seconds")
            # print("epoch ", j, " finished")
        # return Sum, grad_list
        return Sum
    

    def indices_to_dataloader(self, shadow_data: List):
        train_set = Subset(self.dataset, indices=shadow_data)
        return DataLoader(train_set, batch_size=self.args.batch_size, collate_fn=self.collate_batch, shuffle=True)


    def train_model(self, weight, train_indices, test_indices):
        dataloader = self.indices_to_dataloader(train_indices)

        self.model.load_state_dict(weight, strict=False)

        pre_weight = deepcopy(trainable_params(self.model))

        self.model_fit(dataloader)

        new_weight = OrderedDict()
        for name, para in self.model.named_parameters():
            new_weight[name] = para

        delta = OrderedDict()
        for (name, p0), p1 in zip(
                new_weight.items(), pre_weight
        ):
            delta[name] = p1 - p0.to(self.device)
        # with torch.no_grad():
        #     shadow_model.eval()
        #     train_loss, test_loss = 0, 0
        #     train_correct, test_correct = 0, 0
        #     criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        #
        #
        #     length = 0
        #     for x, y in dataloader:
        #         x, y = x.to(self.device), y.to(self.device)
        #         logits = shadow_model(x)
        #         test_loss += criterion(logits, y).item()
        #         pred = torch.argmax(logits, -1)
        #         test_correct += (pred == y).sum().item()
        #         length += len(pred)
        # if (self.current_epoch+1) % 10 == 0:
        #     self.logger.log(
        #         "test_correct of {} at epoch {} achieve {:.4f}".format(shadow_id, self.current_epoch+1, test_correct / length)
        #     )
        return delta

    def model_fit(self, dataloader):

        self.model.train()
        if self.args.func == "moon":
            for _ in range(self.args.local_epoch):
                for x, y in dataloader:
                    if self.args.dataset != "agnews":
                        x, y = x.to(self.device), y.to(self.device)
                    if len(x) <= 1:
                        continue
                    self.optimizer.zero_grad()

                    logit = self.model(x)
                    loss = self.criterion(logit, y)
                    loss.backward()
                    self.optimizer.step()
        
        elif self.args.func == "fedporx":
            global_params = [p.clone().detach() for p in trainable_params(self.model)]
            
            for _ in range(self.local_epoch):
                for x, y in self.trainloader:
                    if self.args.dataset != "agnews":
                        x, y = x.to(self.device), y.to(self.device)
                    if len(x) <= 1:
                        continue


                    logit = self.model(x)
                    loss = self.criterion(logit, y)
                    self.optimizer.zero_grad()
                    loss.backward()
                    for w, w_t in zip(trainable_params(self.model), global_params):
                        w.grad.data += self.args.mu * (w.data - w_t.data)
                    self.optimizer.step()

    def train_sgd(self, new_model, train_indices):
        train_set = Subset(self.dataset, indices=train_indices)
        dataloader = DataLoader(train_set, batch_size=self.args.batch_size, collate_fn=self.collate_batch, shuffle=True)
        old_param = None
        for name, parameter in new_model.named_parameters():
            if self.args.dataset == "agnews":
                if "classifier.weight" in name:
                    old_param = deepcopy(parameter)
            elif self.args.dataset == "cifar10":
                if "layer4.1.conv2.weight" in name:
                    old_param = deepcopy(parameter)
            elif self.args.dataset == "fer2013":
                if "features.40.weight" in name:
                    old_param = deepcopy(parameter)
            elif self.args.dataset == "gtsrb":
                if "layer4.1.conv2.weight" in name:
                    old_param = deepcopy(parameter)
            else:
                if 'conv2.weight' in name:  # 获取名为 'conv1' 的层的参数
                    old_param = deepcopy(parameter)
            # old_param = np.array(old_param)


        optimizer = SGD(
            trainable_params(new_model),
            self.args.local_lr,
        )

        new_model.train()
        for _ in range(self.args.local_epoch):
            for x, y in dataloader:
                if self.args.dataset != "agnews":
                    x, y = x.to(self.device), y.to(self.device)
                if len(x) <= 1:
                    continue
                optimizer.zero_grad()

                logit = new_model(x)
                loss = self.criterion(logit, y)
                loss.backward()
                optimizer.step()


        new_param = None
        for name, parameter in new_model.named_parameters():
            if self.args.dataset == "agnews":
                if "classifier.weight" in name:
                    new_param = deepcopy(parameter)
            elif self.args.dataset == "cifar10":
                if "layer4.1.conv2.weight" in name:
                    new_param = deepcopy(parameter)
            elif self.args.dataset == "fer2013":
                if "features.40.weight" in name:
                    new_param = deepcopy(parameter)
            elif self.args.dataset == "gtsrb":
                if "layer4.1.conv2.weight" in name:
                    new_param = deepcopy(parameter)
            else:
                if 'conv2.weight' in name:  # 获取名为 'conv1' 的层的参数
                    new_param = deepcopy(parameter)
        old_param = old_param.cpu().detach().numpy()
        new_param = new_param.cpu().detach().numpy()

        grad = 0
        grad_list = []
        for (item_old, item_new) in zip(old_param, new_param):
            for i in range(len(item_old)):
                old_param_line = item_old[i].flatten()
                new_param_line = item_new[i].flatten()
                tep = (old_param_line - new_param_line) / self.args.local_lr
                for j in tep:
                    grad += abs(j)
      
        # grad_list = np.array(grad_list)
        # print(grad_list.shape)
        # print(grad)
        # result_queue.put(grad)
        return grad
    
    

    @torch.no_grad()
    def aggregate(self, delta_cache: List[List[torch.Tensor]], weight_cache: List[int]):

        next_global_params_dict = torch.load(_PROJECT_DIR / "ppa" / self.args.dataset / f"{self.args.func}_model_prune_{self.args.pruning_rate}_{self.dataset_type}.pt", self.device)
        # self.model.load_state_dict(next_global_params_dict)
        # next_global_params_dict = deepcopy(trainable_params(self.model))

        weights = torch.tensor(weight_cache, device=self.device) / sum(weight_cache)
        delta_list = [list(delta.values()) for delta in delta_cache]
        aggregated_delta = [
            torch.sum(weights * torch.stack(diff, dim=-1), dim=-1)
            for diff in zip(*delta_list)
        ]

        for param, diff in zip(next_global_params_dict.values(), aggregated_delta):
            param.data -= diff.to(self.device)

        return next_global_params_dict

    def get_origin_model(self, weight, delta):
        model_params_dict = deepcopy(weight)
        delta_list = list(delta.values())
        for param, diff in zip(model_params_dict.values(), delta_list):
            param.data -= diff.to(self.device)
        return model_params_dict


    def run(self):
        self.ppa_train()
        self.ppa_test()

def train_sgd(args, dataset, new_model, train_indices, device):
        train_set = Subset(dataset, indices=train_indices)
        dataloader = DataLoader(train_set, batch_size=args.batch_size, collate_fn=None, shuffle=True)
        old_param = None
        for name, parameter in new_model.named_parameters():
            if args.dataset == "agnews":
                if "classifier.weight" in name:
                    old_param = deepcopy(parameter)
            elif args.dataset == "cifar10":
                if "layer4.1.conv2.weight" in name:
                    old_param = deepcopy(parameter)
            elif args.dataset == "fer2013":
                if "features.40.weight" in name:
                    old_param = deepcopy(parameter)
            elif args.dataset == "gtsrb":
                if "layer4.1.conv2.weight" in name:
                    old_param = deepcopy(parameter)
            else:
                if 'conv2.weight' in name:  # 获取名为 'conv1' 的层的参数
                    old_param = deepcopy(parameter)
            # old_param = np.array(old_param)


        optimizer = SGD(
            trainable_params(new_model),
            args.local_lr,
        )
        criterion = torch.nn.CrossEntropyLoss().to(device)
        new_model.train()
        for _ in range(args.local_epoch):
            for x, y in dataloader:
                if args.dataset != "agnews":
                    x, y = x.to(device), y.to(device)
                if len(x) <= 1:
                    continue
                optimizer.zero_grad()

                logit = new_model(x)
                loss = criterion(logit, y)
                loss.backward()
                optimizer.step()


        new_param = None
        for name, parameter in new_model.named_parameters():
            if args.dataset == "agnews":
                if "classifier.weight" in name:
                    new_param = deepcopy(parameter)
            elif args.dataset == "cifar10":
                if "layer4.1.conv2.weight" in name:
                    new_param = deepcopy(parameter)
            elif args.dataset == "fer2013":
                if "features.40.weight" in name:
                    new_param = deepcopy(parameter)
            elif args.dataset == "gtsrb":
                if "layer4.1.conv2.weight" in name:
                    new_param = deepcopy(parameter)
            else:
                if 'conv2.weight' in name:  # 获取名为 'conv1' 的层的参数
                    new_param = deepcopy(parameter)
        old_param = old_param.cpu().detach().numpy()
        new_param = new_param.cpu().detach().numpy()

        grad = 0
        grad_list = []
        for (item_old, item_new) in zip(old_param, new_param):
            for i in range(len(item_old)):
                old_param_line = item_old[i].flatten()
                new_param_line = item_new[i].flatten()
                tep = (old_param_line - new_param_line) / args.local_lr
                for j in tep:
                    grad += abs(j)
      
        # grad_list = np.array(grad_list)
        # print(grad_list.shape)
        # print(grad)
        # result_queue.put(grad)
        return grad


if __name__ == "__main__":
    server = PPA()
    server.get_class_indices()
    server.run()

