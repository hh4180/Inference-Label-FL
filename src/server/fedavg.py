import math
import signal
import numpy as np
from opacus.validators import ModuleValidator
from scipy import stats
from torch.optim import SGD, Adam
import torch.nn as nn
from torchvision.transforms import Compose, Normalize
import torch.nn.functional as F
import pickle
import sys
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
from path import Path
from rich.console import Console
from rich.progress import track
from tqdm import tqdm
from torchvision import models, transforms
from scipy.stats import entropy, wasserstein_distance
from scipy import stats


_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)

from data.utils.constants import MEAN, STD
from data.utils.datasets import DATASETS
from src.config.utils import LOG_DIR, fix_random_seed, trainable_params
from src.config.models import MODEL_DICT
from src.config.args import get_fedavg_argparser
from src.client.fedavg import FedAvgClient
from src.config.models import ResNet18
from src.config.vgg import VGG


# os.environ["CUDA_VISIBLE_DEVICES"] = "3"
class FedAvgServer:
    def __init__(
            self,
            algo: str = "FedAvg",
            args: Namespace = None,
            unique_model=False,
            default_trainer=True,
    ):

        self.args = get_fedavg_argparser().parse_args() if args is None else args

        self.delta = 1e-5
        self.sigma = 0
        self.algo = algo
        self.unique_model = unique_model
        fix_random_seed(self.args.seed)


        self.dataset_type = ''
        if self.args.alpha != 0:  # Dirichlet(alpha)
            self.dataset_type = 'a=' + str(self.args.alpha)
        elif self.args.classes != 0:  # randomly assign classes
            self.dataset_type = 'c=' + str(self.args.classes)
        else:
            self.dataset_type = 'iid'

        # print(self.dataset_type)

        with open(_PROJECT_DIR / "data" / self.args.dataset / "args_" + self.dataset_type + ".json", "r") as f:
            self.args.dataset_args = json.load(f)

        # get client party info
        self.train_clients: List[int] = None
        self.test_clients: List[int] = None
        self.client_num_in_total: int = None
        try:
            partition_path = _PROJECT_DIR / "data" / self.args.dataset / "partition_" + self.dataset_type + ".pkl"
            with open(partition_path, "rb") as f:
                partition = pickle.load(f)
        except:
            raise FileNotFoundError(f"Please partition {args.dataset} first.")
        self.train_clients = partition["separation"]["train"]
        self.test_clients = partition["separation"]["test"]
        self.client_num_in_total = partition["separation"]["total"]
        data_indices: List[List[int]] = partition["data_indices"]
        self.data_indices = data_indices
        
        if self.args.dp_epsilon != 0:
            self.dataset_type += "_dp=" + str(self.args.dp_epsilon)

        # init model(s) parameters
        self.device = torch.device(
            "cuda" if self.args.server_cuda and torch.cuda.is_available() else "cpu"
        )
        # self.model = MODEL_DICT[self.args.model](self.args.dataset).to(self.device)
        if self.args.dataset == "fer2013":
            self.model = VGG('VGG16', 7).to(self.device)
        elif self.args.dataset == "cifar10":
            self.model = ResNet18(10).to(self.device)
        elif self.args.dataset == "tiny_imagenet":
            self.model = VGG('VGG16', output_dim=200).to(self.device)
        else:
            self.model = MODEL_DICT[self.args.model](self.args.dataset).to(self.device)


        # self.model.check_avaliability()
        self.trainable_params_name, init_trainable_params = trainable_params(
            self.model, requires_name=True
        )


        self.global_params_dict: OrderedDict[str, torch.nn.Parameter] = OrderedDict(
            zip(self.trainable_params_name, deepcopy(init_trainable_params))
        )

        # To make sure all algorithms run through the same client sampling stream.
        # Some algorithms' implicit operations at client side may disturb the stream if sampling happens at each FL round's beginning.
        self.client_sample_stream = [
            random.sample(
                self.train_clients, int(self.client_num_in_total * self.args.join_ratio)
            )
            for _ in range(self.args.global_epoch)
        ]
        # self.client_sample_stream = [
        #     [(i + j * int(self.client_num_in_total * self.args.join_ratio)) % 30 for i in range(int(self.client_num_in_total * self.args.join_ratio))]
        #     for j in range(self.args.global_epoch)
        # ]
        # self.client_sample_stream = [
        #     [i for i in range(12)]
        #     for _ in range(self.args.global_epoch)
        # ]
        self.selected_clients: List[int] = []
        self.current_epoch = 0

        # variables for logging
        if self.args.visible:
            self.viz = Visdom()
            self.viz_win_name = (
                    f"{self.algo}"
                    + f"_{self.args.dataset}"
                    + f"_{self.args.global_epoch}"
                    + f"_{self.args.local_epoch}"
            )
        self.clients_metrics = {i: {} for i in self.train_clients}
        self.clients_acc_stats = {i: {} for i in self.train_clients}
        self.logger = Console(record=self.args.log, log_path=False, log_time=False)
        self.test_results: Dict[int, Dict[str, str]] = {}
        self.train_progress_bar = (
            track(
                range(self.args.global_epoch),
                "[bold green]Training...",
                console=self.logger,
            )
            if not self.args.log
            else tqdm(range(self.args.global_epoch), "Training...")
        )

        # auxiliary data
        self.auxdata = []
        self.auxloader = None

        # 记录各个客户端在辅助数据集上的准确率
        self.acc_of_client = {key: {"acc_of_class": [], "test_correct": []} for key in range(self.client_num_in_total)}

        self.logger.log("=" * 20, "ALGORITHM:", self.algo, "=" * 20)
        self.logger.log("Experiment Arguments:", dict(self.args._get_kwargs()))
        self.samples_per_class = 200


        # init trainer
        self.trainer = None
        # if default_trainer:
        #     self.trainer = FedAvgClient(deepcopy(self.model), self.args, self.logger)

        if self.args.dataset == 'cifar10':
            transform = Compose([  # 数据增强操作，训练集的预处理
                transforms.ToPILImage(),
                transforms.RandomCrop(32, padding=4),  # 随机剪裁，大小为32*32，添加4个像素的填充内容
                transforms.RandomHorizontalFlip(),  # 随机垂直方向的翻转
                transforms.ToTensor(),
                transforms.Normalize(MEAN[self.args.dataset], STD[self.args.dataset])  # 归一化操作，数值是抽样得到的，无需考虑太
                # 多，分别是均值和标准差
            ])
            target_transform = None
        elif self.args.dataset == "fer2013" :
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(),
                # transforms.RandomRotation(5),
                transforms.ToTensor(),
            ])
            target_transform = None
        elif self.args.dataset == "imdb" or self.args.dataset == "agnews":
            transform = None
            target_transform = None
        else:
            transform = Compose(
                [Normalize(MEAN[self.args.dataset], STD[self.args.dataset])]
            )
            # transform = None
            target_transform = None

        self.dataset = DATASETS[self.args.dataset](
            root=_PROJECT_DIR / "data" / self.args.dataset,
            args=self.args.dataset_args,
            transform=transform,
            target_transform=target_transform,
        )

        self.num_class = len(self.dataset.classes)

        self.shadowLoader = []
        self.shadow_subset = []
        self.class_datas = [[0 for i in range(self.num_class)] for j in range(self.num_class)]
        self.clients = []

        for i in range(self.client_num_in_total):
            if default_trainer:
                client = FedAvgClient(deepcopy(self.model), self.args, self.logger, i, self.dataset, data_indices)
                client.load_dataset()
                self.clients.append(client)

        # distribution of clients
        self.client_distribution = []
        self.client_test_rel = [{} for _ in range(self.client_num_in_total)]
        for i in range(self.client_num_in_total):
            self.client_distribution.append(self.clients[i].get_distribution(i))
            self.client_distribution[i] = [round(value, 4) for value in self.client_distribution[i]]
            self.client_test_rel[i]["distribution"] = self.client_distribution[i]
            self.client_test_rel[i]["acc"] = []
            self.client_test_rel[i]["logit"] = []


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
                    processed_text = _text.detach().clone().to(device)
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

        if self.args.dataset == "awgnews":
            self.optimizer = Adam(
                trainable_params(self.model),
                self.args.local_lr,
                # self.args.momentum,
            )
        else:
            self.optimizer = SGD(
                trainable_params(self.model),
                self.args.local_lr,
                self.args.momentum,
                self.args.weight_decay,
            )
        # self.optimizer = SGD(self.model.parameters(), 1e-3)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.ccs_pre = [[0 for _ in range(self.num_class)] for _ in range(self.client_num_in_total)]
        self.shadow_distribution = []
        self.shadow_weights = [self.global_params_dict for _ in range(self.num_class)]
        
    def train(self):
        self.init_shadow_distribution()
        
        for E in self.train_progress_bar:
            self.current_epoch = E
            
            # torch.save(self.global_params_dict, _PROJECT_DIR / "result" / "models" / self.args.dataset / f"prune_{self.args.pruning_rate}_global_model_{self.dataset_type}_{E}.pth")
            
            torch.save(self.global_params_dict, _PROJECT_DIR / "result" / "models" / self.args.dataset / f"global_model_{self.dataset_type}_{E}.pth")

            if (E + 1) % self.args.verbose_gap == 0:
                self.logger.log("-" * 26, f"TRAINING EPOCH: {E + 1}", "-" * 26)

            self.selected_clients = self.client_sample_stream[E]

            if (E + 1) % self.args.test_gap == 0:
                self.test()

            delta_cache = []
            weight_cache = []

            for client_id in self.selected_clients:

                delta, weight, self.clients_metrics[client_id][E] = self.clients[client_id].train(
                    client_id=client_id,
                    new_parameters=deepcopy(self.global_params_dict),
                    verbose=((E + 1) % self.args.verbose_gap) == 0,
                    # verbose=True,
                )
                delta_cache.append(delta)
                weight_cache.append(weight)
            
            norm_list = []
            for delta in delta_cache:
                grad = torch.cat([p.view(-1) for _, p in delta.items()])
                l2_norm = torch.norm(grad, p=2).item()
                norm_list.append(l2_norm)
            
            max_norm = max(norm_list)
            min_norm = min(norm_list)
            avg_norm = sum(norm_list) / len(norm_list)
            norm_stats = {
                "max": max_norm,
                "min": min_norm,
                "avg": avg_norm
            }
            # if E == 1:
            #     with open(_PROJECT_DIR / "result" / self.args.dataset / f"prune_{self.args.pruning_rate}_{self.dataset_type}_norm.json", "w") as f:
            #         json.dump(norm_stats, f)
            # if (E == 5):
            #     torch.save(self.global_params_dict, _PROJECT_DIR / "ppa" / self.args.dataset / f"{self.algo}_model_prune  _{self.args.pruning_rate}_{self.dataset_type}.pt")


            #     delta_copy = [None for _ in range(self.client_num_in_total)]
            #     for cli_id, delta in zip(self.selected_clients, delta_cache):
            #         delta_copy[cli_id] = delta


            #     torch.save(delta_copy, _PROJECT_DIR / "ppa" / self.args.dataset / f"{self.algo}_delta_list_prune_{self.args.pruning_rate}_{self.dataset_type}.pt")
                
            #     with open( _PROJECT_DIR / "ppa" / self.args.dataset / f"client_distribution_prune_{self.args.pruning_rate}_{self.dataset_type}.json", "w",
            #             encoding="utf-8") as f:
            #         json.dump(self.client_distribution, f)
            
            
            if E == 1:
                with open(_PROJECT_DIR / "result" / self.args.dataset / f"prune_{self.args.pruning_rate}_{self.dataset_type}_norm.json", "w") as f:
                    json.dump(norm_stats, f)
            if (E == 5):
                torch.save(self.global_params_dict, _PROJECT_DIR / "ppa" / self.args.dataset / f"{self.algo}_{self.dataset_type}.pt")


                delta_copy = [None for _ in range(self.client_num_in_total)]
                for cli_id, delta in zip(self.selected_clients, delta_cache):
                    delta_copy[cli_id] = delta


                torch.save(delta_copy, _PROJECT_DIR / "ppa" / self.args.dataset / f"{self.algo}_delta_list_{self.dataset_type}.pt")
                
                with open( _PROJECT_DIR / "ppa" / self.args.dataset / f"client_distribution_{self.dataset_type}.json", "w",
                        encoding="utf-8") as f:
                    json.dump(self.client_distribution, f)                

            for client_id, delta in zip(self.selected_clients, delta_cache):
                client_weight = self.get_origin_model(delta)
                test_acc = self.test_client_acc(client_weight)
                acc_of_class = test_acc["acc_of_class"]
                self.client_test_rel[client_id]["acc"].append(acc_of_class)
                self.client_test_rel[client_id]["logit"].append(test_acc["logit"])


            next_global_params_dict = self.aggregate(delta_cache, weight_cache)
            # test_rel = self.test_client_acc(deepcopy(next_global_params_dict))
            # self.logger.log("Train Epoch: {}, test acc: {}".format(self.current_epoch, test_rel["acc_total"]))
            
            self.global_params_dict = next_global_params_dict
            
            
            # file_path = os.path.join(_PROJECT_DIR, "result", self.args.dataset, f"{self.args.dataset}_decaf_result.json")
            # try:
            #     with open(file_path, 'r') as file:
            #         data = json.load(file)
            # except FileNotFoundError:
            #     data = {}  
            #     with open(file_path, 'w') as file:
            #         json.dump(data, file, indent=4)
            #         print("create file")
            # rel = {}
            # rel["pre_result"] = []
            
            # self.ccs(delta_cache)
            # pre = self.decaf(delta_cache)
            
            # save_rel = [[] for _ in range(self.client_num_in_total)]
            # for clien_id, v in zip(self.selected_clients, pre):
            #     save_rel[clien_id] = v
           
            
            # # rel["pre_result"] = save_rel
            # # data[self.dataset_type] = rel
            # # with open(file_path, 'w') as file:
            # #     json.dump(data, file, indent=4)

            
            
            # kl_distances = []
            # L1_distances = []
            # cos_distances = []
            # wass_distances = []
            # js_distances = []

            
            # # for client_id, delta in enumerate(predited_delta):
            # for client_id, predicted in enumerate(pre):
            #     real = self.client_distribution[client_id]
                
            #     real = np.array(real)
            #     predicted = np.array(predicted) 
                
            #     L1 = np.linalg.norm(predicted - real, ord=1)
            #     L1_distances.append(L1)

            #     cos = F.cosine_similarity(torch.from_numpy(predicted), torch.from_numpy(real), dim=0).item()
            #     cos_distances.append(1-cos)

            #     real = np.array(real) + 1e-4
            #     predicted = np.array(predicted) + 1e-4
            #     kl = stats.entropy(real, predicted)
            #     kl_distances.append(kl)
                
                
            #     dis = [j for j in range(self.num_class)]
            #     wasserstein = wasserstein_distance(dis, dis, real, predicted)
            #     wass_distances.append(wasserstein)
                
            #     M = (predicted + real) / 2
            #     js = 0.5 * entropy(predicted, M) + 0.5 * entropy(real, M)
            #     js_distances.append(js)
             

            # num = len(self.selected_clients)

            # print("average of kl distance: {}".format(sum(kl_distances)/num))
            # print("average of L1 distance: {}".format(sum(L1_distances)/num))
            # print("average of cos distance: {}".format(sum(cos_distances)/num))
            # print("average of wass distance: {}".format(sum(wass_distances)/num))
            # print("average js distance: {}".format(sum(js_distances)/num))
            
            self.log_info()

    def test(self):
        loss_before, loss_after = [], []    
        correct_before, correct_after = [], []
        num_samples = []
        for client_id in self.test_clients:
            client_local_params = self.generate_client_params(client_id)
            stats = self.clients[client_id].test(client_id, client_local_params)

            correct_before.append(stats["before"]["test"]["correct"])
            correct_after.append(stats["after"]["test"]["correct"])
            loss_before.append(stats["before"]["test"]["loss"])
            loss_after.append(stats["after"]["test"]["loss"])
            num_samples.append(stats["before"]["test"]["size"])

        loss_before = torch.tensor(loss_before)
        loss_after = torch.tensor(loss_after)
        correct_before = torch.tensor(correct_before)
        correct_after = torch.tensor(correct_after)
        num_samples = torch.tensor(num_samples)

        self.test_results[self.current_epoch + 1] = {
            "loss": "{:.4f} -> {:.4f}".format(
                loss_before.sum() / num_samples.sum(),
                loss_after.sum() / num_samples.sum(),
            ),
            "accuracy": "{:.2f}% -> {:.2f}%".format(
                correct_before.sum() / num_samples.sum() * 100,
                correct_after.sum() / num_samples.sum() * 100,
            ),
        }

    @torch.no_grad()
    def update_client_params(self, client_params_cache: List[List[torch.nn.Parameter]]):
        if self.unique_model:
            for i, client_id in enumerate(self.selected_clients):
                self.client_trainable_params[client_id] = [
                    param.detach().to(self.device) for param in client_params_cache[i]
                ]
        else:
            raise RuntimeError( 
                "FL system don't preserve params for each client (unique_model = False)."
            )

    def generate_client_params(self, client_id: int) -> Dict[str, torch.Tensor]:
        if self.unique_model:
            return OrderedDict(
                zip(self.trainable_params_name, self.client_trainable_params[client_id])
            ) 
        else:
            return self.global_params_dict

    @torch.no_grad()
    def aggregate(self, delta_cache: List[List[torch.Tensor]], weight_cache: List[int]):

        next_global_params_dict = deepcopy(self.global_params_dict)

        weights = torch.tensor(weight_cache, device=self.device) / sum(weight_cache)
        delta_list = [list(delta.values()) for delta in delta_cache]
        aggregated_delta = [
            torch.sum(weights * torch.stack(diff, dim=-1), dim=-1)
            for diff in zip(*delta_list)
        ]

        for param, diff in zip(next_global_params_dict.values(), aggregated_delta):
            param.data -= diff.to(self.device)

        return next_global_params_dict


    def check_convergence(self):
        train_correct_before = [
            [
                self.clients_metrics[cid][epoch]["before"]["train"]["correct"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        train_correct_after = [
            [
                self.clients_metrics[cid][epoch]["after"]["train"]["correct"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        train_num_samples = [
            [
                self.clients_metrics[cid][epoch]["before"]["train"]["size"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        test_correct_before = [
            [
                self.clients_metrics[cid][epoch]["before"]["test"]["correct"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        test_correct_after = [
            [
                self.clients_metrics[cid][epoch]["after"]["test"]["correct"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]
        test_num_samples = [
            [
                self.clients_metrics[cid][epoch]["before"]["test"]["size"]
                for cid in clients
            ]
            for (epoch, clients) in enumerate(self.client_sample_stream)
        ]

        self.logger.log("Convergence on train data:")
        self.logger.log("Accuracy (before):")
        acc_range = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
        min_acc_idx = 10
        max_acc = 0
        for E, (corr, n) in enumerate(zip(train_correct_before, train_num_samples)):
            acc_before = sum(corr) / (sum(n) * 100.0)
            for i, acc in enumerate(acc_range):
                if acc_before >= acc and acc_before > max_acc:
                    self.logger.log(
                        "{} achieved {}%({:.2f}%) at epoch: {}".format(
                            self.algo, acc, acc_before, E
                        )
                    )
                    max_acc = acc_before
                    min_acc_idx = i
                    break
            acc_range = acc_range[:min_acc_idx]

        self.logger.log("\nAccuracy (after):")
        acc_range = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
        min_acc_idx = 10
        max_acc = 0
        for E, (corr, n) in enumerate(zip(train_correct_after, train_num_samples)):
            acc_after = sum(corr) / sum(n) * 100.0
            for i, acc in enumerate(acc_range):
                if acc_after >= acc and acc_after > max_acc:
                    self.logger.log(
                        "{} achieved {}%({:.2f}%) at epoch: {}".format(
                            self.algo, acc, acc_after, E
                        )
                    )
                    max_acc = acc_after
                    min_acc_idx = i
                    break
            acc_range = acc_range[:min_acc_idx]

        self.logger.log("\nConvergence on test data:")
        self.logger.log("Accuracy (before):")
        acc_range = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
        min_acc_idx = 10
        max_acc = 0
        for E, (corr, n) in enumerate(zip(test_correct_before, test_num_samples)):
            acc_before = sum(corr) / sum(n) * 100.0
            for i, acc in enumerate(acc_range):
                if acc_before >= acc and acc_before > max_acc:
                    self.logger.log(
                        "{} achieved {}%({:.2f}%) at epoch: {}".format(
                            self.algo, acc, acc_before, E
                        )
                    )
                    max_acc = acc_before
                    min_acc_idx = i
                    break
            acc_range = acc_range[:min_acc_idx]

        self.logger.log("\nAccuracy (after):")
        acc_range = [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
        min_acc_idx = 10
        max_acc = 0
        for E, (corr, n) in enumerate(zip(test_correct_after, test_num_samples)):
            acc_after = sum(corr) / sum(n) * 100.0
            for i, acc in enumerate(acc_range):
                if acc_after >= acc and acc_after > max_acc:
                    self.logger.log(
                        "{} achieved {}%({:.2f}%) at epoch: {}".format(
                            self.algo, acc, acc_after, E
                        )
                    )
                    max_acc = acc_after
                    min_acc_idx = i
                    break
            acc_range = acc_range[:min_acc_idx]


    def load_auxiliary_dataset(self):
        ori_dataset = self.dataset
        # print(ori_dataset.classes)
        num_classes = len(ori_dataset.classes)

        targets_numpy = self.dataset.targets
        total_num = len(targets_numpy)
        start_index = int(total_num * 0.1)
        class_samples = [[] for _ in range(self.num_class)]
        for i in range(start_index, total_num):
            class_samples[targets_numpy[i]].append(i)


        # class_samples = [np.where(targets_numpy == (i+1))[0] for i in range(num_classes)]
        self.class_datas = class_samples

    def load_shadow_data(self, data_indices: List):

        dataset = Subset(self.dataset, indices=data_indices)
        return DataLoader(dataset, batch_size=self.args.batch_size, collate_fn=self.collate_batch, shuffle=True)
    
    def shadow_fit(self, dataloader):
        self.model.train()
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
    
    
    def shadow_train(self, dataloader):

        # self.model.load_state_dict(self.global_params_dict, strict=False)
        with torch.no_grad():
            for (name, new_param), param in zip(self.global_params_dict.items(), self.model.parameters()):
                param.data = deepcopy(new_param)

        params = trainable_params(self.model)

        self.shadow_fit(dataloader)

        new_weight = OrderedDict()
        for name, para in self.model.named_parameters():
            new_weight[name] = para

        delta = OrderedDict()
        for (name, p0), p1 in zip(
                self.global_params_dict.items(), trainable_params(self.model)
        ):
            delta[name] = p0.to(self.device) - p1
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



    def get_origin_model(self, delta):
        model_params_dict = deepcopy(self.global_params_dict)
        delta_list = list(delta.values())
        for param, diff in zip(model_params_dict.values(), delta_list):
            param.data -= diff.to(self.device)
        return model_params_dict


    def test_client_acc(self, model_params):

        testset = []
        for i in range(len(self.class_datas)):
            testset.extend(self.class_datas[i][:200])
        testdata = DataLoader(Subset(self.dataset, indices=testset), batch_size=self.args.batch_size, collate_fn=self.collate_batch, shuffle=False)

        rel = self.model_test(model_params, testdata)

        return rel

    def model_test(self, weight, testdata):
        
        test_model = deepcopy(self.model)
        test_model.load_state_dict(weight, strict=False)
        # with torch.no_grad():
        #     for (name, new_param), param in zip(weight.items(), self.model.parameters()):
        #         param.data = deepcopy(new_param)
        
        test_model.eval()
        train_loss, test_loss = 0, 0
        train_correct, test_correct = 0, 0
        total_num =  0
        criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        test_rel = {}
        
        params = trainable_params(test_model)

        class_correct = list(0. for i in range(self.num_class))
        class_total = list(0. for i in range(self.num_class))
        class_value = list(0. for i in range(self.num_class))

        if len(testdata) > 0:
            for x, y in testdata:
                if self.args.dataset != "agnews":
                    x, y = x.to(self.device), y.to(self.device)
                logits = test_model(x)
                confidnece = F.softmax(logits, dim=-1)
                test_loss += criterion(logits, y).item()
                pred = torch.argmax(logits, -1)
                test_correct += (pred == y).sum().item()

                c = (pred == y).squeeze()
                if c.dim() == 0:
                    label = y.item()
                    class_correct[label] += c.item()
                    class_total[label] += 1
                    class_value[label] += confidnece[label].item()
                else:
                    for i in range(len(y)):
                        label = y[i].item()
                        class_correct[label] += c[i].item()
                        class_total[label] += 1
                        class_value[label] += confidnece[i][label].item()
                total_num += len(y)

            acc_of_class = torch.tensor(class_correct) / torch.tensor(class_total)
            acc_of_class = [round(elem.item(), 5) for elem in acc_of_class]
            # formatted_output = ", ".join([f"{x:.{4}f}" for x in acc_of_class])
            # print(formatted_output)
            acc_total = test_correct / total_num
            test_rel["acc_of_class"] = acc_of_class
            test_rel["acc_total"] = acc_total
            test_rel["logit"] = class_value
        return test_rel


    def log_info(self):
        train_correct_before, train_correct_after = 0, 0
        test_correct_before, test_correct_after = 0, 0
        train_acc_before, train_acc_after = 0, 0
        test_acc_before, test_acc_after = 0, 0
        train_num_samples, test_num_samples = 0, 0

        # In the `user` split, there is no test data held by train clients, so plotting is unnecessary.
        if self.args.eval_test and self.args.dataset_args["split"] != "user":
            test_correct_before = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["before"]["test"][
                        "correct"
                    ]
                    for cid in self.selected_clients
                ]
            )
            test_correct_after = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["after"]["test"][
                        "correct"
                    ]
                    for cid in self.selected_clients
                ]
            )
            test_num_samples = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["before"]["test"][
                        "size"
                    ]
                    for cid in self.selected_clients
                ]
            )

            # for cid in self.selected_clients:
            #     self.logger.log(
            #         "client:{} train loss before: {} -> loss after: {}".format(cid, self.clients_metrics[cid][self.current_epoch]["before"]["train"]["loss"], self.clients_metrics[cid][self.current_epoch]["after"]["train"]["loss"])
            #     )
            #
            # for cid in self.selected_clients:
            #     self.logger.log(
            #         "client:{} test loss before: {} -> loss after: {}".format(cid, self.clients_metrics[cid][self.current_epoch]["before"]["test"]["loss"], self.clients_metrics[cid][self.current_epoch]["after"]["test"]["loss"])
            #     )

            test_acc_before = (
                    test_correct_before.sum(dim=-1, keepdim=True)
                    / test_num_samples.sum()
                    * 100.0
            ).item()
            self.logger.log(
                "test_acc_before: {}".format(test_acc_before)
            )

            test_acc_after = (
                    test_correct_after.sum(dim=-1, keepdim=True)
                    / test_num_samples.sum()
                    * 100.0
            ).item()
            self.logger.log(
                "test_acc_after: {}".format(test_acc_after)
            )
            
            # self.model_test_rel[self.current_epoch] = {
            #     "test_acc_before": test_acc_before,
            #     "test_acc_after": test_acc_after,
            # }

            if self.args.visible:
                opt1 = {
                    "title": self.viz_win_name,
                    "xlabel": "Communication Rounds",
                    "ylabel": "Accuracy",
                }
                self.viz.line(
                    [test_acc_before],
                    [self.current_epoch],
                    win=self.viz_win_name,
                    update="append",
                    name="test_acc(before)",
                    opts=opt1,
                )
                self.viz.line(
                    [test_acc_after],
                    [self.current_epoch],
                    win=self.viz_win_name,
                    update="append",
                    name="test_acc(after)",
                    opts=opt1,
                )


        if self.args.eval_train:
            train_correct_before = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["before"]["train"][
                        "correct"
                    ]
                    for cid in self.selected_clients
                ]
            )
            train_correct_after = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["after"]["train"][
                        "correct"
                    ]
                    for cid in self.selected_clients
                ]
            )
            train_num_samples = torch.tensor(
                [
                    self.clients_metrics[cid][self.current_epoch]["before"]["train"][
                        "size"
                    ]
                    for cid in self.selected_clients
                ]
            )

            train_acc_before = (
                    train_correct_before.sum(dim=-1, keepdim=True)
                    / train_num_samples.sum()
                    * 100.0
            ).item()
            train_acc_after = (
                    train_correct_after.sum(dim=-1, keepdim=True)
                    / train_num_samples.sum()
                    * 100.0
            ).item()
            if self.args.visible:
                self.viz.line(
                    [train_acc_before],
                    [self.current_epoch],
                    win=self.viz_win_name,
                    update="append",
                    name="train_acc(before)",
                    opts=dict(
                        title=self.viz_win_name,
                        xlabel="Communication Rounds",
                        ylabel="Accuracy",
                    ),
                )
                self.viz.line(
                    [train_acc_after],
                    [self.current_epoch],
                    win=self.viz_win_name,
                    update="append",
                    name="train_acc(after)",
                )

        if self.args.save_allstats:
            for client_id in self.selected_clients:
                self.clients_acc_stats[client_id][
                    self.current_epoch
                ] = "acc (train): {:.2f}% -> {:.2f}%, acc (test): {:.2f}% -> {:.2f}%".format(
                    train_acc_before, train_acc_after, test_acc_before, test_acc_after
                )

    def run(self):
        # if self.trainer is None:
        #     raise RuntimeError(
        #         "Specify your unique trainer or set `default_trainer` as True."
        #     )

        if self.args.visible:
            self.viz.close(win=self.viz_win_name)

        self.train()

        self.logger.log(
            "=" * 20, self.algo, "TEST RESULTS:", "=" * 20, self.test_results
        )

        self.check_convergence()

        for i in range(self.client_num_in_total):
            self.client_test_rel[i]["model test acc"] = self.clients_metrics[i]
        # with open(
        #         _PROJECT_DIR / "result" / self.args.dataset / f"prune_{self.args.pruning_rate}_test_logit_{self.client_num_in_total}_{self.dataset_type}.json", "w", encoding="utf-8") as f:
        #     json.dump(self.client_test_rel, f)
        
        with open(
                _PROJECT_DIR / "result" / self.args.dataset / f"test_result_{self.client_num_in_total}_{self.dataset_type}.json", "w", encoding="utf-8") as f:
            json.dump(self.test_results, f)
            
    def init_shadow_distribution(self):
        for i in range(self.num_class):
            tmp = [0 for _ in range(self.num_class)]
            for j in range(self.num_class):
                if i == j:
                    tmp[j] = 1
                else:
                    tmp[j] = 0
            self.shadow_distribution.append(tmp)

        for i in range(self.num_class):
            shadow_data = []
            for dis, samples in zip(self.shadow_distribution[i], self.class_datas):
                sample_num = math.floor(dis * self.samples_per_class)
                if sample_num > 0:
                    selected_samples = random.sample(samples, int(dis * self.samples_per_class))
                    shadow_data.extend(selected_samples)
            trainset = Subset(self.dataset, indices=shadow_data)

            self.shadowLoader.append(
                DataLoader(trainset, batch_size=self.args.batch_size, collate_fn=self.collate_batch, shuffle=True))
    def ccs(self, deltas):
        
        shadow_delta = []

        for i in range(self.num_class):

            self.shadow_weights[i] = self.shadow_train(self.shadowLoader[i])

            delta = OrderedDict()
            for (name, p0), p1 in zip(
                    self.global_params_dict.items(), trainable_params(self.shadow_weights[i])
            ):
                delta[name] = p0.to(self.device) - p1

            shadow_delta.append(self.shadow_weights[i])
        
        num = len(self.selected_clients)
        B = []
        for param in shadow_delta:
            if self.args.dataset == "cifar10":
                B.append(param["classifier.bias"].cpu().detach().tolist())
            elif self.args.dataset == "fer2013":
                B.append(param["classifier.bias"].cpu().detach().tolist())
            else:
                B.append(param["classifier.bias"].cpu().detach().tolist())


        B = np.array(B, dtype=np.float32)
        B = B.T
        # B = torch.from_numpy(B)*100
        predicted_dis = [[] for _ in range(self.client_num_in_total)]
        for i in range(num):
            client_id = self.selected_clients[i]
            if self.args.dataset == "cifar10":
                b = deltas[i]["classifier.bias"]
            elif self.args.dataset == "fer2013":
                b = deltas[i]["classifier.bias"]
            else:
                b = deltas[i]["classifier.bias"]
                

            b = np.array(b.cpu().detach().tolist(), dtype=np.float32)

            # try:
            #     pre, tmp = nnls(B, b)
            # except Exception as e:
            #     print(f"An error occurred: {e}")
            #     continue
            
            pre, residuals, rank, s = np.linalg.lstsq(B, b, rcond=None)
            min_value = min(pre)
            max_value = max(pre)
            pre = [(x - min_value) / (max_value - min_value) if max_value != min_value else 0 for x in pre]
   
            # b = torch.from_numpy(b)*100


            # # 初始化 x，设置为可优化参数
            # x = torch.randn(B.shape[1], requires_grad=True)
            # optimizer = torch.optim.SGD([x], lr=1e-2)

            # for epoch in range(1000):
            #     optimizer.zero_grad()

            #     # 约束 x 为非负
            #     x_proj = torch.clamp(x, min=0)

            #     # 计算损失并反向传播
            #     loss = F.mse_loss(B @ x_proj, b)
            #     loss.backward()
            #     optimizer.step()

            #     # 再次投影，确保 x 非负
            #     with torch.no_grad():
            #         x.clamp_(min=0)

            #     # if epoch % 100 == 0:
            #     #     print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

            # # 最终结果
            # pre = x.detach().numpy()
            
            

            total = sum(pre)
            pre = [x / total for x in pre]
            predicted_dis[client_id] = list(pre)
            client_dis = self.client_distribution[client_id]
            self.ccs_pre[client_id] = [a + b for a, b in zip(self.ccs_pre[client_id], pre)]
            self.ccs_pre[client_id] = pre
            
        self.show_performance("ccs", predicted_dis)
        return predicted_dis

    def show_ccs(self):
        rel = [{} for _ in range(self.client_num_in_total)]
        for i in range(len(self.ccs_pre)):
            total = sum(self.ccs_pre[i])
            tmp = [round(x / total, 4) for x in self.ccs_pre[i]]
            rel[i]["ccs pre"] = tmp
            rel[i]["real dis"] = self.client_distribution[i]
        # with open(
        #         _PROJECT_DIR / "result" / self.args.dataset / "ccs_result_" + str(self.client_num_in_total) + "_" + str(
        #                 self.args.global_epoch) + "_" + str(
        #             self.args.local_epoch) + "_jr=" + str(self.args.join_ratio) + self.dataset_type + ".json", "w", encoding="utf-8") as f:
        #     json.dump(rel, f)
    def show_performance(self, fun_name, predicted_dis):
        kl_distances = []
        L1_distances = []
        cos_distances = []
        wass_distances = []
        js_distances = []
    

        result = []
        for i in range(self.client_num_in_total):

            tmp = {}
            # pre = self.attack_accuracy[i].index(max(self.attack_accuracy[i]))
            tmp["real dis"] = self.client_distribution[i]

            tmp["predicted dis"] = predicted_dis[i]
            result.append(tmp)
            predicted = predicted_dis[i]
            real = self.client_distribution[i]
        
            real = np.array(real)
            predicted = np.array(predicted) 
            
            L1 = np.linalg.norm(predicted - real, ord=1)
            L1_distances.append(L1)

            cos = F.cosine_similarity(torch.from_numpy(predicted), torch.from_numpy(real), dim=0).item()
            cos_distances.append(1-cos)

            real = np.array(real) + 1e-4
            predicted = np.array(predicted) + 1e-4
            kl = stats.entropy(real, predicted)
            kl_distances.append(kl)
            
            
            dis = [j for j in range(self.num_class)]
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
        self.logger.log(fun_name + ": ")
        self.logger.log("average of wass distance: {}".format(sum(wass_distances)/self.client_num_in_total))
        self.logger.log("average of kl distance: {}".format(sum(kl_distances)/self.client_num_in_total))
        self.logger.log("average js distance: {}".format(sum(js_distances)/self.client_num_in_total))
        self.logger.log("average of L1 distance: {}".format(sum(L1_distances)/self.client_num_in_total))
        self.logger.log("average of cos distance: {}".format(sum(cos_distances)/self.client_num_in_total))



        # with open(_PROJECT_DIR / "result" / self.args.dataset / f"result_{self.algo}_{fun_name}_{self.dataset_type}.json", "w", encoding="utf-8") as f:
        #     json.dump(result, f)

    def decaf(self, list):
        predicted_dis = [[] for _ in range(len(self.selected_clients))]
        
        delta_list = []
        for param in list:
            for name, p in param.items():
                if 'classifier.weight' in name:
                    delta_list.append(torch.flatten(p.detach().cpu()).numpy())
        
        for i, delta in enumerate(delta_list):
            client_id = self.selected_clients[i]
            null_class = self.class_remove(delta)
            shadow_delta = self.gradient_base_construction(null_class)
            dis = self.cleas_decomposition(shadow_delta, delta)
            pred_dis = []
            m = 0
            sum_vale = sum(dis) - dis[-1]
            for j in range(self.num_class):
                if j in null_class:
                    pred_dis.append(0)
                else :
                    pred_dis.append((dis[m]+dis[-1]) / (sum_vale+dis[-1]*(len(dis)-1)))
                    m += 1
            predicted_dis[client_id] = pred_dis 
        self.show_performance("decaf", predicted_dis)
        return predicted_dis
    
    def cleas_decomposition(self, shadow_delta, target_delta):

        weight = np.full(len(shadow_delta), 0.5).T
        target_delta = np.array(target_delta).T * 100
        shadow_delta = np.array(shadow_delta).T * 100

        epoch = 1000
        learning_rate = 1e-2

        for i in range(epoch):
        # 预测值：shadow_delta (840x11) @ weights (11x1) = 840x1
            pred = shadow_delta @ weight
            
            # 计算误差：840x1
            error = pred - target_delta
            
            # 计算均方误差损失
            loss = np.mean(error ** 2)

            
            # 计算梯度：链式法则得到梯度是 shadow_delta.T @ error (11x1)
            gradient = shadow_delta.T @ error
            
            # 更新权重
            weight -= learning_rate * gradient
            weight = np.maximum(weight, 0)
            
            # 可选：打印损失（每隔一定次数）
            # if i % 100 == 0:
            #     print(f"Iteration {i}, Loss: {loss:.6f}")
            
        return weight
    
    def gradient_base_construction(self, null_class):
        
        shadow_delta = []
        global_index = []
        for j in range(self.num_class):
            if j not in null_class:
                tmp = self.class_datas[j][:100]
                gradient = self.shadow_train(self.load_shadow_data(tmp))
                for name, p in gradient.items():
                    if 'classifier.weight' in name:
                        shadow_delta.append(torch.flatten(p.detach().cpu()).numpy())
                global_index.extend(tmp)
        
        gradient = self.shadow_train(self.load_shadow_data(global_index))
        for name, p in gradient.items():
            if 'classifier.weight' in name:
                shadow_delta.append(torch.flatten(p.detach().cpu()).numpy())
        
        return shadow_delta
        
    
    def class_remove(self, delta):
        null_class = []
        param_num = len(delta)//self.num_class
        for i in range(self.num_class):
            flag = False
            for j in range(param_num):
                if delta[i*param_num + j] < 0:
                    flag = True
                    break
            if flag == False:
                null_class.append(i)
        return null_class




if __name__ == "__main__":
    
    server = FedAvgServer()
    server.load_auxiliary_dataset()
    server.run()

