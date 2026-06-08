
import traceback
from opacus import GradSampleModule
from torchvision import models, transforms
import argparse
from collections import OrderedDict
from copy import deepcopy
import json
import math
import random
import sys
from matplotlib.colors import Normalize
import numpy as np
from path import Path
import torch
from tqdm import tqdm
import torch.nn.functional as F
import torch.nn as nn




_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)
from data.utils.constants import MEAN, STD
from data.utils.datasets import DATASETS
from data.utils.partition import dirichlet
from data.utils.partition.assign_classes import randomly_assign_classes
from data.utils.partition.iid import iid_partition
from src.config.models import MODEL_DICT
from torchvision import models
from torchvision.transforms import Compose, Normalize
from torch.optim import SGD, Adam
from torch.utils.data import Subset, DataLoader
from rich.console import Console
from rich.progress import track
from src.config.utils import trainable_params
from src.config.models import ResNet18
import torch.multiprocessing as mp
from src.client.dp_mechanism import add_noise, calculate_noise_scale, clip_gradients
from src.config.vgg import VGG
mp.set_start_method('spawn', force=True)
import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="Using a non-full backward hook")






def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="lenet5",
        choices=["lenet5", "2nn", "avgcnn", "mobile", "CNN", "lstm", "alexnet", "resnet", "text", "vggnet", "mcnn"],
        help="Model backbone FL used.",
    )
    parser.add_argument(
    "-d",
    "--dataset",
    type=str,
    choices=[
        "mnist",
        "cifar10",
        "fmnist",
        "agnews",
        "fer2013"
        ],
        default="mnist",
    )
    parser.add_argument(
        "-a",
        "--alpha",
        type=float,
        default=0,
        help="dirichlet",
    )
    parser.add_argument(
        "-c",
        "--classes",
        type=int,
        default=0,
        help="Num of classes that one client's data belong to.",
    )
    parser.add_argument(
        "-le",
        "--local_epoch",
        type=int,
        default=2,
        help="Local epoch for client local training.",
    )
    parser.add_argument(
        "-ge",
        "--global_epoch",
        type=int,
        default=100,
        help="Global epoch, also called communication round.",
    )
    parser.add_argument(
        "-iid",
        "--iid",
        type=int,
        default=1,
        help="iid",
    )
    parser.add_argument(
        "-jr",
        "--join_ratio",
        type=int,
        default=1,
        help="Join ratio for each communication round."
    )

    parser.add_argument(
        "-lr",
        "--local_lr",
        type=float,
        default=1e-2,
        help="Learning rate for client local training.",
    )
    parser.add_argument(
        "-mom",
        "--momentum",
        type=float,
        default=0.0,
        help="Momentum for client local opitimizer.",
    )
    parser.add_argument(
        "-wd",
        "--weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for client local optimizer.",
    )
    parser.add_argument(
        "-bs",
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for client local training.",
    )
    parser.add_argument(
        "-epsilon",
        "--dp_epsilon",
        type=float,
        default=0,
        help="Non-zero values as the privacy budget for differential privacy"
    )
    parser.add_argument(
        "-sn",
        "--shadow_num",
        type=int,
        default=1200,
        help="Number of shadow models."
    )
    parser.add_argument(
        "--pruning_rate",
        "-pr",
        type=float,
        default=0,
        help="Pruning rate for model pruning methods.",
    )
    # parser.add_argument(
    #     "--max_grad",
    #     type=int,
    #     help="Max gradient norm",
    # )
    # parser.add_argument(
    #     "--min_grad",
    #     type=int,
    #     help="Min gradient norm",f
    # )
     
    args = parser.parse_args()  # 4、解析参数对象获得解析对象
    return args


test_dataLoader = None
def perform_attack():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = Console(record=False, log_path=False, log_time=True)
    num_shadow_model = args.shadow_num
    if args.dataset == "agnews":
        num_class = 4
    elif args.dataset == "fer2013":
        num_class = 7
    else :
        num_class = 10
    
    dataset_type = ''
    if args.alpha != 0:  # Dirichlet(alpha)
        dataset_type = 'a=' + str(args.alpha)
    elif args.classes != 0:  # randomly assign classes
        dataset_type = 'c=' + str(args.classes)
    else:
        dataset_type = 'iid'
    if args.dp_epsilon != 0:
        dataset_type = dataset_type + '_dp=' + str(args.dp_epsilon)
    
    
    dp_epsilon = args.dp_epsilon
    dp_mechanism = 'Gaussian'
    times = args.global_epoch * args.join_ratio * args.local_epoch
    clip = 4
        
        
    if args.dataset == "agnews":
        def collate_batch(batch):
            label_list, text_list, offsets = [], [], [0]
            for _text, _label in batch:
                label_list.append(_label)
                processed_text = _text.clone().detach().to(device)
                text_list.append(processed_text)
                offsets.append(processed_text.size(0))
            label_list = torch.tensor(label_list, dtype=torch.int64)
            offsets = torch.tensor(offsets[:-1]).cumsum(dim=0)
            text_list = torch.cat(text_list)
            return (text_list.to(device), offsets.to(device)), label_list.to(device)
        collate_batch = collate_batch
    else:
        collate_batch = None
    norm_status = None
    with open(_PROJECT_DIR / "result" / args.dataset / f"{dataset_type}_norm.json", "r", encoding="utf-8") as f:
        norm_status = json.load(f)
    gradient_avg = norm_status["avg"]
    gradient_magnitude_max = norm_status["max"] + gradient_avg*0.1
    gradient_magnitude_min = norm_status["min"] - gradient_avg*0.1
    logger.log("gradient_magnitude_max: {}".format(gradient_magnitude_max))
    logger.log("gradient_magnitude_min: {}".format(gradient_magnitude_min))
    
    seed = 0
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    
    E = 0

    train_progress_bar = (
        track(
            range(args.global_epoch),
            "[bold green]Training...",
            console=logger,
        )

        # tqdm(range(self.args.args.global_epoch), "Training...")
    )
    
    
    if args.dataset == "cifar10":
        model = ResNet18(10).to(device)
    elif args.dataset == "fer2013":
        # model = ResNet18(7).to(device)
        model = VGG('VGG16').to(device)
    else:
        model = MODEL_DICT[args.model](args.dataset).to(device)


    
    if args.dataset == "agnews":
        transform = None
        target_transform = None
    elif args.dataset == "fer2013":
        transform = Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            # transforms.RandomRotation(5),
            transforms.ToTensor(),
        ])
        target_transform = None     
    elif args.dataset == 'cifar10':
        transform = Compose([  # 数据增强操作，训练集的预处理
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),  # 随机剪裁，大小为32*32，添加4个像素的填充内容
            transforms.RandomHorizontalFlip(),  # 随机垂直方向的翻转
            transforms.ToTensor(),
            transforms.Normalize(MEAN[args.dataset], STD[args.dataset])  # 归一化操作，数值是抽样得到的，无需考虑太
            # 多，分别是均值和标准差
        ])
        target_transform = None  
    else:
        transform = Compose(
            [Normalize(MEAN[args.dataset], STD[args.dataset])]
        )
        # transform = None
        target_transform = None
    
    # load dataset
    dataset = DATASETS[args.dataset](
        root=_PROJECT_DIR / "data" / args.dataset,
        args=None,
        transform=transform,
        target_transform=target_transform,
    )
    
    if args.dataset == "mnist":
        dataset = DATASETS["svhn"](
            root=_PROJECT_DIR / "data" / "svhn",
            args=None,
            transform=transform,
            target_transform=target_transform,
        )
    elif args.dataset == "cifar10":
        dataset = DATASETS["stl10"](
            root=_PROJECT_DIR / "data" / "stl10",
            args=None,
            transform=Compose([  # 数据增强操作，训练集的预处理
            transforms.ToPILImage(),
            transforms.RandomCrop(32, padding=4),  # 随机剪裁，大小为32*32，添加4个像素的填充内容
            transforms.RandomHorizontalFlip(),  # 随机垂直方向的翻转
            transforms.ToTensor(),
            transforms.Normalize(MEAN[args.dataset], STD[args.dataset])  #
        ]),
            target_transform=target_transform,
        )
    else:
        dataset = DATASETS[args.dataset](
            root=_PROJECT_DIR / "data" / args.dataset,
            args=None,
            transform=transform,
            target_transform=target_transform,
        )
    
     
    if args.alpha != 0:
        shadow_distribution = dirichlet_split_noniid(num_class, args.alpha, num_shadow_model)
    elif args.classes != 0:
        shadow_distribution = randomly_assign_classes(num_class, num_shadow_model, args.classes)
    else:  
        shadow_distribution = split_iid(num_class, num_shadow_model)
        
    if args.dp_epsilon == 0:
        add_dp = False
    else:
        add_dp = True
        noise_scale = calculate_noise_scale(dp_mechanism, dp_epsilon, delta=1e-5, times=times)
    # 添加其他参数

        setattr(args, "dp_mechanism", dp_mechanism)
        setattr(args, "noise_scale", noise_scale)
        setattr(args, "clip", clip)
    setattr(args, "add_dp", add_dp)
    setattr(args, "device", device)
    

    targets_numpy =dataset.targets
    total_num = len(targets_numpy)
    start_index = int(total_num * 0.1)
    class_samples = [[] for _ in range(num_class)]
    for i in range(start_index, total_num):
        class_samples[targets_numpy[i]].append(i)

    test_indices = []
    for i in range(10):
        indices = []
        for index, (x, y) in enumerate(dataset):
            if y.item() == i:
                indices.append(index)
                if len(indices) == 200:
                    break
        test_indices.extend(indices)
    test_dataLoader = DataLoader(Subset(dataset, test_indices), batch_size=128, shuffle=False, collate_fn=collate_batch)
    
    clients_indices = []
    logger.log("start to allocate data")
    
    
    for i in range(num_shadow_model):
        # if i == 0:
        #     continue
        left = 50
        right = 5000
        initial_num = (right + left) // 2
        initial_num = 1000
        # initial_num = random.randint(2000,5000)
        # num_per_class = [int(elem * initial_num) for elem in shadow_distribution[i]]
        # cli_indices = allocate_data(class_samples, num_per_class=num_per_class)
        # clients_indices.append(cli_indices)
    
        original_param = torch.load(_PROJECT_DIR / "result" / "models" / args.dataset / f"global_model_{dataset_type}_0.pth", device)
        gradient_magnitude = -1
        
        num_per_class = [int(elem * initial_num) for elem in shadow_distribution[i]]
        cli_indices = allocate_data(class_samples, num_per_class)
        clients_indices.append(cli_indices)
        
        # while gradient_magnitude < gradient_magnitude_min or gradient_magnitude > gradient_magnitude_max:
        #     num_per_class = [int(elem * initial_num) for elem in shadow_distribution[i]]
            
        #     cli_indices = allocate_data(class_samples, num_per_class)
        #     train_loader = load_dataset(dataset, cli_indices, collate_batch)
        #     if args.add_dp:
        #         shadow_model = GradSampleModule(deepcopy(model))
        #     else:
        #         shadow_model = deepcopy(model)

        #     shadow_model = shadow_train(args, shadow_model, deepcopy(original_param), train_loader)


        #     gradient = get_gradient(shadow_model, original_param)
        #     gradient_magnitude = caculate_gradient_magnitude(gradient)
        #     logger.log("gradient_magnitude: {}".format(gradient_magnitude))
        #     if gradient_magnitude < gradient_magnitude_min:
        #         # initial_num += 300
        #         left = initial_num
        #         initial_num = (right + left) // 2                
        #         if initial_num > 20000:
        #             logger.log("max error")

        #             exit()

        #     elif gradient_magnitude > gradient_magnitude_max:
        #         # initial_num -= 300
        #         right = initial_num
        #         initial_num = (right - left) // 2
        #         if initial_num < 0: 
        #             logger.log("error")
        #             exit()
        #     else:
        #         clients_indices.append(cli_indices)
        #         print("client {} finished".format(i))
        #         break
    
            
    # shadow_distribution = []
    shadow_test_rel = []
    
    for i in range(num_shadow_model):
        distribution = shadow_distribution[i]
        tmp_data = {}
        tmp_data["distribution"] = distribution
        tmp_data["acc"] = []
        tmp_data["logit"] = []
        shadow_test_rel.append(tmp_data)

    
    for E in train_progress_bar:
        global_param = torch.load(_PROJECT_DIR / "result" / "models" / args.dataset / f"global_model_{dataset_type}_{E}.pth", device)
        logger.log("Epoch: {}".format(E))
        if args.dataset != 'agnews' and args.dataset != 'fer2013' and args.dataset != 'cifar10':
        # if args.dataset != 'agnews' and args.dataset != 'fer2013':
        # if args.dataset != 'agnews':

            results = []
            with mp.Pool(processes=5) as pool:
            # 准备任务参数
                for j in range(num_shadow_model):
                    train_loader = load_dataset(dataset, clients_indices[j], collate_batch)
                    params = (args, deepcopy(model), deepcopy(global_param), train_loader, test_dataLoader, num_class)
                    # params = (args, model, global_param, train_loader, test_dataLoader, num_class)            
                # 使用进程池并行执行任务
                    results.append(pool.apply_async(shadow_train_wrapper, (params,)))
                pool.close()  # 关闭进程池，不再接受新的进程
                pool.join()  # 主进程阻塞等待子进程的退出

            
                for j in range(num_shadow_model):
                    try:
                        res = results[j].get()  # 获取 shadow_train_wrapper 的返回值
                        # print(f"Result from shadow model {j}: {res}")

                        shadow_test_rel[j]["acc"].append(res["acc_of_class"])
                        shadow_test_rel[j]["logit"].append(res["logit"])
                        
                    except Exception as e:
                        print(f"Error retriesving result for shadow model {j}: {e}")
                        traceback.print_exc()
        else :
            
            for j in range(len(shadow_distribution)):
                train_loader = load_dataset(dataset, clients_indices[j], collate_batch)
                if args.add_dp:
                    model_copy = GradSampleModule(deepcopy(model))
                else :
                    model_copy = deepcopy(model)
                trained_model = shadow_train(args, model_copy, deepcopy(global_param), train_loader)
                  
                rel = model_test(args, trained_model, test_dataLoader, num_class=num_class)
                shadow_test_rel[j]["acc"].append(rel["acc_of_class"])
                shadow_test_rel[j]["logit"].append(rel["logit"])
                
                # formatted_output = ", ".join([f"{x:.4f}" for x in shadow_test_rel[j]['distribution']])
                
                # logger.log("distribution:")
                # logger.log(formatted_output)
                # logger.log(rel)



    with open(_PROJECT_DIR / "result" / "acc_data" / args.dataset / f"{dataset_type}_{num_shadow_model}_qianyi2.json", "w", encoding="utf-8") as f:
        json.dump(shadow_test_rel, f)
            
def shadow_train(args, model, model_param, data_Loader):

    with torch.no_grad():
        for (name, new_param), param in zip(model_param.items(), model.parameters()):
            param.data = deepcopy(new_param)
    
    local_lr = args.local_lr
    momentum = args.momentum
    weight_decay = args.weight_decay
    criterion = torch.nn.CrossEntropyLoss().to(device)
    if args.dataset == "agwnews" or args.dataset == "cifar10" or args.dataset == "fer2013":
        optimizer = Adam(
            trainable_params(model),
            local_lr,
            # self.arg s.momentum,
        )
    else:
        optimizer = SGD(
            trainable_params(model),
            local_lr,
            momentum,
            weight_decay,
        )
    
    model.train()
    for _ in range(args.local_epoch):
        if args.add_dp:
            for data, target in data_Loader:
                if args.dataset != "agnews":
                    data, target = data.to(device), target.to(device)
                
                model.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                clip_gradients(model, args.clip, 2)
                optimizer.step()
                add_noise(model, args.dp_mechanism, args.local_lr, args.clip, len(data_Loader.dataset.indices), args.noise_scale, args.device)
        else:
            for data, target in data_Loader:
                if args.dataset != "agnews":
                    data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
    # model.eval()
    # for data, target in test_dataLoader:
    #     if args.dataset != "agnews":
    #         data, target = data.to(device), target.to(device)
    #     output = model(data)
    #     pred = torch.argmax(output, -1)
          
    return model

def shadow_train_wrapper(packed_args):
    args, model, global_param, train_loader, test_loader, num_class = packed_args
    if args.add_dp:
        model = GradSampleModule(model)
    test_model = shadow_train(args, model, global_param, train_loader)
    return model_test(args, test_model, test_loader, num_class=num_class)


    

def allocate_data(class_sampels, num_per_class):
    data_indices = []
    for i in range(len(num_per_class)):
        if (num_per_class[i] > len(class_sampels[i])):
            caculator = int(num_per_class[i] / len(class_sampels[i]))+1
            indices = class_sampels[i] * caculator  # 这会生成一个包含重复元素的列表
            indices = indices[:num_per_class[i]]  # 截取到所需的长度
            random.shuffle(indices)
        else:
            indices = random.sample(class_sampels[i], num_per_class[i])
        data_indices.extend(indices)
    return data_indices

def get_gradient(model, original_param):
    delta = OrderedDict()
    for (name, p0), p1 in zip(
        original_param.items(), model.parameters()

    ):
        delta[name] = p0.to(device) - p1
    return delta

def caculate_gradient_magnitude(delta):
    grad = torch.cat([p.view(-1) for _, p in delta.items()])
    l2_norm = torch.norm(grad, p=2).item()
    return l2_norm

def model_test(args, test_model, testdata, num_class):

    # trainable_params_name, init_trainable_params = trainable_params(
    #     model, requires_name=True
    # )
    # global_params_dict: OrderedDict[str, torch.nn.Parameter] = OrderedDict(
    #     zip(trainable_params_name, deepcopy(init_trainable_params))
    # )

    # test_model = deepcopy(model)

    # test_model.load_state_dict(global_params_dict, strict=False)
    train_loss, test_loss = 0, 0
    train_correct, test_correct = 0, 0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    test_rel = {}

    class_correct = list(0. for i in range(num_class))
    class_total = list(0. for i in range(num_class))
    class_value = list(0. for i in range(num_class))

    test_model.eval()
    if len(testdata) > 0:
        for x, y in testdata:
            if args.dataset != "agnews":
                x, y = x.to(device), y.to(device)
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

        acc_of_class = torch.tensor(class_correct) / torch.tensor(class_total)
        acc_of_class = [round(elem.item(), 5) for elem in acc_of_class]
        # formatted_output = ", ".join([f"{x:.{4}f}" for x in acc_of_class])
        # print(formatted_output)
        acc_total = test_correct / len(testdata)
        test_rel["acc_of_class"] = acc_of_class
        test_rel["acc_total"] = acc_total
        test_rel["logit"] = class_value
    return test_rel

def load_dataset(dataset, partition, collate_batch):
    train_set = Subset(dataset, indices=partition)
    return DataLoader(train_set, batch_size=128, shuffle=True, collate_fn=collate_batch)

def dirichlet_split_noniid(n_classes, alpha, n_clients):
    '''
    按照参数为alpha的Dirichlet分布将样本索引集合划分为n_clients个子集
    '''
    
    # (K, N) 类别标签分布矩阵X，记录每个类别划分到每个client去的比例
    label_distribution = np.random.dirichlet([alpha]*n_clients, n_classes)

    clients_distribution = np.transpose(label_distribution)
    for cli_dis in clients_distribution:
        cli_dis /= np.sum(cli_dis)
    
    return clients_distribution.tolist()

def split_iid(n_classes: int, n_clients: int):
    '''
    将样本索引集合划分为n_clients个子集
    '''
    label_distribution = np.ones((n_clients, n_classes)) / n_classes
    return label_distribution.tolist()


def randomly_assign_classes(n_classes: int, n_clients: int, class_per_client: int):
    '''
    随机分配类别标签
    '''
    label_distribution = [[] for _ in range(n_clients)] 
    for i in range(n_clients):
        selected_classes = np.random.choice(range(n_classes), class_per_client, replace=False)
        label_distribution[i] = [random.uniform(0.25, 0.4) if j in selected_classes else 0  for j in range(n_classes)]
        label_distribution[i] = [elem / sum(label_distribution[i]) for elem in label_distribution[i]]
    return label_distribution
    

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
args = None


if __name__ == "__main__":
    args = parse_args()
    perform_attack()
    # dirichlet_split_noniid(10, 0.1, 300)
