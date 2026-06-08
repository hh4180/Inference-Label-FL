from argparse import Namespace
import glob
import random
from typing import List

from matplotlib import pyplot as plt
import numpy
import torch
import numpy as np
import torchtext
import torchvision
import os
import pandas as pd
from keras import datasets

from path import Path
from PIL import Image
from torchtext.data import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from torchvision.transforms.functional import pil_to_tensor
from torch.utils.data import Dataset, DataLoader

from keras.datasets import imdb
from torchtext.datasets import AG_NEWS

import keras
import tensorflow as tf
import cv2

class BaseDataset(Dataset):
    def __init__(self) -> None:
        self.data: torch.Tensor = None
        self.targets: torch.Tensor = None
        self.transform = None
        self.target_transform = None
        self.classes: List = None

    def __getitem__(self, index):
        data, target = self.data[index], self.targets[index]
        if self.transform is not None:
            data = self.transform(data)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return data, target

    def __len__(self):
        return len(self.targets)


class FEMNIST(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None) -> None:
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        if not os.path.isfile(root / "data.npy") or not os.path.isfile(
            root / "targets.npy"
        ):
            raise RuntimeError(
                "run data/utils/run.py -d femnist for generating the data.npy and targets.npy first."
            )

        data = np.load(root / "data.npy")
        targets = np.load(root / "targets.npy")

        self.data = torch.from_numpy(data).float().reshape(-1, 1, 28, 28)
        self.targets = torch.from_numpy(targets).long()
        self.classes = list(range(62))
        self.transform = transform
        self.target_transform = target_transform


class Synthetic(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None) -> None:
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        if not os.path.isfile(root / "data.npy") or not os.path.isfile(
            root / "targets.npy"
        ):
            raise RuntimeError(
                "run data/utils/run.py -d femnist for generating the data.npy and targets.npy first."
            )

        data = np.load(root / "data.npy")
        targets = np.load(root / "targets.npy")

        self.data = torch.from_numpy(data).float()
        self.targets = torch.from_numpy(targets).long()
        self.classes = list(range(len(self.targets.unique())))
        self.transform = transform
        self.target_transform = target_transform


class CelebA(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None) -> None:
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        if not os.path.isfile(root / "data.npy") or not os.path.isfile(
            root / "targets.npy"
        ):
            raise RuntimeError(
                "run data/utils/run.py -d femnist for generating the data.npy and targets.npy first."
            )

        data = np.load(root / "data.npy")
        targets = np.load(root / "targets.npy")

        self.data = torch.from_numpy(data).permute([0, -1, 1, 2]).float()
        self.targets = torch.from_numpy(targets).long()
        self.transform = transform
        self.target_transform = target_transform
        self.classes = [0, 1]


class MedMNIST(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        self.data = (
            torch.Tensor(np.load(root / "raw" / "xdata.npy")).float().unsqueeze(1)
        )
        self.targets = (
            torch.Tensor(np.load(root / "raw" / "ydata.npy")).long().squeeze()
        )
        self.transform = transform
        self.target_transform = target_transform
        self.classes = list(range(11))


class COVID19(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        self.data = (
            torch.Tensor(np.load(root / "raw" / "xdata.npy"))
            .permute([0, -1, 1, 2])
            .float()
        )
        self.targets = (
            torch.Tensor(np.load(root / "raw" / "ydata.npy")).long().squeeze()
        )
        self.transform = transform
        self.target_transform = target_transform
        self.classes = [0, 1, 2, 3]


class USPS(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        train_part = torchvision.datasets.USPS(root / "raw", True, download=True)
        test_part = torchvision.datasets.USPS(root / "raw", False, download=True)
        train_data = torch.Tensor(train_part.data).float().unsqueeze(1)
        test_data = torch.Tensor(test_part.data).float().unsqueeze(1)
        train_targets = torch.Tensor(train_part.targets).long()
        test_targets = torch.Tensor(test_part.targets).long()

        self.data = torch.cat([train_data, test_data])
        self.targets = torch.cat([train_targets, test_targets])
        self.classes = list(range(10))
        self.transform = transform
        self.target_transform = target_transform


class SVHN(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        train_part = torchvision.datasets.SVHN(root / "raw", "train", download=True)
        test_part = torchvision.datasets.SVHN(root / "raw", "test", download=True)
        train_data = torch.Tensor(train_part.data).float()
        test_data = torch.Tensor(test_part.data).float()
        
        # RGB → Gray 
        weights = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1) 
        train_data = (train_data * weights).sum(dim=1, keepdim=True) 
        test_data = (test_data * weights).sum(dim=1, keepdim=True)
        
        train_data = torch.nn.functional.interpolate(train_data, size=(28, 28), mode="bilinear") 
        test_data = torch.nn.functional.interpolate(test_data, size=(28, 28), mode="bilinear")
        
        train_targets = torch.Tensor(train_part.labels).long()
        test_targets = torch.Tensor(test_part.labels).long()

        self.data = torch.cat([train_data, test_data])
        self.targets = torch.cat([train_targets, test_targets])
        self.classes = list(range(10))
        self.transform = transform
        self.target_transform = target_transform

class STL10(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()

        if not isinstance(root, Path):
            root = Path(root)

        train_part = torchvision.datasets.STL10(root, split="train", download=True)
        test_part = torchvision.datasets.STL10(root, split="test", download=True)

        # STL10 原始格式就是 (N, 3, 96, 96)，不需要 permute
        train_data = torch.tensor(train_part.data).float()
        test_data = torch.tensor(test_part.data).float()

        # Resize 到 CIFAR 的 32×32
        train_data = torch.nn.functional.interpolate(train_data, size=(32, 32), mode="bilinear")
        test_data = torch.nn.functional.interpolate(test_data, size=(32, 32), mode="bilinear")

        train_targets = torch.tensor(train_part.labels).long()
        test_targets = torch.tensor(test_part.labels).long()

        self.data = torch.cat([train_data, test_data])
        self.targets = torch.cat([train_targets, test_targets])
        self.classes = list(range(10))





class MNIST(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        train_part = torchvision.datasets.MNIST(
            root, True, transform, target_transform, download=True
        )
        test_part = torchvision.datasets.MNIST(root, False, transform, target_transform)
        train_data = torch.Tensor(train_part.data).float().unsqueeze(1)
        test_data = torch.Tensor(test_part.data).float().unsqueeze(1)
        train_targets = torch.Tensor(train_part.targets).long().squeeze()
        test_targets = torch.Tensor(test_part.targets).long().squeeze()

        self.data = torch.cat([train_data, test_data])
        self.targets = torch.cat([train_targets, test_targets])
        self.classes = train_part.classes
        self.transform = transform
        self.target_transform = target_transform


class FashionMNIST(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        train_part = torchvision.datasets.FashionMNIST(root, True, download=True)
        test_part = torchvision.datasets.FashionMNIST(root, False, download=True)
        train_data = torch.Tensor(train_part.data).float().unsqueeze(1)
        test_data = torch.Tensor(test_part.data).float().unsqueeze(1)
        train_targets = torch.Tensor(train_part.targets).long().squeeze()
        test_targets = torch.Tensor(test_part.targets).long().squeeze()
        self.data = torch.cat([train_data, test_data])
        self.targets = torch.cat([train_targets, test_targets])
        self.classes = train_part.classes
        self.transform = transform
        self.target_transform = target_transform


class EMNIST(BaseDataset):
    def __init__(self, root, args, transform=None, target_transform=None):
        super().__init__()
        split = None
        if isinstance(args, Namespace):
            split = args.emnist_split
        elif isinstance(args, dict):
            split = args["emnist_split"]
        train_part = torchvision.datasets.EMNIST(
            root, split=split, train=True, download=True
        )
        test_part = torchvision.datasets.EMNIST(
            root, split=split, train=False, download=True
        )
        train_data = torch.Tensor(train_part.data).float().unsqueeze(1)
        test_data = torch.Tensor(test_part.data).float().unsqueeze(1)
        train_targets = torch.Tensor(train_part.targets).long().squeeze()
        test_targets = torch.Tensor(test_part.targets).long().squeeze()
        self.data = torch.cat([train_data, test_data])
        self.targets = torch.cat([train_targets, test_targets])
        self.classes = train_part.classes
        self.transform = transform
        self.target_transform = target_transform


class CIFAR10(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        train_part = torchvision.datasets.CIFAR10(root, True, download=True)
        test_part = torchvision.datasets.CIFAR10(root, False, download=True)
        train_data = torch.Tensor(train_part.data).permute([0, -1, 1, 2]).float()
        test_data = torch.Tensor(test_part.data).permute([0, -1, 1, 2]).float()
        train_targets = torch.Tensor(train_part.targets).long().squeeze()
        test_targets = torch.Tensor(test_part.targets).long().squeeze()

        # train_data = train_part.data
        # test_data = test_part.data
        # train_targets = train_part.targets
        # test_targets = test_part.targets

        self.data = torch.cat([train_data, test_data])
        self.targets = torch.cat([train_targets, test_targets])
        self.classes = train_part.classes
        self.transform = transform
        self.target_transform = target_transform


class CIFAR100(BaseDataset):
    def __init__(self, root, args, transform=None, target_transform=None):
        super().__init__()
        train_part = torchvision.datasets.CIFAR100(root, True, download=True)
        test_part = torchvision.datasets.CIFAR100(root, False, download=True)
        train_data = torch.Tensor(train_part.data).permute([0, -1, 1, 2]).float()
        test_data = torch.Tensor(test_part.data).permute([0, -1, 1, 2]).float()
        train_targets = torch.Tensor(train_part.targets).long().squeeze()
        test_targets = torch.Tensor(test_part.targets).long().squeeze()
        self.data = torch.cat([train_data, test_data])
        self.targets = torch.cat([train_targets, test_targets])
        self.classes = train_part.classes
        self.transform = transform
        self.target_transform = target_transform
        super_class = None
        if isinstance(args, Namespace):
            super_class = 0
        elif isinstance(args, dict):
            super_class = args["super_class"]

        if super_class:
            # super_class: [sub_classes]
            CIFAR100_SUPER_CLASS = {
                0: ["beaver", "dolphin", "otter", "seal", "whale"],
                1: ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
                2: ["orchid", "poppy", "rose", "sunflower", "tulip"],
                3: ["bottle", "bowl", "can", "cup", "plate"],
                4: ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
                5: ["clock", "keyboard", "lamp", "telephone", "television"],
                6: ["bed", "chair", "couch", "table", "wardrobe"],
                7: ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
                8: ["bear", "leopard", "lion", "tiger", "wolf"],
                9: ["cloud", "forest", "mountain", "plain", "sea"],
                10: ["bridge", "castle", "house", "road", "skyscraper"],
                11: ["camel", "cattle", "chimpanzee", "elephant", "kangaroo"],
                12: ["fox", "porcupine", "possum", "raccoon", "skunk"],
                13: ["crab", "lobster", "snail", "spider", "worm"],
                14: ["baby", "boy", "girl", "man", "woman"],
                15: ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
                16: ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
                17: ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
                18: ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
                19: ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
            }
            mapping = {}
            for super_cls, sub_cls in CIFAR100_SUPER_CLASS.items():
                for cls in sub_cls:
                    mapping[cls] = super_cls
            new_targets = []
            for cls in self.targets:
                new_targets.append(mapping[self.classes[cls]])
            self.targets = torch.tensor(new_targets, dtype=torch.long)


class TinyImagenet(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        if not os.path.isdir(root / "raw"):
            raise RuntimeError(
                "Using `data/download/tiny_imagenet.sh` to download the dataset first."
            )
        self.classes = pd.read_table(
            root / "raw/wnids.txt", sep="\t", engine="python", header=None
        )[0].tolist()

        if not os.path.isfile(root / "data.pt") or not os.path.isfile(
            root / "targets.pt"
        ):
            mapping = dict(zip(self.classes, list(range(len(self.classes)))))
            data = []
            targets = []
            for cls in os.listdir(root / "raw" / "train"):
                for img_name in os.listdir(root / "raw" / "train" / cls / "images"):
                    img = pil_to_tensor(
                        Image.open(root / "raw" / "train" / cls / "images" / img_name)
                    ).float()
                    if img.shape[0] == 1:
                        img = torch.expand_copy(img, [3, 64, 64])
                    data.append(img)
                    targets.append(mapping[cls])

            table = pd.read_table(
                root / "raw/val/val_annotations.txt",
                sep="\t",
                engine="python",
                header=None,
            )
            test_classes = dict(zip(table[0].tolist(), table[1].tolist()))
            for img_name in os.listdir(root / "raw" / "val" / "images"):
                img = pil_to_tensor(
                    Image.open(root / "raw" / "val" / "images" / img_name)
                ).float()
                if img.shape[0] == 1:
                    img = torch.expand_copy(img, [3, 64, 64])
                data.append(img)
                targets.append(mapping[test_classes[img_name]])
            torch.save(torch.stack(data), root / "data.pt")
            torch.save(torch.tensor(targets, dtype=torch.long), root / "targets.pt")

        self.data = torch.load(root / "data.pt")
        self.targets = torch.load(root / "targets.pt")
        self.transform = transform
        self.target_transform = target_transform


class CINIC10(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        if not isinstance(root, Path):
            root = Path(root)
        if not os.path.isdir(root / "raw"):
            raise RuntimeError(
                "Using `data/download/tiny_imagenet.sh` to download the dataset first."
            )
        self.classes = [
            "airplane",
            "automobile",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ]
        if not os.path.isfile(root / "data.pt") or not os.path.isfile(
            root / "targets.pt"
        ):
            data = []
            targets = []
            mapping = dict(zip(self.classes, range(10)))
            for folder in ["test", "train", "valid"]:
                for cls in os.listdir(Path(root) / "raw" / folder):
                    for img_name in os.listdir(root / "raw" / folder / cls):
                        img = pil_to_tensor(
                            Image.open(root / "raw" / folder / cls / img_name)
                        ).float()
                        if img.shape[0] == 1:
                            img = torch.expand_copy(img, [3, 32, 32])
                        data.append(img)
                        targets.append(mapping[cls])
            torch.save(torch.stack(data), root / "data.pt")
            torch.save(torch.tensor(targets, dtype=torch.long), root / "targets.pt")

        self.data = torch.load(root / "data.pt")
        self.targets = torch.load(root / "targets.pt")
        self.transform = transform
        self.target_transform = target_transform

class IMDB(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        if not isinstance(root, Path):
            root = Path(root)
        if not os.path.isfile(root / "data.pt") or not os.path.isfile(
            root / "targets.pt"
        ):
            MAX_LEN = 150
            MAX_WORDS = 10000
            path = root + '/datasets/imdb.npz'  # 放置imdb.npz的目录。这里使用的是相对路径。

            (x_train, y_train), (x_test, y_test) = datasets.imdb.load_data(path=path, num_words=MAX_WORDS)
            x_train = tf.keras.preprocessing.sequence.pad_sequences(x_train, maxlen=MAX_LEN, padding="post",
                                                                    truncating="post")
            x_test = tf.keras.preprocessing.sequence.pad_sequences(x_test, maxlen=MAX_LEN, padding="post",
                                                                   truncating="post")

            self.data = np.concatenate((x_train, x_test))
            self.targets = np.concatenate((y_train, y_test))
            self.classes = [0, 1]
            self.transform = transform
            self.target_transform = target_transform

class AGnews(BaseDataset):

    def __init__(self, root, args=None, transform=None, target_transform=None):
        if not isinstance(root, Path):
            root = Path(root)
        if not os.path.isfile(root / "data.pt") or not os.path.isfile(
                root / "targets.pt"
        ):

            print(root)
            train_iter, test_iter = AG_NEWS(root=root, split=('train', 'test'))

            tokenizer = get_tokenizer("basic_english")

            def yield_tokens(data_iter):
                for _, text in data_iter:
                    yield tokenizer(text)

            vocab = build_vocab_from_iterator(yield_tokens(train_iter), specials=["<unk>"])
            vocab.set_default_index(vocab["<unk>"])

            vocab_size = len(vocab)

            text_pipeline = lambda x: vocab(tokenizer(x))
            label_pipeline = lambda x: int(x) - 1

            datas = []
            labels = []
            for y, x in train_iter:
                datas.append(torch.tensor(text_pipeline(x)))
                labels.append(torch.tensor(label_pipeline(y)))

            for y, x in test_iter:
                datas.append(torch.tensor(text_pipeline(x)))
                labels.append(torch.tensor(label_pipeline(y)))


            self.data = datas
            self.targets = labels
            self.classes = [0, 1, 2, 3]
            self.transform = transform
            self.target_transform = target_transform
            
class Fer2013(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        data = pd.read_csv(root + '/fer2013/fer2013.csv')
        
        x_data = [np.array(pixels.split(), dtype=np.uint8).reshape(48, 48) for pixels in data['pixels']]


        x_data = np.stack(x_data)
        x_data = torch.tensor(x_data)

        y_data = data['emotion'].apply(lambda x: int(x))
        y_data = torch.tensor(y_data)
        


        # train_data = train_part.data
        # test_data = test_part.data
        # train_targets = train_part.targets
        # test_targets = test_part.targets

        self.data = x_data
        self.targets = y_data
        self.classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.transform = transform
        self.target_transform = target_transform

class GTSRB(BaseDataset):
    def __init__(self, root, args=None, transform=None, target_transform=None):
        super().__init__()
        if not os.path.isfile(root / "data.pt") or not os.path.isfile(
            root / "targets.pt"
        ):
            # print(root)
            # Train_Path = Path.join(root, 'raw/Training/GTSRB/Final_Training/Images/*')
            # Test_Path = Path.join(root, 'raw/Testing/GTSRB/Final_Test/Images/*')

            
            # train_root = Path(root) / "raw/Training/GTSRB/Final_Training/Images"
            # test_root = Path(root) / "raw/Testing/GTSRB/Final_Test/Images"
            
            
            # # 2. 处理训练集
            # all_data, all_targets = [], []
            # TARGET_IMAGE_SIZE = (64, 64)
            # # 遍历所有类别文件夹 (00000, 00001, ...)
            # for class_dir in sorted(glob.glob(str(train_root / "*"))):
            #     class_id = int(Path(class_dir).name)  # 文件夹名即类别ID
                
            #     # 处理该类所有图像
            #     for img_path in glob.glob(str(Path(class_dir) / "*.ppm")):  # GTSRB使用ppm格式
            #         # 读取并转换图像
            #         img = Image.open(img_path).convert("RGB")
            #         img = img.resize(TARGET_IMAGE_SIZE, Image.BILINEAR)
            #         img_tensor = torch.tensor(np.array(img)).permute(2, 0, 1)  # HWC -> CHW
                    
            #         all_data.append(img_tensor)
            #         all_targets.append(class_id)
            
            # # 3. 处理测试集 (可选，根据需要决定是否包含)
            # for img_path in glob.glob(str(test_root / "*.ppm")):
            #     img = Image.open(img_path).convert("RGB")
            #     img = img.resize(TARGET_IMAGE_SIZE, Image.BILINEAR)
            #     img_tensor = torch.tensor(np.array(img)).permute(2, 0, 1)
                
            #     all_data.append(img_tensor)
            #     all_targets.append(-1)  # 测试集标签通常未知或用-1标记
            
            # # 4. 转换为张量并保存
            # data_tensor = torch.stack(all_data)  # [N, C, H, W]
            # targets_tensor = torch.tensor(all_targets, dtype=torch.long)  # [N]
            # torch.save(data_tensor, Path(root) / "data.pt")
            # torch.save(targets_tensor, Path(root) / "targets.pt")
            target_size = (48, 48)  # 目标图像大小
            train_root = root / "raw/Training/GTSRB/Final_Training/Images"
            test_root = root / "raw/Testing/GTSRB/Final_Test/Images"
            output_data = root / "data.pt"
            output_targets = root / "targets.pt"
            
            # 如果已存在处理好的文件则直接返回
            if output_data.exists() and output_targets.exists():
                print("预处理文件已存在，跳过处理")
                return
            
            # 存储所有数据
            all_data = []
            all_targets = []
            
            # ===== 1. 处理训练集 =====
            print("开始处理训练集...")
            for class_dir in sorted(glob.glob(str(train_root / "*"))):
                class_id = int(Path(class_dir).name)
                csv_path = Path(class_dir) / f"GT-{class_id:05d}.csv"
                
                # 检查元数据是否存在
                if not csv_path.exists():
                    print(f"警告: 缺少类别{class_id}的元数据文件，跳过")
                    continue
                
                # 读取类别元数据
                metadata = pd.read_csv(csv_path, delimiter=';')
                
                # 处理该类所有图像
                for _, row in metadata.iterrows():
                    img_path = Path(class_dir) / row['Filename']
                    
                    # 读取图像并裁剪ROI
                    with Image.open(img_path) as img:
                        img = img.convert("RGB")
                        roi = (row['Roi.X1'], row['Roi.Y1'], row['Roi.X2'], row['Roi.Y2'])
                        img = img.crop(roi)
                        img = img.resize(target_size, Image.BILINEAR)
                        
                        # 转换为张量 (HWC -> CHW)
                        img_array = np.array(img)/255
                        img_tensor = torch.tensor(img_array).permute(2, 0, 1).float()
                        
                        all_data.append(img_tensor)
                        all_targets.append(class_id)
            
            # ===== 2. 处理测试集 =====
            print("开始处理测试集...")
            test_csv = test_root / "GT-final_test.csv"
            
            if test_csv.exists():
                test_metadata = pd.read_csv(test_csv, delimiter=';')
                
                for _, row in test_metadata.iterrows():
                    img_path = test_root / row['Filename']
                    
                    with Image.open(img_path) as img:
                        img = img.convert("RGB")
                        roi = (row['Roi.X1'], row['Roi.Y1'], row['Roi.X2'], row['Roi.Y2'])
                        img = img.crop(roi)
                        img = img.resize(target_size, Image.BILINEAR)
                        
                        img_array = np.array(img)/255
                        img_tensor = torch.tensor(img_array).permute(2, 0, 1).float()
                        
                        all_data.append(img_tensor)
                        all_targets.append(-1)  # 测试集标签设为-1
            
            # ===== 3. 转换为张量并保存 =====
            print("转换并保存张量...")
            # 堆叠所有图像张量
            data_tensor = torch.stack(all_data)  # [N, C, H, W]
            
            # 创建标签张量
            targets_tensor = torch.tensor(all_targets, dtype=torch.long)
            torch.save(data_tensor, output_data)
            torch.save(targets_tensor, output_targets)
            
            
            
        

        self.data = torch.load(root / "data.pt")
        self.targets = torch.load(root / "targets.pt")
        self.classes = list(range(43))  # GTSRB有43个类别
        self.transform = transform
        self.target_transform = target_transform
        
        fig, axes = plt.subplots(3, 3, figsize=(10, 10))  # 改为明确指定行列数
    
        indices = random.sample(range(len(self.data)), 9)
        
        for i, ax in enumerate(axes.flat):  # 使用axes.flat更简洁
            idx = indices[i]
            
            # 1. 提取并转换图像格式
            img_tensor = self.data[idx]
            img_np = img_tensor.numpy()
            
            # 2. 转换为HWC格式 (PyTorch是CHW, Matplotlib需要HWC)
            img_hwc = np.transpose(img_np, (1, 2, 0))
            
            # 3. 检查并修正值范围
            if img_hwc.dtype == np.float32 and img_hwc.max() <= 1.0:
                # 如果是[0,1]范围的浮点数，转换为[0,255]的uint8
                img_hwc = (img_hwc * 255).astype(np.uint8)
            elif img_hwc.dtype in (np.float32, np.float64):
                # 其他浮点类型，标准化到[0,255]
                img_hwc = (img_hwc - img_hwc.min()) / (img_hwc.max() - img_hwc.min()) * 255
                img_hwc = img_hwc.astype(np.uint8)
            
            # 4. 显示图像
            ax.imshow(img_hwc)
            
            # 5. 显示标签信息
            label = self.targets[idx].item()
            title = f"Label: {label}"
            if label == -1:
                title += " (Test Sample)"
            ax.set_title(title)
            
            # 6. 移除坐标轴
            ax.axis('off')
        
        # 7. 添加顶部标题
        fig.suptitle("GTSRB Dataset Samples", fontsize=16)
        
        # 8. 调整布局和保存
        plt.tight_layout()
        save_path = Path(root) / "sample_images.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)



DATASETS = {
    "cifar10": CIFAR10,
    "cifar100": CIFAR100,
    "mnist": MNIST,
    "emnist": EMNIST,
    "fmnist": FashionMNIST,
    "femnist": FEMNIST,
    "medmnistS": MedMNIST,
    "medmnistC": MedMNIST,
    "medmnistA": MedMNIST,
    "covid19": COVID19,
    "celeba": CelebA,
    "synthetic": Synthetic,
    "svhn": SVHN,
    "usps": USPS,
    "tiny_imagenet": TinyImagenet,
    "cinic10": CINIC10,
    "imdb": IMDB,
    "agnews":AGnews,
    "fer2013":Fer2013,
    "gtsrb": GTSRB,
    "stl10": STL10,
}
