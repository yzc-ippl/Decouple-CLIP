"""
Purpose: I2T training
Author: yzc
Date: 20240627
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
print(torch.cuda.device_count())
print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.current_device())
import copy
import warnings
import pandas as pd
import torch
from PIL import Image
from torch import nn, optim
import os
from torch.autograd import Variable
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
from torchvision.transforms import transforms
from tqdm import tqdm
import clip
import torch.nn.functional as F
from DeCLIP import Decouple_CLIP
warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
IMAGE_NET_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGE_NET_STD = [0.26862954, 0.26130258, 0.27577711]


normalize = transforms.Normalize(
            mean=IMAGE_NET_MEAN,
            std=IMAGE_NET_STD)
use_gpu = True


def my_collate(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return default_collate(batch)


class I2T_Dataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.image_information = pd.read_csv(csv_file, sep=',')
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.image_information)

    def __getitem__(self, idx):
        img_path = str(os.path.join(self.root_dir, (str(self.image_information.iloc[idx, 0]))))
        image = Image.open(img_path).convert('RGB')
        Semantic_text = self.image_information.iloc[idx, 1]
        Perceptual_text = self.image_information.iloc[idx, 2]

        if self.transform:
            image = self.transform(image)

        sample = {'image': image,
                  'Semantic': Semantic_text,
                  'Perceptual': Perceptual_text}

        return sample


def load_data():
    data_image_dir = os.path.join(r'./I2T/Image')
    data_train_label_dir = r"./DecoupleData_I2T.csv"

    transformed_dataset_train = I2T_Dataset(
        csv_file=data_train_label_dir,
        root_dir=data_image_dir,
        transform=transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.RandomCrop((224, 224)),
                transforms.ToTensor(),
                normalize,
            ]
        )
    )
    data_train = DataLoader(transformed_dataset_train, batch_size=512,
                            shuffle=True, num_workers=0, collate_fn=my_collate, drop_last=True)

    return data_train


def kl_loss(tensor1, tensor2):
    logp_x = F.log_softmax(tensor1, dim=-1)
    p_y = F.softmax(tensor2, dim=-1)
    kl_sum = F.kl_div(logp_x, p_y, reduction='mean')
    return kl_sum


def train_Decouple_CLIP():
    # parameter setting
    num_epochs = 200
    best_loss = float('inf')
    T = 0.07
    ratio = 1

    # model
    model = Decouple_CLIP()
    model.cuda()

    # optimizer
    optimizer = optim.AdamW(model.parameters(), lr=0.00001, weight_decay=5E-2)

    # data
    data_train = load_data()

    # train
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        model.train()

        loop = tqdm(enumerate(data_train), total=len(data_train), leave=True)

        for batch_idx, data in loop:
            images = data['image']
            Semantic_prompt = data['Semantic']
            Perceptual_prompt = data['Perceptual']

            batch_size = int(images.size()[0])
            images = Variable(images.float().cuda())
            Semantic_prompt = clip.tokenize(Semantic_prompt, truncate=True).cuda()
            Perceptual_prompt = clip.tokenize(Perceptual_prompt, truncate=True).cuda()

            optimizer.zero_grad()

            logits1_S, logits2_S, labels_S, logits1_P, logits2_P, labels_P = model(images, Semantic_prompt,
                                                                                               Perceptual_prompt,
                                                                                               batch_size, T)

            criterion1 = nn.CrossEntropyLoss().cuda()
            loss1 = criterion1(logits1_S, labels_S)
            loss2 = criterion1(logits2_S, labels_S)
            loss3 = criterion1(logits1_P, labels_P)
            loss4 = criterion1(logits2_P, labels_P)

            contrast_loss = loss1 / 2 + loss2 / 2 + loss3 / 2 + loss4 / 2

            loss = contrast_loss

            epoch_loss += loss.item()

            loss.backward()
            optimizer.step()

            loop.set_description(f'Epoch [{epoch + 1}/{num_epochs}]--train')
            loop.set_postfix(loss=loss.item())

        if best_loss > epoch_loss:
            best_loss = epoch_loss
            best_model = copy.deepcopy(model.cuda())
            torch.save(best_model.cuda(), '/home/ippl-9/DecouplingCLIP/Model/DeCLIP_20240724_RN50_FreezeImgEncoder_V1_OnlyContrast.pt')


if __name__ == '__main__':
    train_Decouple_CLIP()