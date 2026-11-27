import os, argparse
import pandas as pd
from tqdm import tqdm
import gc
import numpy as np
import torch
from torch.utils.data import DataLoader

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

from torch.utils.data import ConcatDataset, DataLoader
from model.net import *
from torchvision.transforms import functional as TF
import json
from torch.utils.data import Dataset, DataLoader
import copy

import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from mydataset import CXR14Dataset, CachedChestXDataset, MimicCXRDataset

import numpy as np
import torch
from torch.utils.data import DataLoader

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


def info_nce_inbatch_queue(q, k, queue=None, temperature=0.07):
    """
    q: (B, C)  student query (normalized or not)
    k: (B, C)  teacher key  (normalized or not)
    queue: (K, C) or None  (normalized or not)
    return: scalar loss
    """
    # normalize for cosine similarity
    q = F.normalize(q, dim=1)
    k = F.normalize(k, dim=1)

    B, C = q.shape

    # -------- in-batch logits: q @ k^T -> (B, B)
    logits_in = (q @ k.t()) / temperature

    # label: each q_i matches k_i
    labels = torch.arange(B, device=q.device, dtype=torch.long)

    # -------- queue logits: q @ queue^T -> (B, K)
    if queue is not None:
        queue = F.normalize(queue.detach(), dim=1)  # (K, C)
        logits_q = (q @ queue.t()) / temperature
        # concat: [in-batch (B), queue (K)]
        logits = torch.cat([logits_in, logits_q], dim=1)
    else:
        logits = logits_in

    loss = F.cross_entropy(logits, labels)
    return loss


# InfoNCE 对比损失函数
def info_nce_loss(q, k, queue, temperature=0.07):
    # q: (B, C), k: (B, C), queue: (K, C)
    l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)  # 正样本
    l_neg = torch.einsum('nc,kc->nk', [q, queue.clone().detach()])
    logits = torch.cat([l_pos, l_neg], dim=1) / temperature
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=q.device)
    return F.cross_entropy(logits, labels)


class ContrastiveModel(nn.Module):
    def __init__(self, base_encoder, embed_dim=1024, n_class_list=(15,14,14),
                 queue_size=8192, momentum=0.99):
        super().__init__()
        self.student = base_encoder
        self.teacher = copy.deepcopy(self.student)
        for p in self.teacher.parameters():
            p.requires_grad = False

        self.embed_dim = embed_dim
        self.student_proj = None
        self.teacher_proj = None



        self.n_class_list = n_class_list
        self.cls_heads = None
        #self.cls_heads = nn.ModuleList([nn.Linear(embed_dim, n_cls) for n_cls in n_class_list])

        for i in range(3):
            self.register_buffer(f'queue{i + 1}', F.normalize(torch.randn(queue_size, embed_dim), dim=1))
            self.register_buffer(f'queue_ptr{i + 1}', torch.zeros(1, dtype=torch.long))
        self.momentum = momentum

    def _init_cls_heads(self, in_dim, device):
        self.cls_heads = nn.ModuleList([
            nn.Linear(in_dim, n_cls).to(device) for n_cls in self.n_class_list
        ])

    def _init_proj(self, in_dim, device):
        self.student_proj = nn.Linear(in_dim, self.embed_dim).to(device)
        self.teacher_proj = nn.Linear(in_dim, self.embed_dim).to(device)
        self.teacher_proj.load_state_dict(self.student_proj.state_dict())
        for p in self.teacher_proj.parameters():
            p.requires_grad = False

    @staticmethod
    def pool_feat(feat):
        if feat.dim() == 3:  # [B,L,C] (Swin/Vit)
            return feat.mean(dim=1)
        if feat.dim() == 4:  # [B,C,H,W] (CNN)
            return feat.mean(dim=(2, 3))
        return feat

    @torch.no_grad()
    def update_teacher(self):
        for s, t in zip(self.student.parameters(), self.teacher.parameters()):
            t.data.mul_(self.momentum).add_(s.data, alpha=1. - self.momentum)
        if self.student_proj is not None:
            for s, t in zip(self.student_proj.parameters(), self.teacher_proj.parameters()):
                t.data.mul_(self.momentum).add_(s.data, alpha=1. - self.momentum)

    @torch.no_grad()
    def dequeue_and_enqueue(self, keys, domain: int):
        """
        domain: 1/2/3
        """
        assert domain in (1, 2, 3)
        keys = F.normalize(keys.detach(), dim=1)

        queue = getattr(self, f'queue{domain}')
        ptr   = getattr(self, f'queue_ptr{domain}')

        bsz = keys.size(0)
        p = int(ptr.item())
        end = p + bsz

        if end > queue.size(0):
            first = queue.size(0) - p
            queue[p:] = keys[:first]
            queue[:end - queue.size(0)] = keys[first:]
        else:
            queue[p:end] = keys

        ptr[0] = end % queue.size(0)



    def get_queue(self, domain: int):
        assert domain in (1, 2, 3)
        return getattr(self, f'queue{domain}')

    def forward(self, im_s, im_t):
        feat_s = self.student.encoder(im_s)
        pooled_s0 = self.pool_feat(feat_s)

        if self.student_proj is None:
            self._init_proj(pooled_s0.shape[-1], pooled_s0.device)

        if self.cls_heads is None:
            self._init_cls_heads(pooled_s0.shape[-1], pooled_s0.device)

        proj_s = self.student_proj(pooled_s0)
        emb_s = F.normalize(proj_s, dim=1)

        with torch.no_grad():
            feat_t = self.teacher.encoder(im_t)
            pooled_t0 = self.pool_feat(feat_t)
            proj_t = self.teacher_proj(pooled_t0)
            emb_t = F.normalize(proj_t, dim=1)

        return emb_s, emb_t, proj_s,pooled_s0

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='dataset', type=str)
    p.add_argument('--stage', default='normal', type=str)
    p.add_argument('--work_dir', default='/home/cmr/ASD/log/', type=str)
    p.add_argument('--data_list',  default='/home/cmr/ASD/xraylistV12.xlsx', type=str)   #xraylistV12
    p.add_argument('--data_list2', default='/home/cmr/ASD/prospV7.xlsx', type=str)
    p.add_argument('--data_list3', default='/home/cmr/ASD/outdata.xlsx', type=str)
    p.add_argument('--data_list4', default='/home/cmr/ASD/single.xlsx', type=str)
    p.add_argument('--ex_data_list', default='/home/cmr/ASD/exlist.xlsx', type=str)

    p.add_argument('--data_dir',   default='/home/cmr/ASD/dataset_pt', type=str)   #dataset_pt
    p.add_argument('--data_dir2',  default='/home/cmr/ASD/dataset_inter_pt', type=str)
    p.add_argument('--data_dir3',  default='/home/cmr/ASD/dataset_extra_pt', type=str)
    p.add_argument('--data_dir4',  default='/home/cmr/ASD/dataset_single_pt', type=str)
    p.add_argument('--model', default='swin_large', type=str)
    p.add_argument('--model_name', default='swin_large', type=str)
    p.add_argument('--optimizer', default='Adam', type=str)
    p.add_argument('--n_class1', default=2, type=int)
    p.add_argument('--n_class2', default=10, type=int)
    p.add_argument('--batch_size', default=64, type=int)
    p.add_argument('--total_epoch', default=500, type=int)
    p.add_argument('--dim', default=128, type=int)
    p.add_argument('--freeze', default=False, type=lambda x: str(x).lower()=='true')  # [CHG]
    p.add_argument('--image_size', default=768, type=int)
    p.add_argument('--patch_size', default=4, type=int)
    p.add_argument('--cutoff', default=True, type=lambda x: str(x).lower()=='true')   # [CHG]
    p.add_argument('--class_ids', default=None, type=str)
    p.add_argument('--random_seed', default=42, type=int)
    p.add_argument('--pretrain', default=True, type=lambda x: str(x).lower()=='true') # [CHG]
    p.add_argument('--opt_lr', default=1e-5, type=float)  # [CHG]
    p.add_argument('--amp', default=True, type=lambda x: str(x).lower()=='true')      # [CHG]
    return p.parse_args()

cfg = parse_args()

# 对比预训练阶段：只要 encoder
cfg.projector_features = None
cfg.use_mlp = False
cfg.seg_classes = 0
'''
def load_timm_pretrained_into_custom(model, timm_name, in_chans=3):
    timm_model = timm.create_model(timm_name, pretrained=True, num_classes=0, in_chans=3)
    sd = timm_model.state_dict()

    # 如果你输入是单通道：把 patch_embed 的 conv 权重 3->1
    if in_chans == 1 and "patch_embed.proj.weight" in sd and sd["patch_embed.proj.weight"].shape[1] == 3:
        w = sd["patch_embed.proj.weight"]          # [C,3,k,k]
        sd["patch_embed.proj.weight"] = w.mean(1, keepdim=True)  # -> [C,1,k,k]

    my_sd = model.state_dict()
    load_sd = {k:v for k,v in sd.items() if k in my_sd and my_sd[k].shape == v.shape}
    my_sd.update(load_sd)
    msg = model.load_state_dict(my_sd, strict=False)
    print("Loaded pretrained:", msg)
    return model
'''

import re

def resume_model(model, ckpt_path, device='cpu', strict=False):

    # 1. 安全加载
    checkpoint = torch.load(ckpt_path, map_location=device)

    # 2. 自动提取 state_dict (兼容不同框架保存的格式)
    if isinstance(checkpoint, dict):
        sd = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    else:
        sd = checkpoint

    # 3. 统一处理前缀 (去除 module. 或 teacher. 等)
    # 使用正则一次性处理，比嵌套循环快得多
    clean_sd = {}
    for k, v in sd.items():
        # 正则含义：去掉开头的 'module.' 或 'teacher.' 或 'module.teacher.'
        new_k = re.sub(r'^(module\.|teacher\.|module\.teacher\.)', '', k)
        clean_sd[new_k] = v

    # 4. 过滤形状不匹配的层
    model_sd = model.state_dict()
    final_sd = {}
    mismatch_keys = []

    for k, v in clean_sd.items():
        if k in model_sd:
            if v.shape == model_sd[k].shape:
                final_sd[k] = v
            else:
                mismatch_keys.append(f"{k} (ckpt:{tuple(v.shape)} != model:{tuple(model_sd[k].shape)})")
    #打印差异报告
    # mismatch_keys:
    if mismatch_keys:
        print(f"  [Shape Mismatch] 过滤了 {len(mismatch_keys)} 个层:")
        for msg in mismatch_keys[:5]:  # 只打前5个，避免刷屏
            print(f"  - {msg}")

    # 5. 加载
    msg = model.load_state_dict(final_sd, strict=strict)

    print(f" 加载完成 | 匹配项: {len(final_sd)} | 缺失项: {len(msg.missing_keys)}")
    return msg


def info_nce_global_queue(q, k, queues, temperature=0.07):
    """
    Cross-domain Contrastive Loss using multi-domain negative pooling.
    q, k: (B, C)
    queues: List[Tensor] each (K, C)
    """
    q = F.normalize(q, dim=1)
    k = F.normalize(k.detach(), dim=1)

    # Positive logits: (B, 1)
    l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)

    # Negative logits from all domain queues: (B, 3*K)
    all_neg = torch.cat([F.normalize(q_item.detach(), dim=1) for q_item in queues], dim=0)
    l_neg = torch.matmul(q, all_neg.t())

    # Combined logits for cross-entropy
    logits = torch.cat([l_pos, l_neg], dim=1) / temperature
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=q.device)

    return F.cross_entropy(logits, labels)

base = build_model(cfg, [15, 14, 14], key="state_dict")  # Swin 内部 heads 全是 Identity

resume_path = os.path.join(cfg.work_dir, f"best_weight/Best_contrastive_swin_large_model.pth")
# resume_path = os.path.join(cfg.work_dir, f"best_weight/Best_contrastive_swin_model.pth")
start_epoch = 0

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
resume_model(base, resume_path, device) if cfg.pretrain else 0

model = ContrastiveModel(base)
contrastive_transform = transforms.Compose([
    transforms.Lambda(lambda img: img.convert("RGB")),

    transforms.Resize(int(224 * 1.1)),
    transforms.RandomResizedCrop(
        224, scale=(0.7, 1.0), ratio=(0.9, 1.1)
    ),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(
        degrees=0, translate=(0.05, 0.05)
    ),

    transforms.RandomApply(
        [transforms.GaussianBlur(kernel_size=9)],
        p=0.3
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 14 类标签列（顺序固定）
LABEL_COLUMNS = [
    "Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
    "Emphysema","Fibrosis","Hernia","Infiltration","Mass","No Finding",
    "Nodule","Pleural_Thickening","Pneumonia","Pneumothorax"
]

dataset1 = CXR14Dataset(
    csv_path='/media/cmr/Data/constractdata2/output_multilabel.csv',
    pt_root='/media/cmr/Data/constractdata2/ptdata',  # 图像的根路径
    transform=contrastive_transform,
    max_samples=None)  #

dataset2 = CachedChestXDataset(
    json_path='/media/cmr/Data/constractdata/chexbert_labels/findings_fixed.json',
    pt_root='/media/cmr/Data/constractdata/cache_pt',  # 图像的根路径
    transform=contrastive_transform,
    max_items=None)  #

dataset3 = MimicCXRDataset(
    metadata_csv="/media/cmr/Data/mimicdata/mimic-cxr-jpg-2.1.0/mimic-cxr-2.0.0-metadata.csv",
    image_root="/media/cmr/Data/mimicdata/mimic-cxr-jpg-2.1.0/files/p10",
    chexpert_csv= "/media/cmr/Data/mimicdata/mimic-cxr-jpg-2.1.0/mimic-cxr-2.0.0-chexpert.csv",
    view_positions=('PA', 'AP'),
    transform=contrastive_transform,
    max_samples=None)
batch_size = 32
dataloader1 = DataLoader(dataset1, batch_size=batch_size, shuffle=True,
                         drop_last=True, num_workers=8, pin_memory=True, persistent_workers=True)
dataloader2 = DataLoader(dataset2, batch_size=batch_size, shuffle=True,
                         drop_last=True, num_workers=8, pin_memory=True, persistent_workers=True)
dataloader3 = DataLoader(dataset3, batch_size=batch_size, shuffle=True,
                         drop_last=True, num_workers=8, pin_memory=True, persistent_workers=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
best_loss = float('inf')  # 初始化最小 loss 为无穷大
model = model.to(device)
model.train()

# 先跑一小步初始化 student_proj/teacher_proj
im_q, im_k, _ = next(iter(dataloader1))
im_q, im_k = im_q.to(device), im_k.to(device)
_ = model(im_q, im_k)

optimizer = torch.optim.AdamW([
    {'params': model.student.parameters(), 'lr': 1e-4},
    {'params': model.student_proj.parameters(), 'lr': 1e-4},
    {'params': model.cls_heads.parameters(), 'lr': 0} # 初始设为0
], lr=1e-4)

best_pre, best_joint = float("inf"), float("inf")

model.teacher.eval()
if model.teacher_proj is not None:
    model.teacher_proj.eval()
it2 = iter(dataloader2)
it3 = iter(dataloader3)




#####################################

optimizer_step = 0
queue_warmup_steps = 40
warmup_epochs = 10


scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp)
accumulation_steps = 4
optimizer.zero_grad(set_to_none=True)

for epoch in range(200):
    if epoch == warmup_epochs:
        print(">> Switch to joint training: add BCE heads into optimizer")
        optimizer.param_groups[2]['lr'] = 1e-4  # 激活分类头
    # 建议每个 epoch 重新初始化迭代器
    it2 = iter(dataloader2)
    it3 = iter(dataloader3)
    total_loss = 0.0
    total_info_loss = 0.0
    total_ce_loss = 0.0
    num_batches = 0
    #for (im_q1, im_k1, y1), (im_q2, im_k2, y2) , (im_q3, im_k3, y3) in zip(dataloader1, dataloader2, dataloader3):
    for step, (im_q1, im_k1, y1) in enumerate(dataloader1):
        # 取域2/域3 batch
        try:
            im_q2, im_k2, y2 = next(it2)
        except StopIteration:
            it2 = iter(dataloader2)
            im_q2, im_k2, y2 = next(it2)
        try:
            im_q3, im_k3, y3 = next(it3)
        except StopIteration:
            it3 = iter(dataloader3)
            im_q3, im_k3, y3 = next(it3)

        im_q1, im_k1, y1 = im_q1.to(device), im_k1.to(device), y1.to(device).float()
        im_q2, im_k2, y2 = im_q2.to(device), im_k2.to(device), y2.to(device).float()
        im_q3, im_k3, y3 = im_q3.to(device), im_k3.to(device), y3.to(device).float()

        with torch.amp.autocast('cuda', enabled=cfg.amp):
            emb_s1, emb_t1, proj_s1, pooled_s1 = model(im_q1, im_k1)
            emb_s2, emb_t2, proj_s2, pooled_s2 = model(im_q2, im_k2)
            emb_s3, emb_t3, proj_s3, pooled_s3 = model(im_q3, im_k3)

            # BCE
            if epoch >= warmup_epochs:
                loss_ce1 = F.binary_cross_entropy_with_logits(model.cls_heads[0](pooled_s1), y1)
                loss_ce2 = F.binary_cross_entropy_with_logits(model.cls_heads[1](pooled_s2), y2)
                loss_ce3 = F.binary_cross_entropy_with_logits(model.cls_heads[2](pooled_s3), y3)
                loss_ce = loss_ce1 + loss_ce2 + loss_ce3
            else:
                loss_ce = torch.zeros((), device=device)


        # 3. 计算 InfoNCE
        if optimizer_step >= queue_warmup_steps:
            current_queues = [model.queue1, model.queue2, model.queue3]
            info_all = info_nce_global_queue(emb_s1, emb_t1, current_queues) + \
                       info_nce_global_queue(emb_s2, emb_t2, current_queues) + \
                       info_nce_global_queue(emb_s3, emb_t3, current_queues)
        else:
            info_all = info_nce_inbatch_queue(emb_s1, emb_t1, None) + \
                       info_nce_inbatch_queue(emb_s2, emb_t2, None) + \
                       info_nce_inbatch_queue(emb_s3, emb_t3, None)
        loss = (info_all + 0.1 * loss_ce) / accumulation_steps

        scaler.scale(loss).backward()
        should_step = ((step + 1) % accumulation_steps == 0) or ((step + 1) == len(dataloader1))
        if should_step:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                model.update_teacher()
                model.dequeue_and_enqueue(emb_t1, 1)
                model.dequeue_and_enqueue(emb_t2, 2)
                model.dequeue_and_enqueue(emb_t3, 3)
            optimizer_step += 1

        total_loss += loss.item() * accumulation_steps
        total_ce_loss += loss_ce.item()
        total_info_loss += info_all.item()
        num_batches += 1

    average_loss = total_loss / num_batches
    average_info_loss = total_info_loss / num_batches
    average_ce_loss = total_ce_loss / num_batches
    print(f'Average contrastive loss over epoch: {average_loss:.4f}')
    print(f'Average info loss over epoch: {average_info_loss:.4f}')
    #print(f'Average ce loss over epoch: {average_ce_loss:.4f}')


    stage = "pre" if epoch < warmup_epochs else "joint"
    cur_best = best_pre if stage == "pre" else best_joint
    if average_loss < cur_best:
        if stage == "pre":
            best_pre = average_loss
        else:
            best_joint = average_loss
        #save_path = f"/home/cmr/ASD/log/best_{stage}_{average_loss:.4f}.pth"
        #torch.save(model.state_dict(), save_path)
        #print(f"New best model saved: stage={stage}, loss={average_loss:.4f}, path={save_path}")

        full_model_path = f"/home/cmr/ASD/log/best_{stage}_{average_loss:.4f}_{epoch}.pth"
        torch.save(model.state_dict(), full_model_path)
        student_path = f"/home/cmr/ASD/log/best_{stage}_{average_loss:.4f}_student_{epoch}.pth"
        teacher_path = f"/home/cmr/ASD/log/best_{stage}_{average_loss:.4f}_teacher_{epoch}.pth"
        torch.save(model.student.state_dict(), student_path)
        torch.save(model.teacher.state_dict(), teacher_path)
        print(f"New best model saved: stage={stage}, loss={average_loss:.4f}")


def extract_encoder_features(model, dataloader, device, max_batches=200):
    model.eval()
    all_feats = []
    all_label_ids = []

    with torch.no_grad():
        for i, (im_q, im_k, labels) in enumerate(dataloader):
            if i >= max_batches: break

            im_q = im_q.to(device)
            # --- 修改位置 4：推理也使用混合精度节省显存 ---
            with torch.cuda.amp.autocast(enabled=True):
                feat = model.student.encoder(im_q)
                feat = model.pool_feat(feat)  # 使用类内的通用池化方法

            all_feats.append(feat.cpu().numpy())
            all_label_ids.append(labels.argmax(axis=1).numpy())

    return np.concatenate(all_feats), np.concatenate(all_label_ids)

def plot_tsne(features, labels_main, title="t-SNE of encoder features"):
    """
    features: (N, C)
    labels_main: (N,)  整数标签，用于上色
    """
    print("Features shape:", features.shape)

    # 先 PCA 到 50 维，降噪 + 加速 t-SNE
    print("Running PCA...")
    pca = PCA(n_components=50)
    X_pca = pca.fit_transform(features)

    print("Running t-SNE...")
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        init='pca',
        learning_rate='auto',
        n_iter=1000,
        verbose=1
    )
    X_tsne = tsne.fit_transform(X_pca)

    # 画图
    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(
        X_tsne[:, 0],
        X_tsne[:, 1],
        c=labels_main,
        s=5,
        cmap='tab20'
    )
    plt.title(title)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.colorbar(scatter, label="Main label index")
    plt.tight_layout()
    plt.show()


# 假设 model / dataset / device 已经定义好
# 最好重新建一个评估 dataloader（shuffle=False, 批量稍大一点）
eval_loader = DataLoader(
    dataset1,
    batch_size=16,
    shuffle=False,
    num_workers=4
)

# 抽一部分样本提取特征，比如 max_batches=100 -> 最多 1600 个点
feats, label_ids = extract_encoder_features(
    model=model,
    dataloader=eval_loader,
    device=device,
    max_batches=100
)

plot_tsne(feats, label_ids, title="t-SNE of Swin encoder features")

# CUDA_VISIBLE_DEVICES=3 python code/teacher_student.py