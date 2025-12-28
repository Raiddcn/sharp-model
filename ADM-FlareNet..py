import os, argparse, random, re
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
from sklearn.metrics import f1_score, classification_report, recall_score
import warnings
import math
import pickle
from collections import defaultdict, deque
import joblib

warnings.filterwarnings('ignore')


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
def parse_filename(fn, verbose=False):
    m = re.search(r"sharp_720s\.(\d+)", fn)
    sample_id = m.group(1) if m else None
    m2 = re.search(r"(\d{8}_\d{6})", fn)
    timestamp = None
    if m2:
        ts = m2.group(1)
        try:
            timestamp = datetime.strptime(ts, "%Y%m%d_%H%M%S")
        except Exception:
            timestamp = None
    return sample_id, timestamp


def load_txt_data(file_path):
    """
    从文本文件加载数据，格式为：
    filename feat1 feat2 ... feat10 label
    """
    print(f"正在加载文本数据: {file_path}")
    data = []
    with open(file_path, 'r') as f:
        for line_num, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 12:  # 文件名 + 10个特征 + 标签 = 12个部分
                print(f"警告: 第 {line_num + 1} 行格式不正确，跳过")
                continue
            filename = parts[0]
            features = parts[1:11]
            label = parts[11]
            data.append([filename] + features + [label])

    # 创建DataFrame
    columns = ['filename', 'feat1', 'feat2', 'feat3', 'feat4', 'feat5',
               'feat6', 'feat7', 'feat8', 'feat9', 'feat10', 'label']
    df = pd.DataFrame(data, columns=columns)
    print(f"原始数据加载完成，共 {len(df)} 行")

    # 解析文件名获取sample_id和timestamp
    df['sample_id'], df['timestamp'] = zip(*df['filename'].apply(lambda x: parse_filename(x, verbose=False)))

    # 将特征和标签转换为数值类型
    feature_cols = ['feat1', 'feat2', 'feat3', 'feat4', 'feat5',
                    'feat6', 'feat7', 'feat8', 'feat9', 'feat10']
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['label'] = pd.to_numeric(df['label'], errors='coerce')

    # 删除无效行
    original_count = len(df)
    df = df.dropna(subset=feature_cols + ['label', 'timestamp']).reset_index(drop=True)
    return df, feature_cols


# ==========================================================
# 梯度反转层
# ==========================================================

class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


# ==========================================================
# 数据集定义
# ==========================================================

class SequenceDataset(Dataset):
    def __init__(self, df, feature_cols, max_len=None, domain_ids=None):
        self.feature_cols = feature_cols

        grouped = df.groupby('sample_id')
        self.groups = []
        for sid, g in grouped:
            g = g.sort_values('timestamp')
            feats = g[feature_cols].values.astype(np.float32)
            labels = g['label'].astype(int).values.astype(np.int64)
            self.groups.append({
                'sample_id': sid,
                'feats': feats,
                'labels': labels,
                'group_label': int(labels.sum() > 0)  # 添加组级标签
            })

        self.max_len = max_len or max(len(g['feats']) for g in self.groups)
        self.domain_ids = domain_ids if domain_ids is not None else np.zeros(len(self.groups), dtype=int)

    def __len__(self): return len(self.groups)

    def __getitem__(self, idx):
        g = self.groups[idx]
        seq = np.zeros((self.max_len, len(self.feature_cols)), np.float32)
        mask = np.zeros((self.max_len,), np.float32)
        labels = np.zeros((self.max_len,), np.int64)

        T = len(g['feats'])
        seq[:T] = g['feats']
        mask[:T] = 1.0
        labels[:T] = g['labels']

        return {
            'seq': torch.from_numpy(seq),
            'mask': torch.from_numpy(mask),
            'labels': torch.from_numpy(labels),
            'group_label': torch.tensor(g['group_label'], dtype=torch.float32),
            'domain_id': torch.tensor(self.domain_ids[idx], dtype=torch.long)
        }


def collate_fn(batch):
    return {
        'seq': torch.stack([b['seq'] for b in batch]),
        'mask': torch.stack([b['mask'] for b in batch]),
        'labels': torch.stack([b['labels'] for b in batch]),
        'group_label': torch.stack([b['group_label'] for b in batch]),
        'domain_id': torch.stack([b['domain_id'] for b in batch]),
    }


# ==========================================================
# 损失函数定义
# ==========================================================

class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""

    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction='none')
        pt = torch.exp(-BCE_loss)  # 防止数值不稳定
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class WeightedBCE(nn.Module):
    """加权BCE损失，用于处理类别不平衡"""

    def __init__(self, pos_weight=2.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        # 为正样本设置更高权重
        weights = torch.ones_like(targets)
        weights[targets == 1] = self.pos_weight
        return F.binary_cross_entropy_with_logits(logits, targets.float(), weight=weights)


# 损失函数工厂
def get_loss_function(loss_type, **kwargs):
    """根据类型获取损失函数"""
    if loss_type == 'bce':
        return nn.BCEWithLogitsLoss()
    elif loss_type == 'focal':
        return FocalLoss(alpha=kwargs.get('focal_alpha', 0.75),
                         gamma=kwargs.get('focal_gamma', 2.0))
    elif loss_type == 'weighted_bce':
        return WeightedBCE(pos_weight=kwargs.get('pos_weight', 2.0))
    else:
        print(f"警告: 未知的损失函数类型 {loss_type}，使用默认BCE")
        return nn.BCEWithLogitsLoss()


# ==========================================================
# DANN动态lambda计算
# ==========================================================

def dann_lambda(p, gamma=10.0):
    """
    DANN经典动态lambda计算
    λ(p) = 2 / (1 + exp(-γ·p)) - 1
    其中p∈[0,1]为训练进度，γ控制增长速度
    """
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0


# ==========================================================
# 模型
# ======================================================

class AttentionPooling(nn.Module):
    """注意力池化层"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, H, mask=None):
        # H: [B, L, D]
        attn_weights = self.attention(H)  # [B, L, 1]

        if mask is not None:
            # 将mask扩展到和attn_weights相同的维度
            mask = mask.unsqueeze(-1)  # [B, L, 1]
            attn_weights = attn_weights * mask
            # 重新归一化
            attn_weights = attn_weights / (attn_weights.sum(dim=1, keepdim=True) + 1e-8)

        pooled = (H * attn_weights).sum(dim=1)  # [B, D]
        return pooled, attn_weights.squeeze(-1)


class GRUIntegratedModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, num_domains=3):
        super().__init__()
        print(f"初始化GRUIntegratedModel: input_dim={input_dim}, hidden_dim={hidden_dim}, num_layers={num_layers}")

        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.1)

        # 注意力池化
        self.attention_pooling = AttentionPooling(hidden_dim)

        # 组级输出头
        self.group_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )

        # 实例级输出头
        self.instance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Domain分类器
        self.domain_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_domains)
        )

        # 同方差不确定性参数 - 用于自动学习Group/Inst任务权重
        # 初始化为0，对应初始权重为1 (exp(0)=1)
        self.log_var_group = nn.Parameter(torch.zeros(1))
        self.log_var_inst = nn.Parameter(torch.zeros(1))

        # 打印参数数量
        total_params = sum(p.numel() for p in self.parameters())
        print(f"模型总参数数量: {total_params:,}")

    def forward(self, seq, mask=None, lambda_da=1.0):
        H, _ = self.gru(seq)  # [B, L, H]

        # 注意力池化获取组级表示
        pooled, attn_weights = self.attention_pooling(H, mask)  # [B, H], [B, L]

        # Domain分类（带梯度反转）
        domain_features = GradientReversalLayer.apply(pooled, lambda_da)
        domain_logits = self.domain_classifier(domain_features)  # [B, num_domains]

        return {
            'H': H,
            'pooled': pooled,
            'attn_weights': attn_weights,
            'group_logit': self.group_head(pooled).squeeze(-1),  # 组级输出
            'inst_logits': self.instance_head(H).squeeze(-1),  # 实例级输出
            'domain_logits': domain_logits,  # Domain分类输出
            'log_var_group': self.log_var_group,
            'log_var_inst': self.log_var_inst
        }


# ==========================================================
# 在线推理器：缓存GRU hidden + 前缀重算注意力池化
# ==========================================================

class OnlinePredictor:
    """
    在线推理
    """

    def __init__(self, model, scaler, device="cpu",
                 group_threshold=0.5, instance_threshold=0.5,
                 reset_gap_hours=48, max_prefix_len=None, use_soft_gate=True):
        self.model = model.to(device).eval()
        self.scaler = scaler
        self.device = torch.device(device)
        self.group_threshold = group_threshold
        self.instance_threshold = instance_threshold
        self.reset_gap = timedelta(hours=reset_gap_hours)
        self.max_prefix_len = max_prefix_len
        self.use_soft_gate = use_soft_gate  # 是否做 instance_prob * group_prob

        # 缓存状态
        self.h_cache = {}  # sample_id -> hidden: [num_layers,1,H]
        self.H_cache = defaultdict(deque)  # sample_id -> deque of [H] vectors
        self.t_cache = {}  # sample_id -> last timestamp

    def _reset_state(self, sample_id):
        """重置指定sample_id的缓存状态"""
        if sample_id in self.h_cache:
            del self.h_cache[sample_id]
        if sample_id in self.t_cache:
            del self.t_cache[sample_id]
        if sample_id in self.H_cache:
            self.H_cache[sample_id].clear()

    @torch.no_grad()
    def predict_one(self, sample_id, feat10, timestamp=None):
        """
        输入：单个时间点的 10维特征（未标准化）
        输出：实例级 label + 一些中间概率
        """
        # --------- 1) 状态重置判定：首次/超时 ---------
        if (sample_id not in self.h_cache) or (
                timestamp is not None and sample_id in self.t_cache and
                (timestamp - self.t_cache[sample_id]) > self.reset_gap
        ):
            self._reset_state(sample_id)

        # --------- 2) 标准化 ---------
        x = self.scaler.transform([feat10]).astype(np.float32)  # [1,10]
        x_t = torch.from_numpy(x).to(self.device).unsqueeze(0)  # [1,1,10]

        # --------- 3) 单步 GRU：用缓存 hidden 推一步 ---------
        if sample_id in self.h_cache:
            h0 = self.h_cache[sample_id]
        else:
            # 初始化hidden state
            h0 = torch.zeros(self.model.gru.num_layers, 1,
                             self.model.gru.hidden_size, device=self.device)

        out_t, h1 = self.model.gru(x_t, h0)  # out_t: [1,1,H]
        self.h_cache[sample_id] = h1.detach()

        # 缓存本步的 H_t（去掉 batch/seq 维，变成 [H]）
        H_vec = out_t.squeeze(0).squeeze(0)  # [H]
        self.H_cache[sample_id].append(H_vec.detach().cpu())  # 存CPU省显存

        # 限制前缀长度（滑动窗口）
        if self.max_prefix_len is not None:
            while len(self.H_cache[sample_id]) > self.max_prefix_len:
                self.H_cache[sample_id].popleft()

        if timestamp is not None:
            self.t_cache[sample_id] = timestamp

        # --------- 4) 前缀重算注意力池化 ---------
        # 组装 H_prefix: [1, k, H]
        if len(self.H_cache[sample_id]) == 0:
            # 如果缓存为空，用当前向量作为前缀
            H_prefix = H_vec.unsqueeze(0).unsqueeze(0).to(self.device)
        else:
            H_prefix = torch.stack(list(self.H_cache[sample_id]),
                                   dim=0).to(self.device).unsqueeze(0)

        mask = torch.ones((1, H_prefix.shape[1]), device=self.device)
        pooled, attn_w = self.model.attention_pooling(H_prefix, mask)  # 复用AttentionPooling

        group_logit = self.model.group_head(pooled).squeeze(-1)  # [1]
        group_prob = torch.sigmoid(group_logit).item()
        group_pred = int(group_prob > self.group_threshold)

        # --------- 5) 本步实例预测 ---------
        inst_logit_t = self.model.instance_head(out_t).squeeze()  # 标量
        inst_prob = torch.sigmoid(inst_logit_t).item()

        if self.use_soft_gate:
            final_prob = inst_prob * group_prob
        else:
            final_prob = inst_prob

        inst_pred = int(final_prob > self.instance_threshold)

        return {
            "instance_label": inst_pred,
            "final_prob": final_prob,
            "inst_prob": inst_prob,
            "group_prob": group_prob,
            "group_label": group_pred,
            "attn_weights": attn_w.squeeze(0).detach().cpu().numpy()  # 前缀各步权重
        }


# ==========================================================
# 数据划分函数（简化的时间域划分）
# ==========================================================

def split_data_by_domains(df):

    print("开始按时间域划分数据集...")

    # 转换为日期格式
    df['date'] = pd.to_datetime(df['timestamp'])

    # 定义时间范围
    domain1_start = pd.to_datetime('2010-05-01')
    domain1_end = pd.to_datetime('2011-12-31')
    domain2_start = pd.to_datetime('2012-01-01')
    domain2_end = pd.to_datetime('2013-12-31')
    domain3_start = pd.to_datetime('2014-01-01')
    val_start = pd.to_datetime('2015-01-01')
    val_end = pd.to_datetime('2015-12-31')
    test_start = pd.to_datetime('2016-01-01')
    test_end = pd.to_datetime('2019-01-31')
    # 划分训练域
    domain1_df = df[(df['date'] >= domain1_start) & (df['date'] <= domain1_end)]
    domain2_df = df[(df['date'] >= domain2_start) & (df['date'] <= domain2_end)]
    domain3_train_df = df[(df['date'] >= domain3_start) & (df['date'] < val_start)]
    # 验证集
    val_df = df[(df['date'] >= val_start) & (df['date'] <= val_end)]
    # 测试集
    test_df = df[(df['date'] >= test_start) & (df['date'] <= test_end)]
    # 合并训练域并添加domain_id
    domain1_df['domain_id'] = 0
    domain2_df['domain_id'] = 1
    domain3_train_df['domain_id'] = 2
    train_df = pd.concat([domain1_df, domain2_df, domain3_train_df], ignore_index=True)
    # 验证集和测试集分配特殊domain_id
    val_df['domain_id'] = -1
    test_df['domain_id'] = -1
    return train_df, val_df, test_df


# ==========================================================
# 评估函数 - 多任务联级判断模式（使用软门控）
# ==========================================================

def evaluate_model_multitask(model, device, loader, group_threshold=0.5, instance_threshold=0.5):
    model.eval()
    all_instance_preds = []
    all_instance_labels = []
    all_group_preds = []
    all_group_labels = []
    with torch.no_grad():
        for batch in loader:
            seq = batch['seq'].to(device)
            mask = batch['mask'].to(device)
            labels = batch['labels'].to(device)
            group_labels = batch['group_label'].to(device)
            out = model(seq, mask, lambda_da=0.0)  # 评估时关闭domain adversarial
            # 组级预测
            group_probs = torch.sigmoid(out['group_logit'])  # [B]
            group_preds = group_probs > group_threshold
            # 实例级预测 - 使用软门控
            instance_probs = torch.sigmoid(out['inst_logits'])  # [B, L]
            # 软门控：实例概率乘以对应组的概率
            instance_probs = instance_probs * group_probs.unsqueeze(1)
            # 应用阈值得到二值实例级预测
            instance_preds_binary = (instance_probs > instance_threshold).float()
            # 只考虑有效位置（mask=1）
            batch_size, seq_len = mask.shape
            for i in range(batch_size):
                valid_indices = mask[i].bool()
                all_instance_preds.extend(instance_preds_binary[i][valid_indices].cpu().numpy())
                all_instance_labels.extend(labels[i][valid_indices].cpu().numpy())
                all_group_preds.append(group_preds[i].cpu().numpy())
                all_group_labels.append(group_labels[i].cpu().numpy())
    # 计算实例级F1分数
    instance_f1 = f1_score(all_instance_labels, all_instance_preds, average='binary')
    # 计算组级F1分数和召回率
    group_f1 = f1_score(all_group_labels, all_group_preds, average='binary')
    group_recall = recall_score(all_group_labels, all_group_preds, average='binary')
    return instance_f1, group_f1, group_recall, all_instance_preds, all_instance_labels, all_group_preds, all_group_labels


# ==========================================================
# 阈值调优函数
# ==========================================================

def tune_thresholds_on_val(model, device, val_loader, args):
    """
    在验证集上自动调优组级和实例级阈值
    按照硬约束和评分规则选择最佳阈值
    """
    print("在验证集上自动调优阈值...")
    # 收集所有预测概率和真实标签
    model.eval()
    all_group_probs = []
    all_instance_probs = []
    all_group_labels = []
    all_instance_labels = []
    all_masks = []
    with torch.no_grad():
        for batch in val_loader:
            seq = batch['seq'].to(device)
            mask = batch['mask'].to(device)
            labels = batch['labels'].to(device)
            group_labels = batch['group_label'].to(device)
            out = model(seq, mask, lambda_da=0.0)
            # 组级概率
            group_probs = torch.sigmoid(out['group_logit']).cpu().numpy()
            all_group_probs.extend(group_probs)
            all_group_labels.extend(group_labels.cpu().numpy())
            # 实例级概率（软门控前）
            instance_probs_raw = torch.sigmoid(out['inst_logits']).cpu().numpy()
            batch_size, seq_len = instance_probs_raw.shape
            for i in range(batch_size):
                valid_mask = mask[i].bool().cpu().numpy()
                # 保存原始实例概率（软门控前）
                all_instance_probs.append(instance_probs_raw[i][valid_mask])
                all_instance_labels.append(labels[i][valid_mask].cpu().numpy())
                all_masks.append(valid_mask)
    # 网格搜索最佳阈值
    best_inst_f1 = 0.0
    best_group_recall = 0.0
    best_score = -1.0
    best_t_group = 0.5
    best_t_inst = 0.5
    EPS = 1e-4
    # 阈值搜索范围
    t_group_values = np.arange(0.01, 1.0, args.th_step)
    t_inst_values = np.arange(0.01, 1.0, args.th_step)
    for t_group in t_group_values:
        # 组级预测
        group_preds = (np.array(all_group_probs) > t_group).astype(int)
        group_recall = recall_score(all_group_labels, group_preds, average='binary')
        # 硬约束：组级召回必须达标
        if group_recall < args.group_recall_target:
            continue
        for t_inst in t_inst_values:
            # 实例级预测（应用软门控）
            instance_preds_all = []
            instance_labels_all = []
            for i in range(len(all_group_probs)):
                group_prob = all_group_probs[i]
                instance_probs = all_instance_probs[i] * group_prob  # 软门控
                instance_preds = (instance_probs > t_inst).astype(int)
                instance_preds_all.extend(instance_preds)
                instance_labels_all.extend(all_instance_labels[i])
            if len(instance_labels_all) == 0:
                continue
            # 计算实例级F1
            inst_f1 = f1_score(instance_labels_all, instance_preds_all, average='binary')
            # 计算评分
            score = inst_f1 + args.score_alpha * group_recall
            # 选择最佳阈值对
            if (inst_f1 > best_inst_f1 + EPS) or \
                    (abs(inst_f1 - best_inst_f1) <= EPS and score > best_score):
                best_inst_f1 = inst_f1
                best_group_recall = group_recall
                best_score = score
                best_t_group = t_group
                best_t_inst = t_inst
    print(f"最佳阈值: 组级={best_t_group:.3f}, 实例级={best_t_inst:.3f}")
    print(f"对应指标: 实例F1={best_inst_f1:.4f}, 组级召回={best_group_recall:.4f}, 评分={best_score:.4f}")
    return best_t_group, best_t_inst, best_inst_f1, best_group_recall, best_score
# ==========================================================
# 训练函数（集成动态lambda和同方差不确定性）
# ==========================================================
def train_epoch(model, device, loader, optimizer, args, group_loss_fn, inst_loss_fn, epoch):
    model.train()
    total_loss = 0
    total_group_loss = 0
    total_inst_loss = 0
    total_domain_loss = 0
    for batch_idx, batch in enumerate(loader):
        # 计算当前训练进度p (0~1)
        p = (epoch + batch_idx / len(loader)) / args.epochs
        # 动态计算lambda_da（DANN经典公式）
        lambda_da = dann_lambda(p, args.grl_gamma)
        seq = batch['seq'].to(device)
        mask = batch['mask'].to(device)
        labels = batch['labels'].to(device)
        group_labels = batch['group_label'].to(device)
        domain_ids = batch['domain_id'].to(device)
        # 前向传播（带动态domain adversarial）
        out = model(seq, mask, lambda_da=lambda_da)
        # 组级损失
        L_group = group_loss_fn(out['group_logit'], group_labels)
        # 实例级损失 - 所有时间点都参与，正实例有更高权重
        # 重塑logits和labels以匹配mask
        B, L = out['inst_logits'].shape
        logits_flat = out['inst_logits'].view(-1)
        labels_flat = labels.view(-1)
        mask_flat = mask.view(-1)
        # 只计算masked位置的损失
        if mask_flat.sum() > 0:
            valid_logits = logits_flat[mask_flat.bool()]
            valid_labels = labels_flat[mask_flat.bool()]
            L_inst = inst_loss_fn(valid_logits, valid_labels)
        else:
            L_inst = torch.tensor(0.0, device=device)
        # Domain分类损失（只对训练域计算）
        domain_mask = domain_ids >= 0  # 只对训练域计算domain loss
        if domain_mask.sum() > 0:
            L_domain = F.cross_entropy(out['domain_logits'][domain_mask], domain_ids[domain_mask])
        else:
            L_domain = torch.tensor(0.0, device=device)
        # 使用同方差不确定性自动学习Group/Inst权重 (Kendall & Gal方法)
        # 损失 = exp(-log_var) * task_loss + log_var
        w_group = torch.exp(-out['log_var_group'])
        w_inst = torch.exp(-out['log_var_inst'])
        # 总损失（Domain损失使用固定权重）
        loss = (w_group * L_group + out['log_var_group'] +
                w_inst * L_inst + out['log_var_inst'] +
                L_domain * args.domain_loss_w)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # 累加各损失分量（用于监控）
        batch_size = seq.size(0)
        total_loss += loss.item() * batch_size
        total_group_loss += L_group.item() * batch_size
        total_inst_loss += L_inst.item() * batch_size
        total_domain_loss += L_domain.item() * args.domain_loss_w * batch_size
        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx}/{len(loader)}, Loss: {loss.item():.4f}")
            print(f"    进度p: {p:.3f}, lambda_da: {lambda_da:.3f}")
            print(f"    同方差权重 - Group: {w_group.item():.3f}(log_var: {out['log_var_group'].item():.3f}), "
                  f"Inst: {w_inst.item():.3f}(log_var: {out['log_var_inst'].item():.3f})")
            print(
                f"    有效实例数: {mask_flat.sum().item()}, 正实例数: {valid_labels.sum().item() if mask_flat.sum() > 0 else 0}")
            if domain_mask.sum() > 0:
                print(f"    Domain损失: {L_domain.item():.4f}")
    avg_loss = total_loss / len(loader.dataset)
    avg_group_loss = total_group_loss / len(loader.dataset)
    avg_inst_loss = total_inst_loss / len(loader.dataset)
    avg_domain_loss = total_domain_loss / len(loader.dataset)
    print(f"  各损失分量 - Group: {avg_group_loss:.4f}, Inst: {avg_inst_loss:.4f}, Domain: {avg_domain_loss:.4f}")
    return avg_loss
# ==========================================================
# 在线推理测试函数
# ==========================================================
def test_online_predictor():
    """测试在线推理器的功能"""
    print("\n" + "=" * 60)
    print("测试在线推理器")
    print("=" * 60)
    # 加载模型和scaler
    model_path = "./out/best_model.pth"
    scaler_path = "./out/scaler.pkl"
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return
    if not os.path.exists(scaler_path):
        print(f"Scaler文件不存在: {scaler_path}")
        return
    # 加载模型
    model = GRUIntegratedModel(10, hidden_dim=128, num_layers=2, num_domains=3)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    # 加载scaler
    scaler = joblib.load(scaler_path)
    # 创建在线推理器
    predictor = OnlinePredictor(
        model, scaler, device="cpu",
        group_threshold=0.5, instance_threshold=0.5,
        reset_gap_hours=48, max_prefix_len=64,
        use_soft_gate=True
    )
# ==========================================================
# 主流程
# ==========================================================

def main(args):
    for arg in vars(args):
        print(f"  {arg}: {getattr(args, arg)}")
    set_seed(args.seed)
    print(f"加载TXT文件: {args.data_csv}")
    df, feature_cols = load_txt_data(args.data_csv)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # 按时间域划分数据集
    train_df, val_df, test_df = split_data_by_domains(df)
    # 使用训练集计算标准化参数
    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    # 使用训练集的参数标准化验证集和测试集
    val_df[feature_cols] = scaler.transform(val_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])
    # 为每个数据集构建domain_id映射
    train_domain_map = train_df.groupby('sample_id')['domain_id'].first().astype(int).values
    val_domain_map = val_df.groupby('sample_id')['domain_id'].first().astype(int).values
    test_domain_map = test_df.groupby('sample_id')['domain_id'].first().astype(int).values
    train_dataset = SequenceDataset(train_df, feature_cols, domain_ids=train_domain_map)
    val_dataset = SequenceDataset(val_df, feature_cols, domain_ids=val_domain_map)
    test_dataset = SequenceDataset(test_df, feature_cols, domain_ids=test_domain_map)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    print(f"训练集加载器大小: {len(train_loader)} (批次大小: {args.batch_size})")
    print(f"验证集加载器大小: {len(val_loader)} (批次大小: {args.batch_size})")
    print(f"测试集加载器大小: {len(test_loader)} (批次大小: {args.batch_size})")
    device = torch.device('cpu')  # 强制使用CPU
    print(f"使用设备: {device}")
    model = GRUIntegratedModel(len(feature_cols), args.hidden_dim, args.num_layers, num_domains=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # 初始化损失函数
    print(f"\n初始化损失函数:")
    print(f"  组级损失: {args.group_loss_type}")
    print(f"  实例级损失: {args.inst_loss_type}")
    group_loss_fn = get_loss_function(
        args.group_loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        pos_weight=args.pos_weight
    )
    inst_loss_fn = get_loss_function(
        args.inst_loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        pos_weight=args.pos_weight
    )
    print("\n开始训练...")
    best_inst_f1 = 0.0
    best_score = -1.0
    best_model_state = None
    best_t_group = 0.5
    best_t_inst = 0.5
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        # 训练
        loss = train_epoch(model, device, train_loader, optimizer, args, group_loss_fn, inst_loss_fn, epoch)
        print(f"Epoch {epoch + 1} 训练损失: {loss:.5f}")

        # 验证集阈值调优和评估
        if args.tune_th_on_val:
            t_group, t_inst, inst_f1, group_recall, score = tune_thresholds_on_val(
                model, device, val_loader, args)

            print(f"验证集最佳阈值: 组级={t_group:.3f}, 实例级={t_inst:.3f}")
            print(f"验证集实例级 F1 分数: {inst_f1:.4f}")
            print(f"验证集组级 召回率: {group_recall:.4f}")
            print(f"验证集综合评分: {score:.4f}")

            # 保存最佳模型 - 基于实例级F1和评分
            if inst_f1 > best_inst_f1 or (abs(inst_f1 - best_inst_f1) < 1e-4 and score > best_score):
                if inst_f1 > best_inst_f1:
                    best_inst_f1 = inst_f1
                if score > best_score:
                    best_score = score
                best_model_state = model.state_dict().copy()
                best_t_group = t_group
                best_t_inst = t_inst
                print(f"  新的最佳模型! 实例级F1: {inst_f1:.4f}, 评分: {score:.4f}")
        else:
            # 使用固定阈值评估
            instance_f1, group_f1, group_recall, val_instance_preds, val_instance_labels, val_group_preds, val_group_labels = evaluate_model_multitask(
                model, device, val_loader)
            score = instance_f1 + args.score_alpha * group_recall

            print(f"验证集实例级 F1 分数: {instance_f1:.4f}")
            print(f"验证集组级 F1 分数: {group_f1:.4f}")
            print(f"验证集组级 召回率: {group_recall:.4f}")
            print(f"验证集综合评分: {score:.4f}")

            # 保存最佳模型 - 基于实例级F1和评分
            if instance_f1 > best_inst_f1 or (abs(instance_f1 - best_inst_f1) < 1e-4 and score > best_score):
                if instance_f1 > best_inst_f1:
                    best_inst_f1 = instance_f1
                if score > best_score:
                    best_score = score
                best_model_state = model.state_dict().copy()
                print(f"  新的最佳模型! 实例级F1: {instance_f1:.4f}, 评分: {score:.4f}")

    # 加载最佳模型并在测试集上评估
    print("\n" + "=" * 50)
    print("训练完成，开始在测试集上评估最佳模型")
    print("=" * 50)

    model.load_state_dict(best_model_state)

    if args.tune_th_on_val:
        # 使用在验证集上调优的最佳阈值
        print(f"使用最佳阈值: 组级={best_t_group:.3f}, 实例级={best_t_inst:.3f}")
        test_instance_f1, test_group_f1, test_group_recall, test_instance_preds, test_instance_labels, test_group_preds, test_group_labels = evaluate_model_multitask(
            model, device, test_loader, group_threshold=best_t_group, instance_threshold=best_t_inst)
    else:
        # 使用固定阈值
        test_instance_f1, test_group_f1, test_group_recall, test_instance_preds, test_instance_labels, test_group_preds, test_group_labels = evaluate_model_multitask(
            model, device, test_loader)

    test_score = test_instance_f1 + args.score_alpha * test_group_recall

    print(f"测试集实例级 F1 分数: {test_instance_f1:.4f}")
    print(f"测试集组级 F1 分数: {test_group_f1:.4f}")
    print(f"测试集组级 召回率: {test_group_recall:.4f}")
    print(f"测试集综合评分: {test_score:.4f}")

    print("\n测试集实例级详细分类报告:")
    print(classification_report(test_instance_labels, test_instance_preds, target_names=['负类', '正类']))

    print("\n测试集组级详细分类报告:")
    print(classification_report(test_group_labels, test_group_preds, target_names=['负类', '正类']))

    # 保存模型、scaler和结果
    os.makedirs(args.out_dir, exist_ok=True)

    # 保存模型权重
    torch.save(best_model_state, os.path.join(args.out_dir, 'best_model.pth'))

    # 保存scaler（在线推理必须使用）
    joblib.dump(scaler, os.path.join(args.out_dir, 'scaler.pkl'))
    print(f"[INFO] Scaler已保存到 {args.out_dir}/scaler.pkl")

    # 保存评估结果
    with open(os.path.join(args.out_dir, 'evaluation_results.txt'), 'w') as f:
        f.write(f"验证集最佳实例级F1分数: {best_inst_f1:.4f}\n")
        f.write(f"验证集最佳评分: {best_score:.4f}\n")
        if args.tune_th_on_val:
            f.write(f"最佳组级阈值: {best_t_group:.3f}\n")
            f.write(f"最佳实例级阈值: {best_t_inst:.3f}\n")
        f.write(f"测试集实例级F1分数: {test_instance_f1:.4f}\n")
        f.write(f"测试集组级F1分数: {test_group_f1:.4f}\n")
        f.write(f"测试集组级召回率: {test_group_recall:.4f}\n")
        f.write(f"测试集综合评分: {test_score:.4f}\n")
        f.write("\n测试集实例级分类报告:\n")
        f.write(classification_report(test_instance_labels, test_instance_preds, target_names=['负类', '正类']))
        f.write("\n测试集组级分类报告:\n")
        f.write(classification_report(test_group_labels, test_group_preds, target_names=['负类', '正类']))

    print(f"\n[INFO] 最佳模型已保存到 {args.out_dir}/best_model.pth")
    print(f"[INFO] 评估结果已保存到 {args.out_dir}/evaluation_results.txt")

    # 如果启用，测试在线推理器
    if args.test_online:
        test_online_predictor()


# ==========================================================
# 参数
# ==========================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_csv', type=str, default='para_flare.txt', help='数据文件路径，默认为para_flare.txt')
    parser.add_argument('--out_dir', type=str, default='./out')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-5)

    # Domain Adversarial参数
    parser.add_argument('--domain_loss_w', type=float, default=0.1, help='Domain分类损失固定权重')
    parser.add_argument('--grl_gamma', type=float, default=10.0, help='DANN动态lambda的gamma参数')

    # Group/Inst损失权重现在通过同方差不确定性自动学习，不再需要手动设置
    # 保留这些参数用于兼容性，但实际不再使用
    parser.add_argument('--group_loss_w', type=float, default=1.0, help='已废弃，通过同方差不确定性自动学习')
    parser.add_argument('--inst_loss_w', type=float, default=1.0, help='已废弃，通过同方差不确定性自动学习')

    # 阈值调优参数
    parser.add_argument('--tune_th_on_val', action='store_true', default=True,
                        help='在验证集上自动调优阈值')
    parser.add_argument('--group_recall_target', type=float, default=0.9,
                        help='组级召回硬约束目标值')
    parser.add_argument('--score_alpha', type=float, default=0.02,
                        help='评分函数中组级召回的权重')
    parser.add_argument('--th_step', type=float, default=0.01,
                        help='阈值搜索步长')
    # 损失函数选择
    parser.add_argument('--group_loss_type', type=str, default='focal',
                        choices=['bce', 'focal', 'weighted_bce'],
                        help='组级损失函数类型')
    parser.add_argument('--inst_loss_type', type=str, default='weighted_bce',
                        choices=['bce', 'focal', 'weighted_bce'],
                        help='实例级损失函数类型')
    # 损失函数参数
    parser.add_argument('--focal_alpha', type=float, default=0.8, help='Focal Loss的alpha参数')
    parser.add_argument('--focal_gamma', type=float, default=2.0, help='Focal Loss的gamma参数')
    parser.add_argument('--pos_weight', type=float, default=2.0, help='WeightedBCE的正样本权重')
    # 在线推理测试
    parser.add_argument('--test_online', action='store_true', default=True,
                        help='训练完成后测试在线推理器')
    args = parser.parse_args()
    main(args)