import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import random
import time
import matplotlib.pyplot as plt
import math
import nibabel as nib
import copy
import traceback

# ==================== 自定义collate函数 ====================
def medical_collate_fn(batch):
    """自定义collate函数，处理不同形状的特征"""
    patho_feats = []
    ct_feats = []
    times = []
    events = []
    patient_ids = []
    
    for item in batch:
        # 确保病理特征是1维的（使用平均池化）
        if len(item['patho_feat'].shape) == 2:
            patho_feat = torch.mean(item['patho_feat'], dim=0)
        else:
            patho_feat = item['patho_feat']
        
        # CT特征：直接使用输入
        ct_feat = item['ct_feat']
        
        patho_feats.append(patho_feat)
        ct_feats.append(ct_feat)
        times.append(item['time'])
        events.append(item['event'])
        patient_ids.append(item['patient_id'])
    
    # 转换为tensor
    is_volume = False

    # 病理特征：按批次最大长度padding，并生成mask
    patho_lengths = [t.shape[0] for t in patho_feats]
    patho_max_len = max(patho_lengths) if patho_lengths else 0
    if patho_max_len > 0:
        patho_padded = torch.zeros(len(patho_feats), patho_max_len)
        patho_mask = torch.zeros(len(patho_feats), patho_max_len, dtype=torch.bool)
        for i, t in enumerate(patho_feats):
            patho_padded[i, :t.shape[0]] = t
            patho_mask[i, :t.shape[0]] = True
    else:
        patho_padded = torch.stack(patho_feats, dim=0)
        patho_mask = None

    # CT向量特征：按批次最大长度padding，并生成mask
    ct_lengths = [t.shape[0] for t in ct_feats]
    ct_max_len = max(ct_lengths) if ct_lengths else 0
    if ct_max_len > 0:
        ct_padded = torch.zeros(len(ct_feats), ct_max_len)
        ct_mask = torch.zeros(len(ct_feats), ct_max_len, dtype=torch.bool)
        for i, t in enumerate(ct_feats):
            ct_padded[i, :t.shape[0]] = t
            ct_mask[i, :t.shape[0]] = True
    else:
        ct_padded = torch.stack(ct_feats, dim=0)
        ct_mask = None

    batch_data = {
        'patho_feat': patho_padded,
        'ct_feat': ct_padded,
        'patho_mask': patho_mask,
        'ct_mask': ct_mask,
        'time': torch.stack(times, dim=0),
        'event': torch.stack(events, dim=0),
        'patient_id': patient_ids
    }
    
    return batch_data

# ==================== 设置随机种子 ====================
def set_seed(seed=2026):
    """设置所有随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed(2026)

# ==================== 医学数据配置 ====================
class MedicalDatasetConfig:
    """医学数据集配置"""
    def __init__(self):
        # 数据路径
        self.base_path = "/home/ranran/sdb/hcc"
        self.feature_path = f"{self.base_path}/feature"
        self.ct_path = f"{self.base_path}/ct_medicalnet"
        self.clinical_data_path = f"{self.base_path}/data.xls"
        # CT 特征输出路径（已提取的特征向量）
        self.ct_feature_path = f"{self.base_path}/ct_medicalnet"
        
        # 特征维度
        self.pathway_feature_dim = 1024  # CLAM特征维度
        self.ct_feature_dim = 512  # CT特征维度
        # 允许可变长度特征（不截断，只在批次内做padding）
        self.allow_variable_feature_dim = True
        # 3D CT体数据目标尺寸 (D,H,W)
        self.ct_volume_shape = (64, 128, 128)
        
        # 数据参数
        self.batch_size = 4
        self.num_workers = 4

        # CT 文件优先级
        self.ct_prefer_nifti = True

        # 伪标签对齐损失权重（前沿融合辅助）
        self.align_loss_weight = 0.0
        # 跨模态一致性损失权重
        self.consistency_loss_weight = 0.0
        # 多任务生存头配置
        self.time_bins = 20
        self.deephit_weight = 0.0
        self.coxtime_weight = 0.3
        self.ensemble_mu_weight = 0.5
        self.ensemble_deephit_weight = 0.25
        self.ensemble_coxtime_weight = 0.25
        # 关闭 EWC（收敛更快）
        self.ewc_lambda = 0.0
        
        print(f"医学数据集配置:")
        print(f"  特征路径: {self.feature_path}")
        print(f"  CT路径: {self.ct_path}")
        print(f"  CT特征路径: {self.ct_feature_path}")
        print(f"  临床数据: {self.clinical_data_path}")

# ==================== 医学数据加载器 ====================
class MedicalSurvivalDataset(Dataset):
    """医学生存分析数据集"""
    
    def __init__(self, config, patient_list=None, split='train'):
        """
        初始化数据集
        """
        self.config = config
        self.split = split
        self.normalize = True
        
        # 加载临床数据
        if config.clinical_data_path.endswith('.xls') or config.clinical_data_path.endswith('.xlsx'):
            self.clinical_data = pd.read_excel(config.clinical_data_path)
        else:
            self.clinical_data = pd.read_csv(config.clinical_data_path)
        
        # 确保列名正确
        if 'name' in self.clinical_data.columns:
            self.clinical_data.rename(columns={'name': 'patient_id'}, inplace=True)
        if 'RFS_Time_month' in self.clinical_data.columns:
            self.clinical_data.rename(columns={'RFS_Time_month': 'time'}, inplace=True)
        if 'RFS_Status' in self.clinical_data.columns:
            self.clinical_data.rename(columns={'RFS_Status': 'event'}, inplace=True)
        
        # 设置路径
        self.patho_dir = f"{config.feature_path}/pt_files" if os.path.exists(f"{config.feature_path}/pt_files") else config.feature_path
        self.ct_dir = config.ct_path
        
        # 如果提供了患者列表，使用它
        if patient_list is not None:
            self.patients = patient_list
        else:
            # 获取所有患者ID（确保患者ID是字符串）
            if 'patient_id' in self.clinical_data.columns:
                self.patients = [str(pid) for pid in self.clinical_data['patient_id'].tolist()]
            else:
                # 尝试获取第一列作为患者ID
                self.patients = [str(pid) for pid in self.clinical_data.iloc[:, 0].tolist()]
        
        # 确保患者ID唯一
        self.patients = list(set(self.patients))
        # 只保留存在 CT NPY 的样本
        existing = []
        for pid in self.patients:
            ct_path_npy = os.path.join(self.ct_dir, f"{pid}.npy")
            if os.path.exists(ct_path_npy):
                existing.append(pid)
        self.patients = existing
        print(f"加载{len(self.patients)}个患者的生存数据")
        
    def __len__(self):
        return len(self.patients)
    
    def __getitem__(self, idx):
        patient_id = self.patients[idx]
        
        # 1. 加载病理特征
        patho_path = os.path.join(self.patho_dir, f"{patient_id}.pt")
        if os.path.exists(patho_path):
            patho_feat = torch.load(patho_path, map_location='cpu')
            patho_feat = patho_feat.float()
            
            # 如果形状是2D，应用平均池化
            if len(patho_feat.shape) == 2:
                patho_feat = torch.mean(patho_feat, dim=0)
            elif len(patho_feat.shape) > 2:
                patho_feat = patho_feat.flatten()
            
            # 支持可变长度，不截断
            if not bool(getattr(self.config, 'allow_variable_feature_dim', True)):
                if patho_feat.shape[0] > self.config.pathway_feature_dim:
                    patho_feat = patho_feat[:self.config.pathway_feature_dim]
                elif patho_feat.shape[0] < self.config.pathway_feature_dim:
                    padding = torch.zeros(self.config.pathway_feature_dim - patho_feat.shape[0])
                    patho_feat = torch.cat([patho_feat, padding])
                
            # 标准化
            if self.normalize and patho_feat.std() > 0:
                patho_feat = (patho_feat - patho_feat.mean()) / (patho_feat.std() + 1e-8)
        else:
            fallback_dim = int(getattr(self.config, 'pathway_feature_dim', 1024))
            patho_feat = torch.randn(fallback_dim) * 0.01
        
        # 2. 加载CT特征（仅使用 NPY 向量）
        ct_path_npy = os.path.join(self.ct_dir, f"{patient_id}.npy")
        ct_arr = np.load(ct_path_npy)
        ct_feat = torch.tensor(ct_arr, dtype=torch.float32)
        if len(ct_feat.shape) > 1:
            ct_feat = ct_feat.flatten()
        if not bool(getattr(self.config, 'allow_variable_feature_dim', True)):
            if ct_feat.shape[0] < self.config.ct_feature_dim:
                padding = torch.zeros(self.config.ct_feature_dim - ct_feat.shape[0])
                ct_feat = torch.cat([ct_feat, padding])
            elif ct_feat.shape[0] > self.config.ct_feature_dim:
                ct_feat = ct_feat[:self.config.ct_feature_dim]
        
        # 3. 获取生存标签
        patient_id_str = str(patient_id)
        clinical_match = None
        
        for col in self.clinical_data.columns:
            if 'id' in col.lower() or 'name' in col.lower():
                clinical_ids = self.clinical_data[col].astype(str).tolist()
                if patient_id_str in clinical_ids:
                    idx = clinical_ids.index(patient_id_str)
                    clinical_match = self.clinical_data.iloc[idx]
                    break
        
        if clinical_match is not None:
            # 查找时间列
            time_col = None
            for col in ['time', 'RFS_Time_month', 'OS_Time_month', '生存时间']:
                if col in clinical_match.index:
                    time_col = col
                    break
            # 查找事件列
            event_col = None
            for col in ['event', 'RFS_Status', 'OS_Status', '生存状态']:
                if col in clinical_match.index:
                    event_col = col
                    break

            if time_col and event_col:
                time_val = float(clinical_match[time_col])
                event_val = float(clinical_match[event_col])
            else:
                numeric_cols = self.clinical_data.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) >= 2:
                    time_val = float(clinical_match[numeric_cols[0]])
                    event_val = float(clinical_match[numeric_cols[1]])
                else:
                    time_val = 365.0
                    event_val = 0.0
        else:
            time_val = 365.0
            event_val = 0.0
            
        time = torch.tensor(time_val, dtype=torch.float32)
        event = torch.tensor(event_val, dtype=torch.float32)
        
        return {
            'patho_feat': patho_feat,
            'ct_feat': ct_feat,
            'time': time,
            'event': event,
            'patient_id': patient_id
        }

# ==================== 生存分析损失函数 ====================
class SurvivalLosses:
    """生存分析损失函数集合"""
    
    @staticmethod
    def cox_loss(risk_pred, time, event, eps=1e-7):
        """Cox比例风险模型损失函数"""
        device = risk_pred.device
        time = time.to(device)
        event = event.to(device)
        
        # 对风险分数取指数
        exp_risk = torch.exp(torch.clamp(risk_pred, min=-20.0, max=20.0))
        
        # 计算风险集合
        n = len(time)
        loss = 0.0
        valid_pairs = 0
        
        for i in range(n):
            if event[i] == 1:
                # 找到风险集合
                at_risk = (time >= time[i]).float()
                
                # 计算分母
                sum_exp_risk = torch.sum(exp_risk * at_risk)
                
                if sum_exp_risk > eps:
                    loss += risk_pred[i] - torch.log(sum_exp_risk + eps)
                    valid_pairs += 1
        
        if valid_pairs > 0:
            loss = -loss / valid_pairs
        else:
            loss = torch.tensor(0.0, device=device)
        
        return loss
    
    @staticmethod
    def concordance_index(risk_pred, time, event):
        """计算C-index"""
        risk_pred = risk_pred.cpu().detach().numpy()
        time = time.cpu().detach().numpy()
        event = event.cpu().detach().numpy()
        
        n = len(time)
        concordant = 0
        permissible = 0
        
        for i in range(n):
            for j in range(n):
                if time[j] > time[i] and event[i] == 1:
                    permissible += 1
                    if risk_pred[j] < risk_pred[i]:
                        concordant += 1
        
        if permissible > 0:
            c_index = concordant / permissible
        else:
            c_index = 0.5
        
        return c_index

    @staticmethod
    def _build_time_bins(time, num_bins=20, eps=1e-6):
        device = time.device
        max_time = torch.max(time).clamp_min(eps)
        edges = torch.linspace(0.0, max_time + eps, num_bins + 1, device=device)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_idx = torch.bucketize(time, edges[1:], right=False)
        bin_idx = torch.clamp(bin_idx, 0, num_bins - 1)
        return centers, bin_idx

    @staticmethod
    def deephit_loss(logits, time, event, num_bins=20, eps=1e-7):
        """DeepHit离散时间损失：事件为负对数概率，删失为生存概率"""
        centers, bin_idx = SurvivalLosses._build_time_bins(time, num_bins=num_bins)
        log_probs = F.log_softmax(logits, dim=1)
        B = logits.size(0)
        idx = bin_idx.view(-1, 1)
        log_p_t = log_probs.gather(1, idx).squeeze(1)
        # survival prob = sum_{k>=t} p_k
        probs = torch.exp(log_probs)
        mask = torch.arange(num_bins, device=logits.device).view(1, -1) >= bin_idx.view(-1, 1)
        surv = torch.sum(probs * mask.float(), dim=1).clamp_min(eps)
        event = event.view(-1)
        loss = -torch.where(event > 0.5, log_p_t, torch.log(surv))
        return loss.mean()

    @staticmethod
    def coxtime_loss(log_hazard, time, event, num_bins=20, eps=1e-7):
        """Cox-Time离散风险损失：hazard + survival"""
        centers, bin_idx = SurvivalLosses._build_time_bins(time, num_bins=num_bins)
        hazard = torch.sigmoid(log_hazard)
        survival = torch.cumprod(1.0 - hazard + eps, dim=1)
        prev_surv = torch.cat([torch.ones_like(survival[:, :1]), survival[:, :-1]], dim=1)
        B = log_hazard.size(0)
        idx = bin_idx.view(-1, 1)
        h_t = hazard.gather(1, idx).squeeze(1).clamp_min(eps)
        s_t = survival.gather(1, idx).squeeze(1).clamp_min(eps)
        s_prev = prev_surv.gather(1, idx).squeeze(1).clamp_min(eps)
        event = event.view(-1)
        loss_event = -torch.log(h_t * s_prev + eps)
        loss_cens = -torch.log(s_t + eps)
        loss = torch.where(event > 0.5, loss_event, loss_cens)
        return loss.mean()

    @staticmethod
    def risk_from_deephit(logits, time, num_bins=20):
        centers, _ = SurvivalLosses._build_time_bins(time, num_bins=num_bins)
        probs = F.softmax(logits, dim=1)
        expected_time = torch.sum(probs * centers.view(1, -1), dim=1)
        return -expected_time


# ==================== 新架构：原型小世界 + 可微分SOINN + 多跳门控GNN ====================
class ProtoSOINNConfig:
    """新架构配置"""
    def __init__(self):
        self.input_dim_patho = 1024
        self.input_dim_ct = 512
        self.proto_dim = 128
        self.proto_total = 256
        self.proto_a = 128
        self.proto_b = 64
        self.proto_c = 64
        self.small_world_k = 8
        self.small_world_p = 0.3
        self.proto_message_rounds = 2
        self.soinn_topk = 12
        self.soinn_tau = 1.0
        self.soinn_tau_min = 0.2
        self.soinn_tau_decay = 0.995
        self.soinn_node_cap = 1000
        self.soinn_inactive_thresh = 0.15
        self.gnn_hidden = 128
        self.gnn_down1 = 96
        self.gnn_down2 = 64
        self.coarsen_ratio = 0.6
        self.pretrain_epochs = 10
        self.finetune_epochs = 120
        self.lr = 1e-3
        self.weight_decay = 1e-4
        self.graph_reg_weight = 0.02
        self.graph_entropy_weight = 0.01
        self.cross_modal_align_weight = 0.05
        self.rank_loss_weight = 0.05
        self.checkpoint_path = 'best_proto_soinn.pth'
        self.use_amp = True


class SmallWorldPrototypeLayer(nn.Module):
    """原型小世界层：A/B/C三类原型 + 小世界消息传递"""
    def __init__(self, input_dim, proto_dim, a=128, b=64, c=64, k=8, p=0.3, rounds=2):
        super().__init__()
        self.input_dim = input_dim
        self.proto_dim = proto_dim
        self.a = a
        self.b = b
        self.c = c
        self.total = a + b + c
        self.rounds = rounds

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, proto_dim),
            nn.GELU(),
            nn.LayerNorm(proto_dim)
        )

        self.prototypes = nn.Parameter(torch.randn(self.total, proto_dim) * 0.02)

        # 三类不同门控/更新
        self.gate_a = nn.Sequential(nn.Linear(proto_dim * 2, proto_dim), nn.Sigmoid())
        self.gate_b = nn.Sequential(nn.Linear(proto_dim * 2, proto_dim), nn.Sigmoid())
        self.gate_c = nn.Sequential(nn.Linear(proto_dim * 2, proto_dim), nn.Sigmoid())

        self.norm = nn.LayerNorm(proto_dim)
        self.register_buffer("adj", self._build_small_world_adj(self.total, k, p), persistent=False)

    def _build_small_world_adj(self, n, k, p):
        adj = torch.zeros(n, n)
        half = max(1, k // 2)
        for i in range(n):
            for j in range(1, half + 1):
                adj[i, (i + j) % n] = 1
                adj[i, (i - j) % n] = 1
        # 重连
        if p > 0:
            for i in range(n):
                for j in range(n):
                    if adj[i, j] > 0 and torch.rand(1).item() < p:
                        adj[i, j] = 0
                        new_j = torch.randint(0, n, (1,)).item()
                        adj[i, new_j] = 1
        adj.fill_diagonal_(1)
        adj = adj / (adj.sum(dim=1, keepdim=True) + 1e-8)
        return adj

    def _gate(self, proto, msg):
        cat = torch.cat([proto, msg], dim=-1)
        gate = []
        if self.a > 0:
            gate.append(self.gate_a(cat[:self.a]))
        if self.b > 0:
            gate.append(self.gate_b(cat[self.a:self.a + self.b]))
        if self.c > 0:
            gate.append(self.gate_c(cat[self.a + self.b:]))
        return torch.cat(gate, dim=0)

    def forward(self, x):
        # x: (B, D)
        x_proj = self.input_proj(x)
        proto = self.prototypes

        for _ in range(self.rounds):
            msg = torch.matmul(self.adj, proto)
            gate = self._gate(proto, msg)
            updated = gate * msg + (1.0 - gate) * proto
            proto = self.norm(updated + proto)

        # 计算输入到原型的权重
        sim = torch.matmul(x_proj, proto.t()) / math.sqrt(self.proto_dim)
        weights = F.softmax(sim, dim=1)
        tokens = weights.unsqueeze(-1) * proto.unsqueeze(0)
        return tokens, proto


class SimilarityNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, 1)
        )

    def forward(self, a, b):
        return self.net(torch.cat([a, b], dim=-1)).squeeze(-1)


class DifferentiableSOINN(nn.Module):
    """可微分SOINN变体：动态建图 + 跨模态连接"""
    def __init__(self, dim, topk=12, tau=1.0, node_cap=1000, inactive_thresh=0.15):
        super().__init__()
        self.dim = dim
        self.topk = topk
        self.tau = tau
        self.node_cap = node_cap
        self.inactive_thresh = inactive_thresh
        self.sim_net = SimilarityNet(dim)
        self.gen_net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

    def set_tau(self, tau):
        self.tau = tau

    def _pairwise_sim(self, x):
        B, N, D = x.shape
        x_i = x.unsqueeze(2).expand(B, N, N, D)
        x_j = x.unsqueeze(1).expand(B, N, N, D)
        sim = self.sim_net(x_i, x_j)
        return sim

    def _gumbel_softmax_topk(self, logits, k, tau, hard=True):
        g = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
        y = (logits + g) / max(tau, 1e-6)
        y = F.softmax(y, dim=-1)
        if k is None or k >= y.size(-1):
            return y
        _, idx = torch.topk(y, k=k, dim=-1)
        y_hard = torch.zeros_like(y)
        y_hard.scatter_(-1, idx, 1.0)
        if hard:
            y = (y_hard - y).detach() + y
        else:
            y = y * y_hard
        y = y / (y.sum(dim=-1, keepdim=True) + 1e-8)
        return y

    def forward(self, nodes_a, nodes_b):
        # nodes_a: (B, NA, D), nodes_b: (B, NB, D)
        B, NA, D = nodes_a.shape
        NB = nodes_b.size(1)

        # 模态内相似度
        sim_a = self._pairwise_sim(nodes_a)
        sim_b = self._pairwise_sim(nodes_b)

        # 动态阈值（基于局部密度）
        dens_a = sim_a.topk(k=min(self.topk, NA), dim=-1).values.mean(dim=-1)
        dens_b = sim_b.topk(k=min(self.topk, NB), dim=-1).values.mean(dim=-1)
        th_a = dens_a.mean(dim=-1, keepdim=True)
        th_b = dens_b.mean(dim=-1, keepdim=True)

        max_a = sim_a.max(dim=-1).values
        max_b = sim_b.max(dim=-1).values

        # 节点创建（软）
        create_a = (max_a < th_a).float().unsqueeze(-1)
        create_b = (max_b < th_b).float().unsqueeze(-1)

        nn_a_idx = sim_a.argmax(dim=-1)
        nn_b_idx = sim_b.argmax(dim=-1)
        nn_a = torch.gather(nodes_a, 1, nn_a_idx.unsqueeze(-1).expand(-1, -1, D))
        nn_b = torch.gather(nodes_b, 1, nn_b_idx.unsqueeze(-1).expand(-1, -1, D))
        new_a = self.gen_net(torch.cat([nn_a, nodes_a], dim=-1)) * create_a
        new_b = self.gen_net(torch.cat([nn_b, nodes_b], dim=-1)) * create_b

        # 追加新节点（控制上限）
        nodes_a = torch.cat([nodes_a, new_a], dim=1)
        nodes_b = torch.cat([nodes_b, new_b], dim=1)

        if nodes_a.size(1) > self.node_cap:
            nodes_a = nodes_a[:, :self.node_cap, :]
        if nodes_b.size(1) > self.node_cap:
            nodes_b = nodes_b[:, :self.node_cap, :]

        # 软分配邻接
        sim_a = self._pairwise_sim(nodes_a)
        sim_b = self._pairwise_sim(nodes_b)
        adj_a = self._gumbel_softmax_topk(sim_a, self.topk, self.tau)
        adj_b = self._gumbel_softmax_topk(sim_b, self.topk, self.tau)

        # 跨模态连接
        B, NA2, _ = nodes_a.shape
        NB2 = nodes_b.size(1)
        a_i = nodes_a.unsqueeze(2).expand(B, NA2, NB2, D)
        b_j = nodes_b.unsqueeze(1).expand(B, NA2, NB2, D)
        sim_ab = self.sim_net(a_i, b_j)
        w_ab = torch.sigmoid(sim_ab)

        # 融合成整体图
        top = torch.cat([adj_a, w_ab], dim=2)
        bottom = torch.cat([w_ab.transpose(1, 2), adj_b], dim=2)
        adj = torch.cat([top, bottom], dim=1)
        adj = adj / (adj.sum(dim=-1, keepdim=True) + 1e-8)

        nodes = torch.cat([nodes_a, nodes_b], dim=1)

        # 节点不活跃梯度截断（使用更新后的相似度）
        max_a2 = sim_a.max(dim=-1).values
        max_b2 = sim_b.max(dim=-1).values
        activity = torch.cat([max_a2, max_b2], dim=1)
        inactive = (activity < self.inactive_thresh).unsqueeze(-1)
        nodes = torch.where(inactive, nodes.detach(), nodes)
        return nodes, adj


class MultiHopGatedGNN(nn.Module):
    """3跳门控GNN"""
    def __init__(self, dim):
        super().__init__()
        self.w0 = nn.Linear(dim, dim)
        self.w1 = nn.Linear(dim, dim)
        self.w2 = nn.Linear(dim, dim)
        self.gate0 = nn.Linear(dim + 1, 1)
        self.gate1 = nn.Linear(dim + 1, 1)
        self.gate2 = nn.Linear(dim + 1, 1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, adj):
        deg = adj.sum(dim=-1, keepdim=True)
        h0 = self.w0(x)
        h1 = self.w1(torch.matmul(adj, x))
        a2 = torch.matmul(adj, adj)
        h2 = self.w2(torch.matmul(a2, x))
        g0 = self.gate0(torch.cat([x, deg], dim=-1))
        g1 = self.gate1(torch.cat([x, deg], dim=-1))
        g2 = self.gate2(torch.cat([x, deg], dim=-1))
        gates = torch.cat([g0, g1, g2], dim=-1)
        gates = F.softmax(gates, dim=-1)
        out = gates[..., 0:1] * h0 + gates[..., 1:2] * h1 + gates[..., 2:3] * h2
        return self.norm(out + x)


class GraphCoarsen(nn.Module):
    """图粗化"""
    def __init__(self, in_dim, ratio=0.6):
        super().__init__()
        self.ratio = ratio
        self.assign = nn.Linear(in_dim, in_dim)

    def forward(self, x, return_aux=False):
        B, N, D = x.shape
        K = max(2, int(N * self.ratio))
        scores = self.assign(x)
        scores = scores.mean(dim=-1)
        topk = min(K, N)
        _, idx = torch.topk(scores, k=topk, dim=1)
        idx = idx.unsqueeze(-1).expand(-1, -1, D)
        x_coarse = torch.gather(x, 1, idx)
        if return_aux:
            return x_coarse, scores
        return x_coarse


class HierAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn_node = nn.Linear(dim * 2, 1)
        self.attn_graph = nn.Linear(dim * 2, 1)

    def forward(self, x):
        # x: (B, N, D)
        global_feat = x.mean(dim=1, keepdim=True).expand_as(x)
        node_scores = self.attn_node(torch.cat([x, global_feat], dim=-1)).squeeze(-1)
        node_w = F.softmax(node_scores, dim=1)
        sub = torch.sum(node_w.unsqueeze(-1) * x, dim=1, keepdim=True)
        graph_scores = self.attn_graph(torch.cat([sub, sub], dim=-1)).squeeze(-1)
        graph_w = F.softmax(graph_scores, dim=1)
        graph = torch.sum(graph_w.unsqueeze(-1) * sub, dim=1)
        return graph


class PrototypeSOINNSurvivalNet(nn.Module):
    """新架构核心模型"""
    def __init__(self, cfg: ProtoSOINNConfig):
        super().__init__()
        self.cfg = cfg
        self.proto_patho = SmallWorldPrototypeLayer(
            cfg.input_dim_patho, cfg.proto_dim, cfg.proto_a, cfg.proto_b, cfg.proto_c,
            cfg.small_world_k, cfg.small_world_p, cfg.proto_message_rounds
        )
        self.proto_ct = SmallWorldPrototypeLayer(
            cfg.input_dim_ct, cfg.proto_dim, cfg.proto_a, cfg.proto_b, cfg.proto_c,
            cfg.small_world_k, cfg.small_world_p, cfg.proto_message_rounds
        )
        self.soinn = DifferentiableSOINN(
            cfg.proto_dim, cfg.soinn_topk, cfg.soinn_tau, cfg.soinn_node_cap, cfg.soinn_inactive_thresh
        )
        self.gnn = MultiHopGatedGNN(cfg.gnn_hidden)
        self.coarsen1 = GraphCoarsen(cfg.gnn_hidden, cfg.coarsen_ratio)
        self.coarsen2 = GraphCoarsen(cfg.gnn_hidden, cfg.coarsen_ratio)
        self.pool = HierAttentionPool(cfg.gnn_hidden)
        self.modal_res = nn.Sequential(
            nn.Linear(cfg.proto_dim * 2, cfg.gnn_hidden),
            nn.GELU(),
            nn.LayerNorm(cfg.gnn_hidden)
        )

        self.risk_head = nn.Sequential(
            nn.Linear(cfg.gnn_hidden, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1)
        )
        self.recon_patho = nn.Linear(cfg.gnn_hidden, cfg.input_dim_patho)
        self.recon_ct = nn.Linear(cfg.gnn_hidden, cfg.input_dim_ct)

    def set_tau(self, tau):
        self.soinn.set_tau(tau)

    def forward(self, x_patho, x_ct, return_aux=False):
        tok_p, _ = self.proto_patho(x_patho)
        tok_c, _ = self.proto_ct(x_ct)
        nodes, adj = self.soinn(tok_p, tok_c)
        nodes = self.gnn(nodes, adj)
        nodes, coarse_s1 = self.coarsen1(nodes, return_aux=True)
        nodes, coarse_s2 = self.coarsen2(nodes, return_aux=True)
        graph = self.pool(nodes)
        pooled_p = tok_p.mean(dim=1)
        pooled_c = tok_c.mean(dim=1)
        graph = graph + self.modal_res(torch.cat([pooled_p, pooled_c], dim=-1))
        risk = self.risk_head(graph).squeeze(-1)

        if return_aux:
            rec_p = self.recon_patho(graph)
            rec_c = self.recon_ct(graph)
            aux = {
                'adj': adj,
                'nodes': nodes,
                'tok_p': tok_p,
                'tok_c': tok_c,
                'coarse_scores1': coarse_s1,
                'coarse_scores2': coarse_s2
            }
            return risk, rec_p, rec_c, aux
        return risk


class PrototypeSOINNTrainer:
    """两阶段训练器"""
    def __init__(self, model, cfg, device=None):
        self.model = model
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.use_amp = bool(getattr(cfg, 'use_amp', True)) and self.device.type == 'cuda'
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.history = {
            'pretrain_loss': [],
            'finetune_loss': [],
            'val_loss': [],
            'val_cindex': [],
            'best_val_cindex': 0.0,
            'best_epoch': 0
        }

    def _match_dim(self, x, target_dim):
        if x.size(1) > target_dim:
            return x[:, :target_dim]
        if x.size(1) < target_dim:
            pad = torch.zeros(x.size(0), target_dim - x.size(1), device=x.device, dtype=x.dtype)
            return torch.cat([x, pad], dim=1)
        return x

    def _warmup_lr(self, step, total_steps):
        warmup = int(0.1 * total_steps)
        if warmup <= 0:
            return
        lr = self.cfg.lr * min(1.0, step / float(warmup))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def _graph_regularization(self, aux):
        adj = aux.get('adj')
        if adj is None:
            return torch.tensor(0.0, device=self.device)
        adj = adj.clamp_min(1e-8)
        # 稀疏性正则（鼓励更稀疏）
        sparsity = adj.mean()
        # 邻接分布熵（鼓励更明确的连接）
        entropy = -(adj * torch.log(adj)).sum(dim=-1).mean()
        reg = self.cfg.graph_reg_weight * sparsity + self.cfg.graph_entropy_weight * entropy
        return reg

    def _cross_modal_align(self, aux):
        tok_p = aux.get('tok_p')
        tok_c = aux.get('tok_c')
        if tok_p is None or tok_c is None:
            return torch.tensor(0.0, device=self.device)
        p = tok_p.mean(dim=1)
        c = tok_c.mean(dim=1)
        return F.mse_loss(p, c)

    def _rank_loss(self, risk, time, event):
        # 可微的C-index近似（成对logistic）
        risk = risk.view(-1)
        time = time.view(-1)
        event = event.view(-1)
        n = time.size(0)
        if n < 2:
            return torch.tensor(0.0, device=self.device)
        ti = time.view(-1, 1)
        tj = time.view(1, -1)
        ei = event.view(-1, 1)
        valid = (ti < tj) & (ei > 0.5)
        if valid.sum() == 0:
            return torch.tensor(0.0, device=self.device)
        ri = risk.view(-1, 1).expand_as(ti)
        rj = risk.view(1, -1).expand_as(tj)
        logits = ri - rj
        loss = -F.logsigmoid(logits)
        return loss[valid].mean()

    def pretrain(self, loader, epochs=10, val_loader=None):
        self.model.train()
        for epoch in range(epochs):
            for step, batch in enumerate(loader):
                self._warmup_lr(step, len(loader))
                x_p = batch['patho_feat'].to(self.device)
                x_c = batch['ct_feat'].to(self.device)
                x_p = self._match_dim(x_p, self.cfg.input_dim_patho)
                x_c = self._match_dim(x_c, self.cfg.input_dim_ct)
                self.optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    risk, rec_p, rec_c, aux = self.model(x_p, x_c, return_aux=True)
                    loss = F.mse_loss(rec_p, x_p) + F.mse_loss(rec_c, x_c)
                    loss = loss + self._graph_regularization(aux)
                    loss = loss + self.cfg.cross_modal_align_weight * self._cross_modal_align(aux)
                if not torch.isfinite(loss):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.update()
                    continue
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            self.history['pretrain_loss'].append(float(loss.detach().cpu().item()))
            if val_loader is not None:
                val_loss, val_cindex = self.evaluate(val_loader)
                self.history['val_loss'].append(val_loss)
                self.history['val_cindex'].append(val_cindex)
                print(f"[Pretrain] epoch={epoch+1}/{epochs} loss={loss.item():.4f} val_cindex={val_cindex:.4f}")
            else:
                print(f"[Pretrain] epoch={epoch+1}/{epochs} loss={loss.item():.4f}")

    def finetune(self, loader, epochs=120, val_loader=None):
        self.model.train()
        tau = self.cfg.soinn_tau
        for epoch in range(epochs):
            tau = max(self.cfg.soinn_tau_min, tau * self.cfg.soinn_tau_decay)
            self.model.set_tau(tau)
            for step, batch in enumerate(loader):
                self._warmup_lr(step, len(loader))
                x_p = batch['patho_feat'].to(self.device)
                x_c = batch['ct_feat'].to(self.device)
                x_p = self._match_dim(x_p, self.cfg.input_dim_patho)
                x_c = self._match_dim(x_c, self.cfg.input_dim_ct)
                time = batch['time'].to(self.device)
                event = batch['event'].to(self.device)
                self.optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    risk, rec_p, rec_c, aux = self.model(x_p, x_c, return_aux=True)
                    loss = SurvivalLosses.cox_loss(risk, time, event)
                    loss = loss + self.cfg.rank_loss_weight * self._rank_loss(risk, time, event)
                    loss = loss + self._graph_regularization(aux)
                    loss = loss + self.cfg.cross_modal_align_weight * self._cross_modal_align(aux)
                if not torch.isfinite(loss):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.update()
                    continue
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            self.history['finetune_loss'].append(float(loss.detach().cpu().item()))
            if val_loader is not None:
                val_loss, val_cindex = self.evaluate(val_loader)
                self.history['val_loss'].append(val_loss)
                self.history['val_cindex'].append(val_cindex)
                if val_cindex > self.history['best_val_cindex']:
                    self.history['best_val_cindex'] = val_cindex
                    self.history['best_epoch'] = epoch
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_cindex': val_cindex,
                        'history': self.history
                    }, self.cfg.checkpoint_path)
                print(f"[Finetune] epoch={epoch+1}/{epochs} loss={loss.item():.4f} val_cindex={val_cindex:.4f}")
            else:
                print(f"[Finetune] epoch={epoch+1}/{epochs} loss={loss.item():.4f}")

    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_risk = []
        all_time = []
        all_event = []
        with torch.no_grad():
            for batch in loader:
                x_p = batch['patho_feat'].to(self.device)
                x_c = batch['ct_feat'].to(self.device)
                x_p = self._match_dim(x_p, self.cfg.input_dim_patho)
                x_c = self._match_dim(x_c, self.cfg.input_dim_ct)
                time = batch['time'].to(self.device)
                event = batch['event'].to(self.device)
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    risk = self.model(x_p, x_c)
                    loss = SurvivalLosses.cox_loss(risk, time, event)
                total_loss += loss.item()
                all_risk.append(risk.cpu())
                all_time.append(time.cpu())
                all_event.append(event.cpu())
        if all_risk:
            all_risk = torch.cat(all_risk)
            all_time = torch.cat(all_time)
            all_event = torch.cat(all_event)
            cindex = SurvivalLosses.concordance_index(all_risk, all_time, all_event)
        else:
            cindex = 0.5
        avg_loss = total_loss / len(loader) if len(loader) > 0 else 0.0
        self.model.train()
        return avg_loss, cindex

    @staticmethod
    def risk_from_coxtime(log_hazard, time, num_bins=20, eps=1e-7):
        centers, _ = SurvivalLosses._build_time_bins(time, num_bins=num_bins)
        hazard = torch.sigmoid(log_hazard)
        survival = torch.cumprod(1.0 - hazard + eps, dim=1)
        prev_surv = torch.cat([torch.ones_like(survival[:, :1]), survival[:, :-1]], dim=1)
        pmf = hazard * prev_surv
        expected_time = torch.sum(pmf * centers.view(1, -1), dim=1)
        return -expected_time

class SwinPatchEmbed1D(nn.Module):
    """将1D特征映射为固定数量的块级tokens"""

    def __init__(self, embed_dim=128, num_tokens=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_tokens = int(num_tokens)
        self.proj = nn.Conv1d(1, embed_dim, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask=None):
        # x: (B, L)
        x = x.unsqueeze(1)  # (B, 1, L)
        if mask is not None:
            x = x * mask.unsqueeze(1)
        x = self.proj(x)  # (B, D, L)
        x = F.adaptive_avg_pool1d(x, self.num_tokens)  # (B, D, T)
        x = x.transpose(1, 2)  # (B, T, D)
        x = self.norm(x)
        return x


class Swin1DBlock(nn.Module):
    """1D Swin风格窗口注意力块"""

    def __init__(self, dim=128, num_heads=4, window_size=8, shift_size=0, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(dim)

    def _window_partition(self, x):
        B, N, D = x.shape
        w = self.window_size
        pad = (w - (N % w)) % w
        if pad > 0:
            x = torch.cat([x, torch.zeros(B, pad, D, device=x.device, dtype=x.dtype)], dim=1)
        Np = x.size(1)
        num_win = Np // w
        x = x.view(B, num_win, w, D).reshape(B * num_win, w, D)
        return x, pad, num_win

    def _window_reverse(self, x, pad, num_win, B):
        w = self.window_size
        x = x.view(B, num_win, w, -1).reshape(B, num_win * w, -1)
        if pad > 0:
            x = x[:, :-pad, :]
        return x

    def forward(self, x):
        B, N, _ = x.shape
        residual = x
        x = self.norm1(x)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=-self.shift_size, dims=1)

        x_win, pad, num_win = self._window_partition(x)
        x_win = self.attn(x_win, x_win, x_win, need_weights=False)[0]
        x = self._window_reverse(x_win, pad, num_win, B)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=self.shift_size, dims=1)

        x = residual + x
        x = x + self.mlp(self.norm2(x))
        return x


class SwinStage1D(nn.Module):
    """多个Swin1DBlock堆叠"""

    def __init__(self, dim=128, depth=2, num_heads=4, window_size=8, dropout=0.1):
        super().__init__()
        blocks = []
        for i in range(depth):
            shift = 0 if i % 2 == 0 else window_size // 2
            blocks.append(
                Swin1DBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift,
                    dropout=dropout
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class GraphSOINNLayer(nn.Module):
    """SOINN启发的可学习图聚合（基于相似度动态建图）"""

    def __init__(self, dim=128, topk=12, dropout=0.1, temperature=0.7, edge_dropout=0.1):
        super().__init__()
        self.dim = dim
        self.topk = int(topk)
        self.temperature = float(temperature)
        self.edge_dropout = float(edge_dropout)
        self.alpha = nn.Parameter(torch.tensor(5.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # x: (B, N, D)
        B, N, D = x.shape
        x_norm = F.normalize(x, dim=2)
        sim = torch.matmul(x_norm, x_norm.transpose(1, 2))  # (B, N, N)
        sim = sim / max(self.temperature, 1e-6)

        if self.topk < N:
            _, idx = torch.topk(sim, k=self.topk, dim=-1)
            mask = torch.zeros_like(sim, dtype=torch.bool)
            mask.scatter_(2, idx, True)
        else:
            mask = torch.ones_like(sim, dtype=torch.bool)

        gate = torch.sigmoid(self.alpha * sim + self.beta)
        adj = torch.where(mask, gate, torch.zeros_like(gate))
        # 加自环并对称化
        eye = torch.eye(N, device=x.device, dtype=adj.dtype).unsqueeze(0)
        adj = adj + eye
        adj = 0.5 * (adj + adj.transpose(1, 2))
        if self.edge_dropout > 0 and self.training:
            drop_mask = (torch.rand_like(adj) > self.edge_dropout).float()
            adj = adj * drop_mask
        adj = adj / (adj.sum(dim=-1, keepdim=True) + 1e-8)
        agg = torch.matmul(adj, x)
        out = self.norm(x + self.proj(agg))
        return out, adj


class GatedMultiHopGCN(nn.Module):
    """3跳可学习门控GCN"""

    def __init__(self, dim=128, dropout=0.1):
        super().__init__()
        self.hop_weights = nn.Parameter(torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32))
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, adj):
        # adj: (B, N, N)
        A = adj
        A2 = torch.matmul(A, A)
        A3 = torch.matmul(A2, A)
        w = F.softplus(self.hop_weights)
        w = w / (w.sum() + 1e-8)
        agg = w[0] * torch.matmul(A, x) + w[1] * torch.matmul(A2, x) + w[2] * torch.matmul(A3, x)
        g = self.gate(x)
        out = self.norm(x + self.proj(agg) * g)
        return out


class ResidualGCNBlock(nn.Module):
    """残差GCN降维块"""

    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(out_dim)
        self.res = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        out = self.proj(x)
        out = self.norm(out + self.res(x))
        return out


class GlobalAttnPool(nn.Module):
    """全局注意力池化"""

    def __init__(self, dim=64):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(self, x):
        # x: (B, N, D)
        scores = self.attn(x).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        pooled = torch.sum(weights.unsqueeze(-1) * x, dim=1)
        return pooled

# ==================== 3D CT 特征提取器 ====================
class CT3DFeatureExtractor(nn.Module):
    """简易3D CNN，将CT体数据映射到指定维度"""

    def __init__(self, out_dim=512):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1))
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, out_dim)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.proj(x)
        return x

# ==================== 前沿组件：CT 冗余门控 ====================
class CTFeatureGate(nn.Module):
    """不降维的轻量门控，抑制CT冗余特征"""

    def __init__(self, dim=128, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        g = self.gate(x)
        return x * g

# ==================== 动态小世界 + Swin式输入映射 ====================
class Swin1DInputMapper(nn.Module):
    """Swin风格的1D输入映射：局部窗口 + 迁移窗口（shift）"""
    def __init__(self, embed_dim=64, kernel_size=5, shift_size=2, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.kernel_size = kernel_size
        self.shift_size = shift_size
        padding = kernel_size // 2
        self.conv_local = nn.Conv1d(1, embed_dim, kernel_size=kernel_size, padding=padding)
        self.conv_shift = nn.Conv1d(1, embed_dim, kernel_size=kernel_size, padding=padding)
        self.proj = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        )

    def forward(self, x, mask=None):
        # x: (B, N)
        x = x.unsqueeze(1)  # (B, 1, N)
        local = self.conv_local(x)
        shifted = torch.roll(x, shifts=self.shift_size, dims=2)
        shift = self.conv_shift(shifted)
        out = self.proj(local + shift)
        out = out.transpose(1, 2)  # (B, N, D)
        if mask is not None:
            out = out * mask.unsqueeze(-1)
        return out


class PositionalEncoding1D(nn.Module):
    """1D正弦位置编码"""
    def __init__(self, dim, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x):
        # x: (B, N, D)
        N = x.size(1)
        if N <= self.pe.size(0):
            return x + self.pe[:N].unsqueeze(0).to(x.dtype)
        # fallback: 位置超长时动态裁剪
        return x


class DynamicSmallWorldGAT(nn.Module):
    """动态小世界GATv2：原图 + 1/2/3跳邻居传递（无多步迭代）"""
    def __init__(self, embed_dim=64, window_size=8, shift_size=4, small_world_prob=0.3,
                 message_steps=3, attn_dropout=0.1, num_heads=4, head_dim=None, use_pos_enc=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.window_size = max(2, int(window_size))
        self.shift_size = int(shift_size)
        self.small_world_prob = float(small_world_prob)
        self.message_steps = int(message_steps)
        self.attn_dropout = float(attn_dropout)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim) if head_dim is not None else max(8, embed_dim // max(1, self.num_heads))
        self.proj = nn.Linear(embed_dim, self.num_heads * self.head_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.randn(self.num_heads, 2 * self.head_dim) * 0.02)
        self.out_proj = nn.Linear(self.num_heads * self.head_dim, embed_dim, bias=False)
        self.use_pos_enc = bool(use_pos_enc)
        self.pos_enc = PositionalEncoding1D(dim=embed_dim) if self.use_pos_enc else None
        self.hop_weights = nn.Parameter(torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32))
        self._edge_cache = {}

    def _build_edges(self, num_nodes, device):
        # 自环
        src = []
        dst = []
        for i in range(num_nodes):
            src.append(i); dst.append(i)

        # 局部窗口连接
        w = self.window_size
        for i in range(num_nodes):
            win_start = (i // w) * w
            win_end = min(num_nodes, win_start + w)
            for j in range(win_start, win_end):
                if i == j:
                    continue
                src.append(i); dst.append(j)

        # 迁移窗口连接（Swin-like shift）
        shift = self.shift_size
        if shift > 0:
            for i in range(num_nodes):
                j_idx = (i + shift) % num_nodes
                win_start = (j_idx // w) * w
                win_end = min(num_nodes, win_start + w)
                for j in range(win_start, win_end):
                    if i == j:
                        continue
                    src.append(i); dst.append(j)

        # 小世界随机快捷连接
        if self.small_world_prob > 0 and num_nodes > 1:
            rand_mask = torch.rand(num_nodes, device=device) < self.small_world_prob
            rand_idx = torch.randint(0, num_nodes, (num_nodes,), device=device)
            for i in range(num_nodes):
                if rand_mask[i].item():
                    j = int(rand_idx[i].item())
                    if i != j:
                        src.append(i); dst.append(j)

        src_indices = torch.tensor(src, dtype=torch.long, device=device)
        dst_indices = torch.tensor(dst, dtype=torch.long, device=device)
        return src_indices, dst_indices

    def _get_cached_edges(self, num_nodes, device):
        key = (device.type, device.index if device.type == 'cuda' else -1, num_nodes)
        if key in self._edge_cache:
            return self._edge_cache[key]
        src_indices, dst_indices = self._build_edges(num_nodes, device)
        src2, dst2 = self._build_k_hop_edges(num_nodes, device, src_indices, dst_indices, k=2)
        src3, dst3 = self._build_k_hop_edges(num_nodes, device, src_indices, dst_indices, k=3)
        self._edge_cache[key] = (src_indices, dst_indices, src2, dst2, src3, dst3)
        return self._edge_cache[key]

    def _build_k_hop_edges(self, num_nodes, device, base_src, base_dst, k=2):
        adj = [set() for _ in range(num_nodes)]
        for s, d in zip(base_src.tolist(), base_dst.tolist()):
            adj[s].add(d)

        hop_adj = []
        for i in range(num_nodes):
            current = set(adj[i])
            for _ in range(max(1, k - 1)):
                nxt = set()
                for n in current:
                    nxt.update(adj[n])
                current = nxt
            hop_adj.append(current)

        src = []
        dst = []
        for i in range(num_nodes):
            for j in hop_adj[i]:
                if i == j:
                    continue
                src.append(i)
                dst.append(j)

        if len(src) == 0:
            return base_src, base_dst
        return (
            torch.tensor(src, dtype=torch.long, device=device),
            torch.tensor(dst, dtype=torch.long, device=device)
        )

    def _gat_message_passing(self, node_feat, src_indices, dst_indices, training=False):
        # node_feat: (B, N, D)
        B, N, _ = node_feat.shape
        h = self.proj(node_feat).view(B, N, self.num_heads, self.head_dim)
        h_src = h[:, src_indices, :, :]  # (B, E, H, Dh)
        h_dst = h[:, dst_indices, :, :]

        attn_input = torch.cat([h_src, h_dst], dim=-1)  # (B, E, H, 2Dh)
        e = (attn_input * self.attn_vec.view(1, 1, self.num_heads, -1)).sum(-1)
        e = F.leaky_relu(e, negative_slope=0.2)

        # 稳定化
        e = e - e.max(dim=1, keepdim=True).values
        exp_e = torch.exp(e)

        denom = torch.zeros(B, self.num_heads, N, device=node_feat.device)
        idx = dst_indices.view(1, 1, -1).expand(B, self.num_heads, -1)
        denom.scatter_add_(2, idx, exp_e.permute(0, 2, 1))
        denom_gather = denom[:, :, dst_indices].permute(0, 2, 1)
        attn = exp_e / (denom_gather + 1e-8)

        if training and self.attn_dropout > 0:
            attn = F.dropout(attn, p=self.attn_dropout, training=True)

        weighted = h_src * attn.unsqueeze(-1)
        out = torch.zeros(B, N, self.num_heads, self.head_dim, device=node_feat.device)
        idx_out = dst_indices.view(1, -1, 1, 1).expand(B, -1, self.num_heads, self.head_dim)
        out.scatter_add_(1, idx_out, weighted)

        out = out.contiguous().view(B, N, self.num_heads * self.head_dim)
        out = self.out_proj(out)
        return out

    def forward(self, node_feat, mask=None, training=False):
        B, N, _ = node_feat.shape
        if self.use_pos_enc and self.pos_enc is not None:
            node_feat = self.pos_enc(node_feat)
        src_indices, dst_indices, src2, dst2, src3, dst3 = self._get_cached_edges(N, node_feat.device)

        out1 = self._gat_message_passing(node_feat, src_indices, dst_indices, training=training)
        out2 = self._gat_message_passing(node_feat, src2, dst2, training=training) if src2.numel() > 0 else torch.zeros_like(out1)
        out3 = self._gat_message_passing(node_feat, src3, dst3, training=training) if src3.numel() > 0 else torch.zeros_like(out1)

        w = F.softplus(self.hop_weights)
        w = w / (w.sum() + 1e-8)
        h = w[0] * out1 + w[1] * out2 + w[2] * out3
        if mask is not None:
            h = h * mask.unsqueeze(-1)
        return h


class ColumnRegionFusion(nn.Module):
    """柱级-区域级融合：先柱内池化，再柱间GAT，最后区域池化 + 残差"""
    def __init__(self, embed_dim=64, out_dim=128, column_size=16, column_knn=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.out_dim = out_dim
        self.column_size = max(2, int(column_size))
        self.column_knn = int(column_knn)
        self.column_attn = nn.Linear(embed_dim, 1)
        self.region_attn = nn.Linear(embed_dim, 1)
        self.column_interaction = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        self.node_residual = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.GELU()
        )
        self.region_proj = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.GELU()
        )

    def _attention_pool(self, feats, mask, attn_layer):
        # feats: (B, L, D), mask: (B, L)
        scores = attn_layer(feats).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        weights = F.softmax(scores, dim=1)
        pooled = torch.sum(weights.unsqueeze(-1) * feats, dim=1)
        return pooled

    def forward(self, node_feat, mask=None, training=False):
        B, N, D = node_feat.shape
        num_cols = int(math.ceil(N / float(self.column_size)))
        columns = []
        for c in range(num_cols):
            start = c * self.column_size
            end = min(N, start + self.column_size)
            col_feat = node_feat[:, start:end, :]
            if mask is not None:
                col_mask = mask[:, start:end]
            else:
                col_mask = None
            col_emb = self._attention_pool(col_feat, col_mask, self.column_attn)
            columns.append(col_emb)
        col_embs = torch.stack(columns, dim=1)  # (B, C, D)

        # 柱级交互（注意力）
        col_embs = col_embs + self.column_interaction(col_embs, col_embs, col_embs, need_weights=False)[0]

        # 区域级池化
        region = self._attention_pool(col_embs, None, self.region_attn)

        # 节点级残差汇聚
        node_res = self._attention_pool(node_feat, mask, self.region_attn)

        out = self.region_proj(region) + self.node_residual(node_res)
        return out, col_embs


class DynamicSmallWorldEncoder(nn.Module):
    """动态小世界编码器：输入->节点图->柱/区域融合->输出"""
    def __init__(self, embed_dim=64, out_dim=128, window_size=8, shift_size=4,
                 small_world_prob=0.3, message_steps=3, column_size=16, column_knn=8, dropout=0.1,
                 num_heads=4, use_pos_enc=True):
        super().__init__()
        self.mapper = Swin1DInputMapper(
            embed_dim=embed_dim,
            kernel_size=5,
            shift_size=shift_size,
            dropout=dropout
        )
        self.gat = DynamicSmallWorldGAT(
            embed_dim=embed_dim,
            window_size=window_size,
            shift_size=shift_size,
            small_world_prob=small_world_prob,
            message_steps=message_steps,
            attn_dropout=dropout,
            num_heads=num_heads,
            use_pos_enc=use_pos_enc
        )
        self.fusion = ColumnRegionFusion(
            embed_dim=embed_dim,
            out_dim=out_dim,
            column_size=column_size,
            column_knn=column_knn,
            dropout=dropout
        )
        self.input_residual = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, out_dim)
        )

    def forward(self, x, mask=None, training=False):
        # x: (B, N)
        node_feat = self.mapper(x, mask=mask)
        node_feat = self.gat(node_feat, mask=mask, training=training)
        fused, col_embs = self.fusion(node_feat, mask=mask, training=training)
        # 直接残差信息（原始输入）
        raw = x.unsqueeze(-1)
        if mask is not None:
            raw = raw * mask.unsqueeze(-1)
        if mask is not None:
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1).to(raw.dtype)
            raw_pool = raw.sum(dim=1) / denom
        else:
            raw_pool = raw.mean(dim=1)
        fused = fused + self.input_residual(raw_pool)
        return fused, node_feat, col_embs


class DynamicSmallWorldRefiner(nn.Module):
    """基于已有节点特征的多层细化（无输入映射）"""
    def __init__(self, embed_dim=64, out_dim=128, window_size=8, shift_size=4,
                 small_world_prob=0.3, message_steps=3, column_size=16, column_knn=8, dropout=0.1,
                 num_heads=4, use_pos_enc=True):
        super().__init__()
        self.gat = DynamicSmallWorldGAT(
            embed_dim=embed_dim,
            window_size=window_size,
            shift_size=shift_size,
            small_world_prob=small_world_prob,
            message_steps=message_steps,
            attn_dropout=dropout,
            num_heads=num_heads,
            use_pos_enc=use_pos_enc
        )
        self.fusion = ColumnRegionFusion(
            embed_dim=embed_dim,
            out_dim=out_dim,
            column_size=column_size,
            column_knn=column_knn,
            dropout=dropout
        )

    def forward(self, node_feat, mask=None, training=False):
        node_feat = self.gat(node_feat, mask=mask, training=training)
        fused, col_embs = self.fusion(node_feat, mask=mask, training=training)
        return fused, node_feat, col_embs


class MultiTaskSurvivalHead(nn.Module):
    """DeepHit + Cox-Time 多任务生存头"""
    def __init__(self, in_dim=64, num_bins=20):
        super().__init__()
        self.num_bins = int(num_bins)
        self.risk_head = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
        self.deephit_head = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, self.num_bins)
        )
        self.coxtime_head = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, self.num_bins)
        )

    def forward(self, fused_feat):
        out = self.risk_head(fused_feat)
        mu = out[:, 0]
        log_sigma = torch.clamp(out[:, 1], -6.0, 6.0)
        deephit_logits = self.deephit_head(fused_feat)
        coxtime_log_h = self.coxtime_head(fused_feat)
        return {
            'mu': mu,
            'log_sigma': log_sigma,
            'deephit_logits': deephit_logits,
            'coxtime_log_h': coxtime_log_h
        }
# ==================== 自组织多模态生存分析网络 ====================
class SelfOrganizingMultimodalSurvivalNetwork(nn.Module):
    """自组织多模态生存分析网络 - 完整版"""
    
    def __init__(self, medical_config, swarm_config=None):
        super().__init__()
        self.medical_config = medical_config
        
        # 默认集群配置
        if swarm_config is None:
            class SwarmConfig:
                def __init__(self):
                    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    # 小世界/消息传递配置
                    self.message_passing_iterations = 3
                    self.sw_rewire_prob = 0.3
                    # Swin式窗口/移位与柱级配置
                    self.swin_window_size = 8
                    self.swin_shift_size = 4
                    self.swin_embed_dim = 64
                    self.column_size = 16
                    self.column_knn = 8
                    # GATv2 配置
                    self.gat_heads = 4
                    self.use_pos_enc = True
                    # 纵向堆叠层数
                    self.encoder_layers = 2
            
            swarm_config = SwarmConfig()
        
        self.swarm_config = swarm_config
        self.use_dynamic_small_world = True

        # Swin块级特征提取
        swin_window = int(getattr(self.swarm_config, 'swin_window_size', 8))
        embed_dim = 128
        patho_tokens = 256
        ct_tokens = 128
        self.patho_patch = SwinPatchEmbed1D(embed_dim=embed_dim, num_tokens=patho_tokens)
        self.ct_patch = SwinPatchEmbed1D(embed_dim=embed_dim, num_tokens=ct_tokens)
        self.patho_swin = SwinStage1D(dim=embed_dim, depth=2, num_heads=4, window_size=swin_window, dropout=0.1)
        self.ct_swin = SwinStage1D(dim=embed_dim, depth=2, num_heads=4, window_size=swin_window, dropout=0.1)

        # SOINN启发的图结构融合
        self.soinn = GraphSOINNLayer(dim=embed_dim, topk=16, dropout=0.1, temperature=0.9, edge_dropout=0.05)

        # 3跳门控GCN
        self.gcn_3hop = GatedMultiHopGCN(dim=embed_dim, dropout=0.1)
        # EUNET风格残差（跨层主干残差）
        self.eunet_res = nn.Linear(embed_dim, embed_dim)

        # 残差降维堆叠
        self.gcn_down = nn.ModuleList([
            ResidualGCNBlock(embed_dim, 96, dropout=0.1),
            ResidualGCNBlock(96, 64, dropout=0.1)
        ])
        self.gcn_down_skip = nn.ModuleList([
            nn.Linear(embed_dim, 96),
            nn.Linear(96, 64)
        ])
        self.global_pool = GlobalAttnPool(dim=64)
        
        # 兼容字段（动态小世界模式不使用增量网络）
        self.patho_network = None
        self.ct_network = None

        # 3D CT 特征提取器（当输入为体数据时启用）
        self.ct_3d_extractor = CT3DFeatureExtractor(out_dim=medical_config.ct_feature_dim)

        # （已移除）旧融合层
        
        # 多任务生存头：DeepHit + Cox-Time + 不确定性
        num_bins = int(getattr(medical_config, 'time_bins', 20))
        self.survival_head = MultiTaskSurvivalHead(in_dim=64, num_bins=num_bins)
        
        # 自适应损失权重
        self.patho_loss_weight = nn.Parameter(torch.tensor(0.5))
        self.ct_loss_weight = nn.Parameter(torch.tensor(0.5))
        
        print(f"自组织多模态生存网络初始化:")
        print(f"  病理网络: {medical_config.pathway_feature_dim} -> 128")
        print(f"  CT网络: {medical_config.ct_feature_dim} -> 128")
        print(f"  Swin块级tokens: 病理 {patho_tokens}, CT {ct_tokens}")
        print(f"  图融合: SOINN变体 + 3跳门控GCN + 残差降维")
    
    def forward(self, patho_feat, ct_feat, training=False, epoch=0, patho_mask=None, ct_mask=None):
        # CT特征处理：若为体数据则先提取
        if ct_feat.dim() == 5:
            ct_feat = self.ct_3d_extractor(ct_feat)

        # Swin块级特征提取
        patho_tokens = self.patho_patch(patho_feat, mask=patho_mask)
        patho_tokens = self.patho_swin(patho_tokens)

        ct_tokens = self.ct_patch(ct_feat, mask=ct_mask)
        ct_tokens = self.ct_swin(ct_tokens)

        # 共享图结构空间（模态融合在图中完成）
        nodes = torch.cat([patho_tokens, ct_tokens], dim=1)
        nodes_in = nodes
        nodes, adj = self.soinn(nodes)
        nodes = self.gcn_3hop(nodes, adj)
        nodes = nodes + self.eunet_res(nodes_in)

        for block, skip in zip(self.gcn_down, self.gcn_down_skip):
            residual = skip(nodes)
            nodes = block(nodes) + residual

        fused = self.global_pool(nodes)

        # 记录统计
        self.current_patho_swarm_activation = patho_tokens.detach().mean(dim=2)
        self.current_ct_swarm_activation = ct_tokens.detach().mean(dim=2)
        
        # 多任务风险预测
        outputs = self.survival_head(fused)
        return outputs
    
    def update_knowledge_systems(self, predictions, targets, confidence):
        """动态小世界模式下不使用知识系统，保持接口兼容"""
        return

    def get_align_loss(self):
        """获取最近一次前向的对齐损失"""
        return None

    def get_consistency_loss(self):
        return None

    def apply_pending_prunes(self):
        return

    def apply_pending_growths(self):
        return {'patho': None, 'ct': None}
    
    def get_network_statistics(self):
        """获取网络统计信息"""
        p_nodes = int(getattr(self, 'current_patho_swarm_activation', torch.zeros(1, 1)).shape[1])
        c_nodes = int(getattr(self, 'current_ct_swarm_activation', torch.zeros(1, 1)).shape[1])
        return {
            'patho_network': {'total_neurons': p_nodes, 'total_connections': 0, 'knowledge_reward_mean': 0.0},
            'ct_network': {'total_neurons': c_nodes, 'total_connections': 0, 'knowledge_reward_mean': 0.0},
            'total_neurons': p_nodes + c_nodes,
            'total_connections': 0
        }
# ==================== 高级训练器 ====================
class AdvancedSurvivalTrainer:
    """高级生存分析训练器"""
    
    def __init__(self, model, config, model_name="AdvancedSurvivalNetwork"):
        self.model = model
        self.config = config
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 总训练 epoch 数（在 train() 中设置）
        self.total_epochs = None
        
        # 训练历史
        self.history = {
            'epochs': [],
            'train_loss': [], 'val_loss': [],
            'train_cindex': [], 'val_cindex': [],
            'neurons_patho': [], 'neurons_ct': [],
            'connections_patho': [], 'connections_ct': [],
            'knowledge_reward': [],
            'best_val_cindex': 0.0,
            'best_epoch': 0
        }
        
        # 自适应学习参数
        self.lr = 3e-4
        self.weight_decay = 1e-4
        
        print(f"高级生存分析训练器初始化: {model_name}")
        print(f"  设备: {self.device}")
        # EWC 参数
        self.ewc_lambda = getattr(config, 'ewc_lambda', 100.0)
        self.fisher = None
        self.params_star = None
        # （已移除）回放/回滚/生长监控相关状态
    
    def prepare_datasets(self):
        """准备数据集"""
        full_dataset = MedicalSurvivalDataset(self.config)
        all_patients = full_dataset.patients
        
        n_total = len(all_patients)
        n_train = max(1, int(0.8 * n_total))
        
        # 随机划分
        np.random.shuffle(all_patients)
        train_patients = all_patients[:n_train]
        val_patients = all_patients[n_train:] if n_total > n_train else all_patients[:1]
        
        print(f"数据集划分:")
        print(f"  总样本数: {n_total}")
        print(f"  训练集: {len(train_patients)}")
        print(f"  验证集: {len(val_patients)}")
        
        # 创建数据集
        train_dataset = MedicalSurvivalDataset(self.config, train_patients, 'train')
        val_dataset = MedicalSurvivalDataset(self.config, val_patients, 'val')
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=min(self.config.batch_size, len(train_dataset)),
            shuffle=True,
            num_workers=min(2, os.cpu_count() // 2),
            pin_memory=True if torch.cuda.is_available() else False,
            collate_fn=medical_collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=min(self.config.batch_size, len(val_dataset)),
            shuffle=False,
            num_workers=min(2, os.cpu_count() // 2),
            pin_memory=True if torch.cuda.is_available() else False,
            collate_fn=medical_collate_fn
        )
        
        return train_loader, val_loader

    def _compute_fisher(self, data_loader, n_samples=50):
        """Compute diagonal Fisher information approximation using data_loader"""
        if float(getattr(self, 'ewc_lambda', 0.0)) <= 0:
            return
        model = self.model
        model.eval()
        fisher = {}
        for name, p in model.named_parameters():
            fisher[name] = torch.zeros_like(p.data)

        processed = 0
        for batch_idx, batch in enumerate(data_loader):
            if processed >= n_samples:
                break
            patho_feat = batch['patho_feat'].to(self.device)
            ct_feat = batch['ct_feat'].to(self.device)
            patho_mask = batch.get('patho_mask', None)
            ct_mask = batch.get('ct_mask', None)
            if patho_mask is not None:
                patho_mask = patho_mask.to(self.device)
            if ct_mask is not None:
                ct_mask = ct_mask.to(self.device)
            times = batch['time'].to(self.device)
            events = batch['event'].to(self.device)

            self.model.zero_grad()
            preds = model(patho_feat, ct_feat, training=False, patho_mask=patho_mask, ct_mask=ct_mask)
            # model may return (mu, log_sigma)
            if isinstance(preds, dict):
                risk_for_fisher = preds.get('mu')
            elif isinstance(preds, (tuple, list)) and len(preds) == 2:
                risk_for_fisher = preds[0]
            else:
                risk_for_fisher = preds
            loss = SurvivalLosses.cox_loss(risk_for_fisher, times, events)
            loss.backward()

            for name, p in model.named_parameters():
                if p.grad is not None:
                    fisher[name] += (p.grad.detach() ** 2)

            processed += 1

        if processed > 0:
            for name in fisher:
                fisher[name] /= float(processed)

        # store
        self.fisher = {k: v.detach().clone() for k, v in fisher.items()}
        self.params_star = {n: p.data.detach().clone() for n, p in self.model.named_parameters()}
        model.train()

    def _ewc_penalty(self):
        if float(getattr(self, 'ewc_lambda', 0.0)) <= 0:
            return torch.tensor(0.0, device=self.device)
        if self.fisher is None or self.params_star is None:
            return torch.tensor(0.0, device=self.device)

        loss = torch.tensor(0.0, device=self.device)
        for name, p in self.model.named_parameters():
            if name in self.fisher:
                f = self.fisher[name]
                ps = self.params_star[name]

                # 若维度不匹配（例如生长导致参数扩展），则安全扩展 Fisher 与 params_star
                if f.shape != p.data.shape:
                    new_f = torch.zeros_like(p.data)
                    try:
                        n_copy = min(new_f.numel(), f.numel())
                        new_f.view(-1)[:n_copy] = f.view(-1)[:n_copy].to(new_f.device)
                    except Exception:
                        pass
                    self.fisher[name] = new_f
                    f = new_f

                if ps.shape != p.data.shape:
                    new_ps = p.data.detach().clone()
                    try:
                        n_copy = min(new_ps.numel(), ps.numel())
                        new_ps.view(-1)[:n_copy] = ps.view(-1)[:n_copy].to(new_ps.device)
                    except Exception:
                        pass
                    self.params_star[name] = new_ps
                    ps = new_ps

                loss = loss + (f * (p - ps).pow(2)).sum()

        return 0.5 * self.ewc_lambda * loss

    def _local_warmup(self, model_obj, warmup_steps=5, warmup_lr_multiplier=5.0, warmup_loader=None):
        """对新采纳的模型在小数据上做短期局部 warm-up 以适配新参数。"""
        try:
            model_obj.train()
            # 使用独立优化器以快速调整新参数
            warm_lr = float(self.lr) * float(warmup_lr_multiplier)
            optim_w = optim.AdamW(model_obj.parameters(), lr=warm_lr, weight_decay=self.weight_decay)

            steps_done = 0
            for step in range(int(warmup_steps)):
                # 获取一个小批次用于 warmup：优先使用外部提供的 loader，否则使用记忆回放
                batch = None
                if warmup_loader is not None:
                    try:
                        for b in warmup_loader:
                            batch = b
                            break
                    except Exception:
                        batch = None

                if batch is None:
                    replay = self.memory.sample(min(self.replay_batch_size, 8))
                    if replay is None:
                        break
                    if len(replay) == 3:
                        feats_r, times_r, events_r = replay
                        mus_r = None
                        logs_r = None
                    else:
                        feats_r, times_r, events_r, mus_r, logs_r = replay
                    # split features
                    p_dim = getattr(self.config, 'pathway_feature_dim', 1024)
                    patho_r = feats_r[:, :p_dim].to(self.device)
                    ct_r = feats_r[:, p_dim: p_dim + getattr(self.config, 'ct_feature_dim', 512)].to(self.device)
                    times_r = times_r.to(self.device)
                    events_r = events_r.to(self.device)
                    batch = {'patho_feat': patho_r, 'ct_feat': ct_r, 'time': times_r, 'event': events_r}

                # 执行一步 warmup
                try:
                    optim_w.zero_grad()
                    patho = batch['patho_feat'].to(self.device)
                    ct = batch['ct_feat'].to(self.device)
                    times = batch['time'].to(self.device)
                    events = batch['event'].to(self.device)
                    preds = model_obj(patho, ct, training=True, epoch=0)
                    if isinstance(preds, dict):
                        mu_w = preds.get('mu')
                    elif isinstance(preds, (tuple, list)) and len(preds) == 2:
                        mu_w, _ = preds
                    else:
                        mu_w = preds
                    loss_w = SurvivalLosses.cox_loss(mu_w, times, events)
                    loss_w.backward()
                    torch.nn.utils.clip_grad_norm_(model_obj.parameters(), max_norm=1.0)
                    optim_w.step()
                    steps_done += 1
                except Exception:
                    break

            if steps_done > 0:
                print(f"🔧 局部 warm-up 完成: {steps_done} steps (lr x{warmup_lr_multiplier})")
        except Exception as e:
            print(f"⚠️ 局部 warm-up 失败: {e}")

    def get_meta_weights(self, epoch):
        """简单元控制器权重调度：返回 (alpha, beta, gamma)
        alpha: 生存损失权重
        beta: 结构正则/EWC 权重
        gamma: 不确定性 NLL 权重
        """
        total = float(self.total_epochs) if self.total_epochs is not None and self.total_epochs > 0 else 100.0
        t = float(epoch) / max(1.0, (total - 1.0))
        alpha = 1.0
        # 随训练推进稍微增加结构正则权重
        beta = 0.01 + 0.09 * t
        # 不确定性权重从中等值逐步降低以鼓励收敛
        gamma = 0.5 * (1.0 - t) + 0.1
        return alpha, beta, gamma
    
    def train_epoch(self, train_loader, optimizer, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        all_risk_scores = []
        all_times = []
        all_events = []
        
        for batch_idx, batch in enumerate(train_loader):
            # 获取数据
            patho_feat = batch['patho_feat'].to(self.device)
            ct_feat = batch['ct_feat'].to(self.device)
            patho_mask = batch.get('patho_mask', None)
            ct_mask = batch.get('ct_mask', None)
            if patho_mask is not None:
                patho_mask = patho_mask.to(self.device)
            if ct_mask is not None:
                ct_mask = ct_mask.to(self.device)
            times = batch['time'].to(self.device)
            events = batch['event'].to(self.device)
            
            
            # 清零梯度
            optimizer.zero_grad()

            # 前向传播 -> 期望返回 (mu, log_sigma) 或 单张量 mu
            preds = self.model(
                patho_feat,
                ct_feat,
                training=True,
                epoch=epoch,
                patho_mask=patho_mask,
                ct_mask=ct_mask
            )
            if isinstance(preds, dict):
                mu = preds.get('mu')
                log_sigma = preds.get('log_sigma', torch.full_like(mu, -6.0))
                deephit_logits = preds.get('deephit_logits')
                coxtime_log_h = preds.get('coxtime_log_h')
            elif isinstance(preds, (tuple, list)) and len(preds) == 2:
                mu, log_sigma = preds
                deephit_logits = None
                coxtime_log_h = None
            else:
                mu = preds
                log_sigma = torch.full_like(mu, -6.0)
                deephit_logits = None
                coxtime_log_h = None

            

            # 计算 Cox 生存损失（以 mu 作为风险分数）
            cox = SurvivalLosses.cox_loss(mu, times, events)
            # 关闭不确定性 NLL
            uncertainty_loss = torch.tensor(0.0, device=self.device)

            # EWC/结构正则项
            ewc_term = self._ewc_penalty()

            align_loss = None
            consistency_loss = None

            # 元控制器动态权重
            alpha, beta, gamma = self.get_meta_weights(epoch)

            # 多任务损失
            deephit_loss = None
            coxtime_loss = None
            if coxtime_log_h is not None:
                coxtime_loss = SurvivalLosses.coxtime_loss(
                    coxtime_log_h, times, events, num_bins=getattr(self.config, 'time_bins', 20)
                )

            # 汇总损失
            loss = alpha * cox + gamma * uncertainty_loss + beta * ewc_term
            if coxtime_loss is not None:
                loss = loss + float(getattr(self.config, 'coxtime_weight', 0.3)) * coxtime_loss

            # 反向传播（启用 anomaly 检测以定位可能的 in-place 修改）
            torch.autograd.set_detect_anomaly(True)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 更新参数
            optimizer.step()
            
            # 更新知识系统 - 延后结构变更到 epoch 级别的安全点
            with torch.no_grad():
                confidence = torch.sigmoid(torch.abs(mu))
                # model.update_knowledge_systems(expect predictions, targets, confidence)
                self.model.update_knowledge_systems(mu, times, confidence)
            
            # 记录
            total_loss += loss.item()
            if deephit_logits is not None and coxtime_log_h is not None:
                risk_deephit = SurvivalLosses.risk_from_deephit(
                    deephit_logits.detach(), times, num_bins=getattr(self.config, 'time_bins', 20)
                )
                risk_coxtime = SurvivalLosses.risk_from_coxtime(
                    coxtime_log_h.detach(), times, num_bins=getattr(self.config, 'time_bins', 20)
                )
                w_mu = float(getattr(self.config, 'ensemble_mu_weight', 0.5))
                w_dh = float(getattr(self.config, 'ensemble_deephit_weight', 0.25))
                w_ct = float(getattr(self.config, 'ensemble_coxtime_weight', 0.25))
                risk_ens = w_mu * mu.detach() + w_dh * risk_deephit + w_ct * risk_coxtime
                all_risk_scores.append(risk_ens)
            else:
                all_risk_scores.append(mu.detach())
            all_times.append(times)
            all_events.append(events)
            
            # 只打印第一个batch的详细信息
            # 只打印第一个batch的详细信息
            if batch_idx == 0:
                pass
        
        # 计算C-index
        if all_risk_scores:
            all_risk_scores = torch.cat(all_risk_scores)
            all_times = torch.cat(all_times)
            all_events = torch.cat(all_events)
            cindex = SurvivalLosses.concordance_index(all_risk_scores, all_times, all_events)
        else:
            cindex = 0.5
        
        avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0.0
        
        return avg_loss, cindex

    def evaluate_with_model(self, model_obj, val_loader):
        """使用指定的 model_obj 在 val_loader 上评估（不修改训练器的主模型）。"""
        model_obj.eval()
        total_loss = 0.0
        all_risk_scores = []
        all_times = []
        all_events = []
        with torch.no_grad():
            for batch in val_loader:
                patho_feat = batch['patho_feat'].to(self.device)
                ct_feat = batch['ct_feat'].to(self.device)
                patho_mask = batch.get('patho_mask', None)
                ct_mask = batch.get('ct_mask', None)
                if patho_mask is not None:
                    patho_mask = patho_mask.to(self.device)
                if ct_mask is not None:
                    ct_mask = ct_mask.to(self.device)
                times = batch['time'].to(self.device)
                events = batch['event'].to(self.device)
                # 前向
                preds = model_obj(
                    patho_feat,
                    ct_feat,
                    training=False,
                    patho_mask=patho_mask,
                    ct_mask=ct_mask
                )
                if isinstance(preds, dict):
                    mu_p = preds.get('mu')
                    loss = SurvivalLosses.cox_loss(mu_p, times, events)
                    deephit_logits = preds.get('deephit_logits')
                    coxtime_log_h = preds.get('coxtime_log_h')
                    if deephit_logits is not None and coxtime_log_h is not None:
                        risk_deephit = SurvivalLosses.risk_from_deephit(
                            deephit_logits, times, num_bins=getattr(self.config, 'time_bins', 20)
                        )
                        risk_coxtime = SurvivalLosses.risk_from_coxtime(
                            coxtime_log_h, times, num_bins=getattr(self.config, 'time_bins', 20)
                        )
                        w_mu = float(getattr(self.config, 'ensemble_mu_weight', 0.5))
                        w_dh = float(getattr(self.config, 'ensemble_deephit_weight', 0.25))
                        w_ct = float(getattr(self.config, 'ensemble_coxtime_weight', 0.25))
                        risk_ens = w_mu * mu_p + w_dh * risk_deephit + w_ct * risk_coxtime
                        all_risk_scores.append(risk_ens.cpu())
                    else:
                        all_risk_scores.append(mu_p.cpu())
                elif isinstance(preds, (tuple, list)) and len(preds) == 2:
                    mu_p, _ = preds
                    loss = SurvivalLosses.cox_loss(mu_p, times, events)
                    all_risk_scores.append(mu_p.cpu())
                else:
                    loss = SurvivalLosses.cox_loss(preds, times, events)
                    all_risk_scores.append(preds.cpu())
                total_loss += loss.item()
                all_times.append(times.cpu())
                all_events.append(events.cpu())

        if all_risk_scores:
            all_risk_scores = torch.cat(all_risk_scores)
            all_times = torch.cat(all_times)
            all_events = torch.cat(all_events)
            cindex = SurvivalLosses.concordance_index(all_risk_scores, all_times, all_events)
        else:
            cindex = 0.5

        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        return avg_loss, cindex, None
    
    def evaluate(self, val_loader):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        all_risk_scores = []
        all_times = []
        all_events = []
        all_patient_ids = []
        
        with torch.no_grad():
            for batch in val_loader:
                # 获取数据
                patho_feat = batch['patho_feat'].to(self.device)
                ct_feat = batch['ct_feat'].to(self.device)
                patho_mask = batch.get('patho_mask', None)
                ct_mask = batch.get('ct_mask', None)
                if patho_mask is not None:
                    patho_mask = patho_mask.to(self.device)
                if ct_mask is not None:
                    ct_mask = ct_mask.to(self.device)
                times = batch['time'].to(self.device)
                events = batch['event'].to(self.device)
                patient_ids = batch['patient_id']
                
                # 前向传播
                preds = self.model(
                    patho_feat,
                    ct_feat,
                    training=False,
                    patho_mask=patho_mask,
                    ct_mask=ct_mask
                )
                if isinstance(preds, dict):
                    mu_p = preds.get('mu')
                    deephit_logits = preds.get('deephit_logits')
                    coxtime_log_h = preds.get('coxtime_log_h')
                    if deephit_logits is not None and coxtime_log_h is not None:
                        risk_deephit = SurvivalLosses.risk_from_deephit(
                            deephit_logits, times, num_bins=getattr(self.config, 'time_bins', 20)
                        )
                        risk_coxtime = SurvivalLosses.risk_from_coxtime(
                            coxtime_log_h, times, num_bins=getattr(self.config, 'time_bins', 20)
                        )
                        w_mu = float(getattr(self.config, 'ensemble_mu_weight', 0.5))
                        w_dh = float(getattr(self.config, 'ensemble_deephit_weight', 0.25))
                        w_ct = float(getattr(self.config, 'ensemble_coxtime_weight', 0.25))
                        risk_scores = w_mu * mu_p + w_dh * risk_deephit + w_ct * risk_coxtime
                    else:
                        risk_scores = mu_p
                elif isinstance(preds, (tuple, list)) and len(preds) == 2:
                    mu_p, _ = preds
                    risk_scores = mu_p
                else:
                    risk_scores = preds
                # 计算损失
                loss = SurvivalLosses.cox_loss(risk_scores, times, events)
                total_loss += loss.item()
                
                # 记录
                all_risk_scores.append(risk_scores.cpu())
                all_times.append(times.cpu())
                all_events.append(events.cpu())
                all_patient_ids.extend(patient_ids)
        
        # 计算C-index
        if all_risk_scores:
            all_risk_scores = torch.cat(all_risk_scores)
            all_times = torch.cat(all_times)
            all_events = torch.cat(all_events)
            cindex = SurvivalLosses.concordance_index(all_risk_scores, all_times, all_events)
        else:
            cindex = 0.5
        
        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        
        # 收集预测结果
        predictions = {
            'patient_ids': all_patient_ids,
            'risk_preds': all_risk_scores.numpy(),
            'survival_times': all_times.numpy(),
            'survival_status': all_events.numpy()
        }
        
        return avg_loss, cindex, predictions
    
    def train(self, epochs=100):
        """主训练循环"""
        print(f"\n开始高级生存分析训练: {self.model_name}")
        
        # 准备数据
        train_loader, val_loader = self.prepare_datasets()
        self.model = self.model.to(self.device)
        
        # 记录总epoch数以供 meta 权重计算
        self.total_epochs = epochs
        # 优化器
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999)
        )
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=10, verbose=True
        )
        
        # 训练循环
        best_cindex = 0.0
        patience_counter = 0
        # 延长早停耐心以便观察生长/分裂效果
        patience = 40
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("=" * 60)
            
            # 训练
            train_loss, train_cindex = self.train_epoch(train_loader, optimizer, epoch)
            
            # 验证
            val_loss, val_cindex, predictions = self.evaluate(val_loader)

            # 更新学习率
            scheduler.step(val_cindex)
            
            # 获取网络统计
            stats = self.model.get_network_statistics()
            
            # 更新历史
            self.history['epochs'].append(epoch)
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_cindex'].append(train_cindex)
            self.history['val_cindex'].append(val_cindex)
            self.history['neurons_patho'].append(stats['patho_network']['total_neurons'])
            self.history['neurons_ct'].append(stats['ct_network']['total_neurons'])
            self.history['connections_patho'].append(stats['patho_network']['total_connections'])
            self.history['connections_ct'].append(stats['ct_network']['total_connections'])
            self.history['knowledge_reward'].append(
                stats['patho_network']['knowledge_reward_mean']
            )
            
            # 保存最佳模型
            if val_cindex > best_cindex:
                best_cindex = val_cindex
                self.history['best_epoch'] = epoch
                patience_counter = 0
                
                # 保存模型
                model_path = f'best_{self.model_name.lower().replace(" ", "_")}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_cindex': val_cindex,
                    'history': self.history,
                    'predictions': predictions,
                    'stats': stats
                }, model_path)
                
                print(
                    f"💾 保存最佳模型到 {model_path} | "
                    f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                    f"train_cindex={train_cindex:.4f}, val_cindex={val_cindex:.4f}"
                )
                # 当验证性能提升时，计算 Fisher 并保护当前权重（EWC）
                if float(getattr(self, 'ewc_lambda', 0.0)) > 0:
                    try:
                        print("💡 计算 Fisher 信息用于 EWC 巩固（使用训练数据子集）")
                        self._compute_fisher(train_loader, n_samples=20)
                    except Exception as e:
                        print(f"⚠️ 计算 Fisher 失败: {e}")
            else:
                patience_counter += 1
            
            # 显示统计信息
            print(
                f"训练统计 | train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                f"train_cindex={train_cindex:.4f}, val_cindex={val_cindex:.4f}, "
                f"best_val_cindex={best_cindex:.4f} (epoch {self.history['best_epoch']})"
            )
            
            # 提前停止（已禁用 — 我们改为始终等待收敛并在收敛后才应用结构变更/回滚以避免频繁中断）
            # if patience_counter >= patience and epoch >= 20:
            #     print(f"\n提前停止: 验证C-index连续{patience}个epoch未提升")
            #     break
        
        # 最终统计
        self.history['best_val_cindex'] = best_cindex
        
        print(f"\n训练完成!")
        print(f"最佳验证C-index: {best_cindex:.4f}")
        print(f"最终网络规模:")
        print(f"  病理网络: {self.history['neurons_patho'][-1]}神经元, {self.history['connections_patho'][-1]}连接")
        print(f"  CT网络: {self.history['neurons_ct'][-1]}神经元, {self.history['connections_ct'][-1]}连接")
        
        # 绘制训练曲线
        self.plot_training_curves()
        
        return best_cindex
    
    def plot_training_curves(self):
        """绘制训练曲线"""
        if len(self.history['epochs']) == 0:
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        epochs = self.history['epochs']
        
        # 损失曲线
        ax1 = axes[0, 0]
        ax1.plot(epochs, self.history['train_loss'], label='训练损失', marker='o', markersize=3)
        ax1.plot(epochs, self.history['val_loss'], label='验证损失', marker='s', markersize=3)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('损失')
        ax1.set_title('训练和验证损失')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # C-index曲线
        ax2 = axes[0, 1]
        ax2.plot(epochs, self.history['train_cindex'], label='训练C-index', marker='o', markersize=3)
        ax2.plot(epochs, self.history['val_cindex'], label='验证C-index', marker='s', markersize=3)
        ax2.axhline(y=self.history['best_val_cindex'], color='r', linestyle='--',
                   label=f'最佳C-index: {self.history["best_val_cindex"]:.4f}')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('C-index')
        ax2.set_title('训练和验证C-index')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 神经元增长曲线
        ax3 = axes[0, 2]
        ax3.plot(epochs, self.history['neurons_patho'], label='病理神经元', marker='^', markersize=3)
        ax3.plot(epochs, self.history['neurons_ct'], label='CT神经元', marker='v', markersize=3)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('神经元数量')
        ax3.set_title('神经元增长')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 连接增长曲线
        ax4 = axes[1, 0]
        ax4.plot(epochs, self.history['connections_patho'], label='病理连接', marker='^', markersize=3)
        ax4.plot(epochs, self.history['connections_ct'], label='CT连接', marker='v', markersize=3)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('连接数量')
        ax4.set_title('连接增长')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 知识奖励曲线
        ax5 = axes[1, 1]
        ax5.plot(epochs, self.history['knowledge_reward'], label='知识奖励', marker='o', markersize=3, color='purple')
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('平均奖励')
        ax5.set_title('知识奖励演化')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 性能总结
        ax6 = axes[1, 2]
        summary_text = (
            f'最佳验证C-index: {self.history["best_val_cindex"]:.4f}\n'
            f'最佳epoch: {self.history["best_epoch"]}\n'
            f'最终病理神经元: {self.history["neurons_patho"][-1]}\n'
            f'最终CT神经元: {self.history["neurons_ct"][-1]}\n'
            f'最终总神经元: {self.history["neurons_patho"][-1] + self.history["neurons_ct"][-1]}\n'
            f'训练epoch数: {len(epochs)}'
        )
        ax6.text(0.5, 0.5, summary_text, transform=ax6.transAxes,
                horizontalalignment='center', verticalalignment='center',
                fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        ax6.set_title('训练总结')
        ax6.axis('off')
        
        plt.suptitle(f'{self.model_name} - 训练曲线和统计', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.model_name.lower().replace(" ", "_")}_training_curves.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"📊 训练曲线已保存")

# ==================== 主函数 ====================
if __name__ == "__main__":
    print("自组织增量学习医学生存分析预测系统 - 完整复杂版")
    print("=" * 70)
    print("核心创新:")
    print("  1. Swin式局部/移位映射")
    print("  2. 动态小世界GAT与可学习衰减")
    print("  3. 柱级/区域级融合 + 注意力池化")
    print("  4. 跨模态Transformer融合与残差")
    print("=" * 70)
    print("数据来源:")
    print("  1. 病理切片特征 (CLAM提取)")
    print("  2. CT影像特征")
    print("  3. 临床生存数据")
    print("=" * 70)
    
    set_seed(2026)
    
    # 创建医学数据集配置
    medical_config = MedicalDatasetConfig()
    
    # 创建自组织网络配置
    class SwarmConfig:
        def __init__(self):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # 小世界/消息传递配置
            self.message_passing_iterations = 3
            self.sw_rewire_prob = 0.3
            # Swin式窗口/移位与柱级配置
            self.swin_window_size = 8
            self.swin_shift_size = 4
            self.swin_embed_dim = 64
            self.column_size = 16
            self.column_knn = 8
            # GATv2 配置
            self.gat_heads = 4
            self.use_pos_enc = True
            # 纵向堆叠层数
            self.encoder_layers = 2
            # 测试短跑 epoch（开发时用），如需长训练可配置为更大值
            self.test_epochs = 120
    
    swarm_config = SwarmConfig()

    # 快速验证模式：python swarm_experiment.py quick
    if len(sys.argv) > 1 and sys.argv[1] == 'quick':
        swarm_config.test_epochs = 3
        print("🚀 快速模式启用: test_epochs=3")
    
    # 新架构配置与模型
    proto_cfg = ProtoSOINNConfig()
    model = PrototypeSOINNSurvivalNet(proto_cfg)
    trainer = PrototypeSOINNTrainer(model, proto_cfg)
    
    # 训练模型
    print("\n" + "="*70)
    print("开始训练自组织生存分析网络...")
    print("="*70)
    
    start_time = time.time()

    # 两阶段训练
    try:
        train_loader, val_loader = AdvancedSurvivalTrainer(model=None, config=medical_config).prepare_datasets()
        trainer.pretrain(train_loader, epochs=proto_cfg.pretrain_epochs, val_loader=val_loader)
        trainer.finetune(train_loader, epochs=proto_cfg.finetune_epochs, val_loader=val_loader)
    except Exception as e:
        print(f"训练过程中发生异常: {e}")
        traceback.print_exc()

    training_time = time.time() - start_time
    print(f"\n训练完成! 总用时: {training_time:.1f}秒")
    print("\n🎉 多模态原型-SOINN生存分析系统已完成!")