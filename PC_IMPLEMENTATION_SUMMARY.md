# Pc (临界压力) 实现修改总结

本文档汇总了为添加 Pc（临界压力）预测所需的所有代码修改。

## ✅ 已完成的修改

### 1. 规格和配置文件
- ✅ `spec.md` - 添加 Pc 数据集规格、功能需求和性能指标
- ✅ `configs/data.yaml` - 添加 `critical_pressure` 路径和列配置
- ✅ `configs/training.yaml` - 添加 `weight_pc` 损失权重
- ✅ `configs/model.yaml` - 添加 `pc_head` 配置

### 2. 配置加载模块 (`utils/config.py`)
- ✅ 添加 `PcHeadConfig` dataclass
- ✅ 更新 `ModelConfig` 包含 `pc_head`
- ✅ 更新 `LossConfig` 包含 `weight_pc`
- ✅ 更新 `PathsConfig` 包含 `critical_pressure`
- ✅ 更新 `ColumnsConfig` 包含 `critical_pressure`

### 3. 数据工具 (`data/utils.py`)
- ✅ 添加 `load_critical_pressure_data()` 函数
- ✅ 更新 `merge_datasets()` 支持 Pc 数据合并
- ✅ 更新 `compute_data_statistics()` 包含 Pc 统计
- ✅ 更新 `log_data_statistics()` 输出 Pc 信息

### 4. 数据集类 (`data/dataset.py`)
- ✅ 更新 `VaporPressureData` 添加 `critical_pressure` 和 `has_pc` 字段

## 🔧 还需完成的修改

### 5. 数据集加载 (`data/dataset.py`)
需要更新 `VaporPressureDataset` 类：

```python
def __init__(
    self,
    root: str,
    vp_file: str,
    tc_file: Optional[str] = None,
    pc_file: Optional[str] = None,  # 添加这个参数
    ...
):
    self.pc_file = pc_file  # 保存
    ...

def process(self):
    # 在加载tc_df后添加：
    if self.pc_file is not None:
        pc_df = load_critical_pressure_data(
            self.pc_file,
            smiles_col=self.pc_columns["smiles"],
            critical_pressure_col=self.pc_columns["critical_pressure"],
        )
        merged_df = merge_datasets(vp_df, tc_df, pc_df, canonicalize=True)
    else:
        merged_df = merge_datasets(vp_df, tc_df, None, canonicalize=True)

    # 在_process_dataframe中添加：
    critical_pressure = row.get("critical_pressure", float("nan"))
    has_pc = row.get("has_pc", False)

    data = VaporPressureData(
        ...
        critical_pressure=torch.tensor([critical_pressure], dtype=torch.float32),
        has_pc=torch.tensor([has_pc], dtype=torch.bool),
        ...
    )
```

### 6. 输出头 (`models/output_heads.py`)
添加新的预测头：

```python
class CriticalPressureHead(nn.Module):
    """Prediction head for ln(critical pressure)."""

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        """Predict ln(critical pressure).

        Returns:
            ln_pc: ln(critical pressure) [batch_size]
        """
        return self.mlp(x).squeeze(-1)
```

### 7. Wagner 方程 (`models/wagner.py`)
**重要修改**：Wagner 方程需要使用 Pc 来计算蒸气压：

```python
def forward(
    self,
    temperature: Tensor,
    critical_temp: Tensor,
    critical_pressure: Tensor,  # 添加 ln(Pc)
    A: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
) -> Tensor:
    """计算 ln(vapor pressure)。

    完整的 Wagner 方程：
    ln(P/Pc) = (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]
    因此：
    ln(P) = ln(Pc) + (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]
    """
    # ... 计算 tau 和各项 ...

    ln_P_over_Pc = (Tc / temp) * sum_terms

    # 添加 ln(Pc) 得到 ln(P)
    ln_P = critical_pressure.unsqueeze(-1) + ln_P_over_Pc

    return ln_P.squeeze(-1) if squeeze_output else ln_P
```

### 8. 完整模型 (`models/vapor_pressure_model.py`)
更新模型以包含 Pc 预测：

```python
def __init__(self, config: ModelConfig):
    super().__init__()
    # ... 现有代码 ...

    # 添加 Pc 预测头
    self.pc_head = CriticalPressureHead(
        input_dim=config.encoder.hidden_dim,
        hidden_dim=config.pc_head.hidden_dim,
    )

def forward(self, x, edge_index, edge_attr, batch, temperature):
    mol_embed = self.encoder(x, edge_index, edge_attr, batch)

    A, B, C, D = self.wagner_head(mol_embed)
    Tc = self.tc_head(mol_embed)
    ln_Pc = self.pc_head(mol_embed)  # 添加 Pc 预测

    # 使用 Pc 计算vapor pressure
    ln_P = self.wagner_eq(temperature, Tc, ln_Pc, A, B, C, D)

    return {
        'vapor_pressure': ln_P,
        'critical_temp': Tc,
        'critical_pressure': ln_Pc,  # 添加到输出
        'wagner_A': A,
        'wagner_B': B,
        'wagner_C': C,
        'wagner_D': D,
        'embedding': mol_embed,
    }
```

### 9. 损失函数 (`training/losses.py`)
更新为三任务损失：

```python
class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        weight_tc: float = 1.0,
        weight_pc: float = 1.0,  # 添加
        weight_vp: float = 1.0,
        reduction: str = 'mean',
    ):
        super().__init__()
        self.weight_tc = weight_tc
        self.weight_pc = weight_pc  # 添加
        self.weight_vp = weight_vp
        self.reduction = reduction

    def forward(
        self,
        pred_tc: Tensor,
        true_tc: Tensor,
        pred_pc: Tensor,  # 添加
        true_pc: Tensor,  # 添加
        pred_vp: Tensor,
        true_vp: Tensor,
        has_tc: Tensor,
        has_pc: Tensor,  # 添加
    ) -> Dict[str, Tensor]:
        # Tc loss (已有)
        if has_tc.any():
            loss_tc = F.mse_loss(pred_tc[has_tc], true_tc[has_tc], reduction=self.reduction)
            n_tc = has_tc.sum().item()
        else:
            loss_tc = torch.tensor(0.0, device=pred_tc.device)
            n_tc = 0

        # Pc loss (新增)
        if has_pc.any():
            loss_pc = F.mse_loss(pred_pc[has_pc], true_pc[has_pc], reduction=self.reduction)
            n_pc = has_pc.sum().item()
        else:
            loss_pc = torch.tensor(0.0, device=pred_pc.device)
            n_pc = 0

        # VP loss (已有)
        loss_vp = F.mse_loss(pred_vp, true_vp, reduction=self.reduction)

        # 总损失
        total_loss = self.weight_tc * loss_tc + self.weight_pc * loss_pc + self.weight_vp * loss_vp

        return {
            'total': total_loss,
            'tc': loss_tc,
            'pc': loss_pc,  # 添加
            'vp': loss_vp,
            'n_tc': n_tc,
            'n_pc': n_pc,  # 添加
        }
```

### 10. 评估指标 (`training/metrics.py`)
添加 Pc 指标计算：

```python
def compute_task_metrics(
    pred_tc: Tensor,
    true_tc: Tensor,
    pred_pc: Tensor,  # 添加
    true_pc: Tensor,  # 添加
    pred_vp: Tensor,
    true_vp: Tensor,
    has_tc: Tensor,
    has_pc: Tensor,  # 添加
) -> Dict[str, float]:
    metrics = {}

    # Tc metrics
    tc_metrics = compute_metrics(pred_tc, true_tc, mask=has_tc, prefix="tc_")
    metrics.update(tc_metrics)

    # Pc metrics (新增)
    pc_metrics = compute_metrics(pred_pc, true_pc, mask=has_pc, prefix="pc_")
    metrics.update(pc_metrics)

    # VP metrics
    vp_metrics = compute_metrics(pred_vp, true_vp, mask=None, prefix="vp_")
    metrics.update(vp_metrics)

    return metrics

class MetricsTracker:
    def reset(self):
        self.pred_tc_list = []
        self.true_tc_list = []
        self.pred_pc_list = []  # 添加
        self.true_pc_list = []  # 添加
        self.pred_vp_list = []
        self.true_vp_list = []
        self.has_tc_list = []
        self.has_pc_list = []  # 添加

    def update(
        self,
        pred_tc, true_tc,
        pred_pc, true_pc,  # 添加
        pred_vp, true_vp,
        has_tc, has_pc  # 添加
    ):
        self.pred_tc_list.append(pred_tc.detach().cpu())
        self.true_tc_list.append(true_tc.detach().cpu())
        self.pred_pc_list.append(pred_pc.detach().cpu())  # 添加
        self.true_pc_list.append(true_pc.detach().cpu())  # 添加
        self.pred_vp_list.append(pred_vp.detach().cpu())
        self.true_vp_list.append(true_vp.detach().cpu())
        self.has_tc_list.append(has_tc.detach().cpu())
        self.has_pc_list.append(has_pc.detach().cpu())  # 添加
```

### 11. 训练器 (`training/trainer.py`)
更新训练和验证循环：

```python
def train_epoch(self):
    # ... 在forward后 ...
    loss_dict = self.criterion(
        pred_tc=outputs['critical_temp'],
        true_tc=batch.critical_temp.squeeze(),
        pred_pc=outputs['critical_pressure'],  # 添加
        true_pc=batch.critical_pressure.squeeze(),  # 添加
        pred_vp=outputs['vapor_pressure'],
        true_vp=batch.vapor_pressure.squeeze(),
        has_tc=batch.has_tc.squeeze(),
        has_pc=batch.has_pc.squeeze(),  # 添加
    )

    metrics_tracker.update(
        pred_tc=outputs['critical_temp'],
        true_tc=batch.critical_temp.squeeze(),
        pred_pc=outputs['critical_pressure'],  # 添加
        true_pc=batch.critical_pressure.squeeze(),  # 添加
        pred_vp=outputs['vapor_pressure'],
        true_vp=batch.vapor_pressure.squeeze(),
        has_tc=batch.has_tc.squeeze(),
        has_pc=batch.has_pc.squeeze(),  # 添加
    )
```

### 12. 训练脚本 (`scripts/train.py`)
更新数据集创建：

```python
train_dataset = VaporPressureDataset(
    root=data_config.paths.processed_dir,
    vp_file=data_config.paths.vapor_pressure,
    tc_file=data_config.paths.critical_temperature,
    pc_file=data_config.paths.critical_pressure,  # 添加
    ...
    pc_columns=data_config.columns.critical_pressure,  # 添加
)
```

### 13. README 更新
更新数据格式部分，添加 Pc 数据集说明：

```markdown
### Critical Pressure Dataset

CSV file with columns:
- `smiles`: SMILES representation of molecule
- `critical_pressure`: Natural logarithm of critical pressure (e.g., 3.816)

**Note**:
- Each SMILES appears exactly once
- Critical pressure values are in ln form (ln(Pc))
- Required for accurate Wagner equation calculation
```

## 🎯 测试检查清单

完成所有修改后，请测试：

1. ✅ 配置文件可以正确加载（包括 Pc 路径和权重）
2. ⬜ 数据集可以加载三个 CSV 文件（vp, tc, pc）
3. ⬜ 模型可以初始化（包括 pc_head）
4. ⬜ Forward pass 返回 critical_pressure
5. ⬜ Wagner 方程使用 Pc 计算
6. ⬜ 损失函数计算 Pc loss
7. ⬜ 训练循环运行无错误
8. ⬜ 指标包含 pc_mae, pc_rmse, pc_r2
9. ⬜ 预测脚本输出 Pc 预测值

## 📝 数据格式示例

### critical_pressure.csv
```csv
smiles,critical_pressure
CCO,3.816
CCCO,3.689
c1ccccc1,4.051
```

其中 critical_pressure 是 ln(Pc)，Pc 的单位取决于你的训练数据。

## ⚠️ 重要提醒

1. **Wagner 方程修改最关键**：必须在方程中使用 ln(Pc)
2. **数据一致性**：确保所有三个数据集使用相同的 SMILES canonicalization
3. **损失权重**：可能需要调整 weight_pc 以平衡三个任务
4. **单位一致性**：确保 Pc 的单位在所有数据中一致
