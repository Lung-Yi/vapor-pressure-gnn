# Pc 实现 - 最终完成步骤

## ✅ 已完成的修改（约 80%）

1. ✅ 所有配置文件（data.yaml, training.yaml, model.yaml）
2. ✅ 配置加载类（config.py）- 添加 PcHeadConfig
3. ✅ 数据工具（utils.py）- load_critical_pressure_data, merge_datasets 更新
4. ✅ 数据集类（dataset.py）- 完整的 Pc 支持
5. ✅ 输出头（output_heads.py）- CriticalPressureHead 类
6. ✅ Wagner 方程（wagner.py）- 使用 ln(Pc) 计算
7. ✅ 主模型（vapor_pressure_model.py）- 添加 pc_head 和调用
8. ✅ 数据导出（data/__init__.py）

## 🔧 还需完成的修改（约 20%）

### 1. 损失函数 (`training/losses.py`)

在 `MultiTaskLoss` 类中添加 Pc 损失：

```python
class MultiTaskLoss(nn.Module):
    """Combined loss function for critical temperature, critical pressure, and vapor pressure."""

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
        # Critical temperature loss (masked)
        if has_tc.any():
            loss_tc = F.mse_loss(pred_tc[has_tc], true_tc[has_tc], reduction=self.reduction)
            n_tc = has_tc.sum().item()
        else:
            loss_tc = torch.tensor(0.0, device=pred_tc.device)
            n_tc = 0

        # Critical pressure loss (masked) - 添加
        if has_pc.any():
            loss_pc = F.mse_loss(pred_pc[has_pc], true_pc[has_pc], reduction=self.reduction)
            n_pc = has_pc.sum().item()
        else:
            loss_pc = torch.tensor(0.0, device=pred_pc.device)
            n_pc = 0

        # Vapor pressure loss
        loss_vp = F.mse_loss(pred_vp, true_vp, reduction=self.reduction)

        # Combined loss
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

### 2. 评估指标 (`training/metrics.py`)

#### 更新 `compute_task_metrics`:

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
    """Compute metrics for all three tasks."""
    metrics = {}

    # Critical temperature metrics
    tc_metrics = compute_metrics(pred_tc, true_tc, mask=has_tc, prefix="tc_")
    metrics.update(tc_metrics)

    # Critical pressure metrics - 添加
    pc_metrics = compute_metrics(pred_pc, true_pc, mask=has_pc, prefix="pc_")
    metrics.update(pc_metrics)

    # Vapor pressure metrics
    vp_metrics = compute_metrics(pred_vp, true_vp, mask=None, prefix="vp_")
    metrics.update(vp_metrics)

    return metrics
```

#### 更新 `MetricsTracker`:

```python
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
        pred_tc: Tensor,
        true_tc: Tensor,
        pred_pc: Tensor,  # 添加
        true_pc: Tensor,  # 添加
        pred_vp: Tensor,
        true_vp: Tensor,
        has_tc: Tensor,
        has_pc: Tensor,  # 添加
    ):
        self.pred_tc_list.append(pred_tc.detach().cpu())
        self.true_tc_list.append(true_tc.detach().cpu())
        self.pred_pc_list.append(pred_pc.detach().cpu())  # 添加
        self.true_pc_list.append(true_pc.detach().cpu())  # 添加
        self.pred_vp_list.append(pred_vp.detach().cpu())
        self.true_vp_list.append(true_vp.detach().cpu())
        self.has_tc_list.append(has_tc.detach().cpu())
        self.has_pc_list.append(has_pc.detach().cpu())  # 添加

    def compute(self) -> Dict[str, float]:
        if len(self.pred_tc_list) == 0:
            return {}

        # Concatenate all batches
        pred_tc = torch.cat(self.pred_tc_list)
        true_tc = torch.cat(self.true_tc_list)
        pred_pc = torch.cat(self.pred_pc_list)  # 添加
        true_pc = torch.cat(self.true_pc_list)  # 添加
        pred_vp = torch.cat(self.pred_vp_list)
        true_vp = torch.cat(self.true_vp_list)
        has_tc = torch.cat(self.has_tc_list)
        has_pc = torch.cat(self.has_pc_list)  # 添加

        # Compute metrics
        metrics = compute_task_metrics(
            pred_tc, true_tc,
            pred_pc, true_pc,  # 添加
            pred_vp, true_vp,
            has_tc, has_pc  # 添加
        )

        return metrics
```

### 3. 训练器 (`training/trainer.py`)

#### 更新 `_create_optimizer` 方法中的损失函数初始化：

在 `__init__` 方法中找到：
```python
# Setup loss function
self.criterion = MultiTaskLoss(
    weight_tc=config.loss.weight_tc,
    weight_vp=config.loss.weight_vp,
)
```

改为：
```python
# Setup loss function
self.criterion = MultiTaskLoss(
    weight_tc=config.loss.weight_tc,
    weight_pc=config.loss.weight_pc,  # 添加
    weight_vp=config.loss.weight_vp,
)
```

#### 更新 `train_epoch` 方法：

在 forward 后的损失计算部分：
```python
# Compute loss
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

# ... 在 metrics_tracker.update 中也添加相同的参数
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

#### 更新 `validate` 方法（同样的修改）：

```python
# 在 validate() 中也做相同的修改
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

#### 更新日志输出（在 `train` 方法中）：

```python
logger.info(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
logger.info(f"  LR: {current_lr:.6f}")
logger.info(f"  Train Loss: {train_metrics['loss']:.4f}")
logger.info(f"  Val Loss: {val_metrics['loss']:.4f}")
logger.info(f"  Train VP MAE: {train_metrics.get('vp_mae', float('nan')):.4f}")
logger.info(f"  Val VP MAE: {val_metrics.get('vp_mae', float('nan')):.4f}")
logger.info(f"  Train Tc MAE: {train_metrics.get('tc_mae', float('nan')):.4f}")
logger.info(f"  Val Tc MAE: {val_metrics.get('tc_mae', float('nan')):.4f}")
logger.info(f"  Train Pc MAE: {train_metrics.get('pc_mae', float('nan')):.4f}")  # 添加
logger.info(f"  Val Pc MAE: {val_metrics.get('pc_mae', float('nan')):.4f}")  # 添加
```

### 4. 训练脚本 (`scripts/train.py`)

在数据集创建部分添加 pc_file 参数：

```python
train_dataset = VaporPressureDataset(
    root=data_config.paths.processed_dir,
    vp_file=data_config.paths.vapor_pressure,
    tc_file=data_config.paths.critical_temperature,
    pc_file=data_config.paths.critical_pressure,  # 添加这一行
    split="train",
    train_frac=data_config.split.train,
    val_frac=data_config.split.val,
    test_frac=data_config.split.test,
    random_seed=data_config.split.random_seed,
    vp_columns=data_config.columns.vapor_pressure,
    tc_columns=data_config.columns.critical_temperature,
    pc_columns=data_config.columns.critical_pressure,  # 添加这一行
    force_reload=args.force_reload,
)

val_dataset = VaporPressureDataset(
    root=data_config.paths.processed_dir,
    vp_file=data_config.paths.vapor_pressure,
    tc_file=data_config.paths.critical_temperature,
    pc_file=data_config.paths.critical_pressure,  # 添加这一行
    split="val",
    train_frac=data_config.split.train,
    val_frac=data_config.split.val,
    test_frac=data_config.split.test,
    random_seed=data_config.split.random_seed,
    vp_columns=data_config.columns.vapor_pressure,
    tc_columns=data_config.columns.critical_temperature,
    pc_columns=data_config.columns.critical_pressure,  # 添加这一行
)
```

## ✅ 完成检查清单

完成上述修改后，请按以下顺序测试：

1. [ ] 导入模块测试
   ```python
   from vapor_pressure_gnn import VaporPressureGNN, VaporPressureDataset
   from vapor_pressure_gnn.utils import load_model_config, load_training_config, load_data_config
   ```

2. [ ] 配置加载测试
   ```python
   model_config = load_model_config('configs/model.yaml')
   assert hasattr(model_config, 'pc_head')

   training_config = load_training_config('configs/training.yaml')
   assert hasattr(training_config.loss, 'weight_pc')

   data_config = load_data_config('configs/data.yaml')
   assert hasattr(data_config.paths, 'critical_pressure')
   ```

3. [ ] 模型初始化测试
   ```python
   model = VaporPressureGNN(model_config)
   assert hasattr(model, 'pc_head')
   ```

4. [ ] 准备测试数据（critical_pressure.csv）
   ```csv
   smiles,critical_pressure
   CCO,3.816
   CCCO,3.689
   ```

5. [ ] 数据加载测试
   ```python
   from vapor_pressure_gnn.data import load_critical_pressure_data
   pc_df = load_critical_pressure_data('data/critical_pressure.csv')
   print(pc_df.head())
   ```

6. [ ] 完整训练测试
   ```bash
   python scripts/train.py \
       --model-config configs/model.yaml \
       --training-config configs/training.yaml \
       --data-config configs/data.yaml \
       --output-dir checkpoints/test_pc
   ```

## 🎯 验证标准

训练成功后应该看到：
- ✅ 三个损失值：train_tc_loss, train_pc_loss, train_vp_loss
- ✅ 三组指标：tc_mae/tc_rmse/tc_r2, pc_mae/pc_rmse/pc_r2, vp_mae/vp_rmse/vp_r2
- ✅ 模型输出包含 'critical_pressure' 键
- ✅ Wagner 方程使用 ln(Pc) 进行计算

## 📊 预期性能指标

根据规格要求：
- Critical temperature (Tc): MAE < 20 K, R² > 0.9
- Critical pressure (ln(Pc)): MAE < 0.3, R² > 0.9
- Vapor pressure (ln(P)): MAE < 0.5, R² > 0.9

## 🐛 常见问题

**Q: 训练时出现 KeyError: 'critical_pressure'**
- 检查数据集是否正确加载了 pc_file
- 检查 batch 中是否包含 critical_pressure 字段

**Q: 损失函数报错维度不匹配**
- 确保所有 pred/true tensors 都被 squeeze()
- 检查 has_pc mask 是否正确

**Q: Wagner 方程报错**
- 确保 critical_pressure 参数被正确传递
- 检查 ln_Pc 不是 NaN

完成所有修改后，Pc 预测功能即可完整运行！
