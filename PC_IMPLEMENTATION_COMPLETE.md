# ✅ Pc Implementation - COMPLETE

## 概要 (Summary)

所有必要的修改已完成！模型现在完全支持 Critical Pressure (Pc) 的预测功能。

All necessary modifications are complete! The model now fully supports Critical Pressure (Pc) prediction.

## 📋 完成的修改清单 (Completed Modifications)

### 1. ✅ 配置文件 (Configuration Files)

#### `configs/data.yaml`
- 添加了 `critical_pressure: "data/critical_pressure.csv"` 路径
- 添加了 `critical_pressure` 列配置

#### `configs/training.yaml`
- 在 loss 部分添加了 `weight_pc: 1.0`

#### `configs/model.yaml`
- 添加了 `pc_head` 配置:
  ```yaml
  pc_head:
    hidden_dim: 128
  ```

### 2. ✅ 配置加载模块 (Config Loading Module)

#### `src/vapor_pressure_gnn/utils/config.py`
- 创建了 `PcHeadConfig` dataclass
- 更新了 `ModelConfig` 以包含 `pc_head: PcHeadConfig`
- 更新了 `LossConfig` 以包含 `weight_pc: float = 1.0`
- 更新了 `PathsConfig` 以包含 `critical_pressure` 路径
- 更新了 `ColumnsConfig` 以包含 `critical_pressure` 列

### 3. ✅ 数据工具 (Data Utilities)

#### `src/vapor_pressure_gnn/data/utils.py`
- 添加了 `load_critical_pressure_data()` 函数
- 更新了 `merge_datasets()` 以接受并合并 `pc_df` 参数
- 更新了 `compute_data_statistics()` 和 `log_data_statistics()` 以处理 Pc 数据

#### `src/vapor_pressure_gnn/data/__init__.py`
- 导出了 `load_critical_pressure_data` 函数

### 4. ✅ 数据集类 (Dataset Class)

#### `src/vapor_pressure_gnn/data/dataset.py`
- 更新了 `VaporPressureData` 以包含:
  - `critical_pressure` 字段 (ln(Pc) 值)
  - `has_pc` 掩码字段
- 更新了 `VaporPressureDataset.__init__()` 以接受:
  - `pc_file` 参数
  - `pc_columns` 参数
- 更新了 `process()` 方法以加载并合并 Pc 数据
- 更新了 `_process_dataframe()` 以提取 `critical_pressure` 和 `has_pc`

### 5. ✅ 模型组件 (Model Components)

#### `src/vapor_pressure_gnn/models/output_heads.py`
- 创建了 `CriticalPressureHead` 类:
  ```python
  class CriticalPressureHead(nn.Module):
      """Predicts ln(critical pressure) from molecular embedding."""
      def forward(self, x: Tensor) -> Tensor:
          return self.mlp(x).squeeze(-1)  # Returns ln(Pc)
  ```

#### `src/vapor_pressure_gnn/models/wagner.py`
- **关键修改**: 更新了 `forward()` 方法以使用 Pc:
  ```python
  def forward(self, temperature, critical_temp, critical_pressure, A, B, C, D):
      # Wagner equation: ln(P/Pc) = (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]
      ln_P_over_Pc = (Tc / temp) * sum_terms
      # Add ln(Pc) to get ln(P)
      ln_Pc = critical_pressure.unsqueeze(-1)
      ln_P = ln_Pc + ln_P_over_Pc
      return ln_P
  ```

#### `src/vapor_pressure_gnn/models/vapor_pressure_model.py`
- 添加了 `pc_head` 初始化
- 更新了 `forward()` 方法:
  - 调用 `self.pc_head(mol_embed)` 获取 ln_Pc
  - 将 ln_Pc 传递给 Wagner 方程
  - 在输出字典中添加 `'critical_pressure': ln_Pc`

#### `src/vapor_pressure_gnn/models/__init__.py`
- 导出了 `CriticalPressureHead`

### 6. ✅ 训练组件 (Training Components)

#### `src/vapor_pressure_gnn/training/losses.py`
- 更新了 `MultiTaskLoss` 类:
  - 添加了 `weight_pc` 参数
  - 在 `forward()` 中添加了 `pred_pc`, `true_pc`, `has_pc` 参数
  - 实现了 Pc 损失计算 (带掩码)
  - 在返回字典中添加了 `'pc'` 损失和 `'n_pc'` 计数
  - 更新了总损失公式: `total_loss = weight_tc * loss_tc + weight_pc * loss_pc + weight_vp * loss_vp`
- 添加了 `Optional` 导入

#### `src/vapor_pressure_gnn/training/metrics.py`
- 更新了 `compute_task_metrics()`:
  - 添加了 `pred_pc`, `true_pc`, `has_pc` 参数
  - 计算 Pc 指标 (pc_mae, pc_rmse, pc_r2)
- 更新了 `MetricsTracker` 类:
  - 在 `reset()` 中添加了 `pred_pc_list`, `true_pc_list`, `has_pc_list`
  - 在 `update()` 中添加了 Pc 参数并追加到列表
  - 在 `compute()` 中连接并计算 Pc 指标

#### `src/vapor_pressure_gnn/training/trainer.py`
- 更新了损失函数初始化 (line 113-117):
  ```python
  self.criterion = MultiTaskLoss(
      weight_tc=config.loss.weight_tc,
      weight_pc=config.loss.weight_pc,  # 添加
      weight_vp=config.loss.weight_vp,
  )
  ```
- 更新了 `train_epoch()` 方法 (lines 244-276):
  - 在 `criterion()` 调用中添加了 Pc 参数
  - 在 `metrics_tracker.update()` 调用中添加了 Pc 参数
- 更新了 `validate()` 方法 (lines 319-342):
  - 在 `criterion()` 调用中添加了 Pc 参数
  - 在 `metrics_tracker.update()` 调用中添加了 Pc 参数
- 更新了日志输出 (lines 393-394):
  - 添加了 Train Pc MAE 和 Val Pc MAE 日志

### 7. ✅ 训练脚本 (Training Script)

#### `scripts/train.py`
- 更新了 `train_dataset` 创建 (lines 127-141):
  - 添加了 `pc_file=data_config.paths.critical_pressure`
  - 添加了 `pc_columns=data_config.columns.critical_pressure`
- 更新了 `val_dataset` 创建 (lines 143-156):
  - 添加了 `pc_file=data_config.paths.critical_pressure`
  - 添加了 `pc_columns=data_config.columns.critical_pressure`

## 🎯 验证清单 (Verification Checklist)

在开始训练前，请完成以下检查:

### 1. 数据准备
- [ ] 创建 `data/critical_pressure.csv` 文件，格式:
  ```csv
  smiles,critical_pressure
  CCO,3.816
  CCCO,3.689
  ```
  注意: critical_pressure 列应该包含 **ln(Pc)** 值 (自然对数单位)

### 2. 配置验证
```python
# 测试配置加载
from vapor_pressure_gnn.utils import load_model_config, load_training_config, load_data_config

model_config = load_model_config('configs/model.yaml')
assert hasattr(model_config, 'pc_head'), "Missing pc_head in model config"

training_config = load_training_config('configs/training.yaml')
assert hasattr(training_config.loss, 'weight_pc'), "Missing weight_pc in training config"

data_config = load_data_config('configs/data.yaml')
assert hasattr(data_config.paths, 'critical_pressure'), "Missing critical_pressure path"
```

### 3. 模型初始化测试
```python
from vapor_pressure_gnn import VaporPressureGNN

model = VaporPressureGNN(model_config)
assert hasattr(model, 'pc_head'), "Model missing pc_head"
print(f"Model parameters: {model.count_parameters():,}")
```

### 4. 数据加载测试
```python
from vapor_pressure_gnn.data import load_critical_pressure_data

pc_df = load_critical_pressure_data('data/critical_pressure.csv')
print(f"Loaded {len(pc_df)} Pc samples")
print(pc_df.head())
```

## 🚀 训练命令 (Training Command)

```bash
python scripts/train.py \
    --model-config configs/model.yaml \
    --training-config configs/training.yaml \
    --data-config configs/data.yaml \
    --output-dir checkpoints/vapor_pressure_with_pc
```

## 📊 预期输出 (Expected Output)

训练时应该看到以下内容:

```
Epoch 1/100
  LR: 0.001000
  Train Loss: 2.3456
  Val Loss: 2.1234
  Train VP MAE: 0.5234
  Val VP MAE: 0.4987
  Train Tc MAE: 15.2345
  Val Tc MAE: 14.8765
  Train Pc MAE: 0.2345  # ← Pc 指标
  Val Pc MAE: 0.2198    # ← Pc 指标
```

## 🎓 性能目标 (Performance Targets)

根据规格文档，模型应达到:

- **Critical Temperature (Tc)**:
  - MAE < 20 K
  - R² > 0.9

- **Critical Pressure (ln(Pc))**:
  - MAE < 0.3 (ln 单位)
  - R² > 0.9

- **Vapor Pressure (ln(P))**:
  - MAE < 0.5 (ln 单位)
  - R² > 0.9

## 🧪 模型推理示例 (Inference Example)

训练完成后，可以这样使用模型:

```python
from vapor_pressure_gnn import VaporPressureGNN
from vapor_pressure_gnn.utils import load_model_config
import torch

# Load model
config = load_model_config('configs/model.yaml')
model = VaporPressureGNN(config)
model.load_state_dict(torch.load('checkpoints/best_model.pt'))

# Predict
results = model.predict(
    smiles="CCO",  # Ethanol
    temperature=298.15  # 25°C
)

print(f"Critical Temperature: {results['critical_temp']:.2f} K")
print(f"Critical Pressure (ln): {results['critical_pressure']:.4f}")
print(f"Vapor Pressure (ln): {results['vapor_pressure']:.4f}")
print(f"Wagner Parameters: {results['wagner_params']}")
```

## 🔄 数据流 (Data Flow)

完整的 Pc 预测流程:

```
SMILES → Featurizer → Graph (x, edge_index, edge_attr)
                              ↓
                        GNN Encoder → mol_embed
                              ↓
          ┌───────────────────┼───────────────────┐
          ↓                   ↓                   ↓
    WagnerHead          TcHead              PcHead
          ↓                   ↓                   ↓
    A, B, C, D              Tc               ln(Pc)
          └───────────────────┼───────────────────┘
                              ↓
                    Wagner Equation
                    ln(P) = ln(Pc) + (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]
                              ↓
                           ln(P)
```

## 📝 重要注意事项 (Important Notes)

1. **数据单位**:
   - critical_pressure 数据应该是 **ln(Pc)**，不是原始的 Pc 值
   - 如果你的数据是原始 Pc (单位: MPa 或 bar)，需要先转换: `ln_Pc = np.log(Pc)`

2. **掩码机制**:
   - 如果某些分子没有 Pc 数据，会自动设置 `has_pc = False`
   - 损失函数和指标计算会跳过这些样本
   - 这允许同时训练有/无 Pc 标签的分子

3. **Wagner 方程**:
   - Wagner 方程现在正确使用了 ln(Pc)
   - 公式: `ln(P) = ln(Pc) + (Tc/T) * [A*τ + B*τ^1.5 + C*τ^3 + D*τ^6]`
   - 这确保了物理上的正确性

4. **多任务学习**:
   - 模型同时学习预测 Tc, Pc 和 Wagner 参数
   - 可以通过调整 `weight_tc`, `weight_pc`, `weight_vp` 来平衡各任务
   - 默认权重都是 1.0

## 🎉 总结 (Summary)

**所有必要的代码修改已完成！** 现在你可以:

1. ✅ 准备 Pc 训练数据 (critical_pressure.csv)
2. ✅ 运行训练脚本
3. ✅ 监控三个任务的指标 (Tc, Pc, VP)
4. ✅ 使用训练好的模型同时预测 Tc, Pc 和 VP

如果遇到任何问题，请检查:
- 数据文件路径是否正确
- Pc 数据是否是 ln(Pc) 格式
- 配置文件是否包含所有必要的 Pc 相关设置

祝训练顺利！🚀
