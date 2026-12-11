# Weather Forecasting Practice / 天气预测练习

I created this personal practice project to learn PyTorch and time-series forecasting with an Informer-inspired model.

这是我的个人练习项目，用来学习 PyTorch、时间序列预测，以及 Informer 模型的一些基本思路。

## Practice / 练习内容

- Used pandas and NumPy to load, clean, and normalize weather observations.  
  使用 pandas 和 NumPy 读取、清理和标准化天气数据。
- Used sliding windows and chronological train/validation/test splits to prepare model inputs.  
  使用滑动窗口准备输入，并按时间顺序划分训练集、验证集和测试集。
- Explored attention, positional embeddings, and encoder-decoder models in PyTorch.  
  练习 PyTorch 中的注意力机制、位置编码和编码器-解码器结构。
- Practised model training, checkpoint saving, prediction plots, and comparison with a simple persistence baseline.  
  练习模型训练、权重保存、预测绘图，并与重复最后一个观测值的简单基线进行比较。

The default setup uses 96 past observations to predict the next 24 temperature values. Observations are 10 minutes apart, giving 16 hours of history and a 4-hour forecast.

默认使用过去 96 个观测值预测接下来的 24 个温度值。每个观测间隔 10 分钟，对应 16 小时的历史数据和未来 4 小时的预测。

## Model structure / 模型结构

The diagram follows the current `model.py`, `blocks.py`, and `layers.py`. Shapes use the existing defaults: `enc_len=96`, `seq_len=48`, `pred_len=24`, `embd=512`. `B` is the batch size.

下图按当前代码绘制，使用现有默认参数。`B` 表示 batch 大小。模型包含两个编码器模块、一次序列长度减半，以及一个解码器模块。

```mermaid
flowchart TB
    subgraph ENC["Encoder / 编码器"]
        EI["Historical input: B x 96 x 25<br/>5 calendar features + 20 weather values"]
        EE["InputEmbedding<br/>Position + Time + value_factor x Value"]
        E1["Encoder 1<br/>LayerNorm + ProbSparse attention + residual<br/>LayerNorm + FFN + residual"]
        DS["Distilling<br/>Conv1d kernel 3 - ELU - MaxPool1d 2<br/>B x 96 x 512 to B x 48 x 512"]
        E2["Encoder 2<br/>LayerNorm + ProbSparse attention + residual<br/>LayerNorm + FFN + residual<br/>No further downsampling"]
        MEM["Encoder memory: B x 48 x 512"]
        EI --> EE --> E1 --> DS --> E2 --> MEM
    end
    subgraph DEC["Decoder / 解码器"]
        DI["Decoder input: B x 72 x 6<br/>5 calendar features + temperature<br/>48 known temperatures + 24 zero placeholders"]
        DE["InputEmbedding<br/>Position + Time + value_factor x Value"]
        SA["LayerNorm + ProbSparse attention<br/>mask=True + residual"]
        CA["LayerNorm + full cross-attention + residual<br/>Queries from decoder; keys and values from encoder"]
        FF["LayerNorm + FFN + residual<br/>Linear 512 to 512"]
        DI --> DE --> SA --> CA --> FF
    end
    MEM --> CA
    FF --> PROJ["final_proj: Linear 512 to 1<br/>B x 72 x 1"]
    PROJ --> SLICE["Keep the last pred_len=24 steps<br/>B x 24 x 1"]
    SLICE --> INV["Inverse temperature normalization<br/>Forecast in degrees Celsius"]
```

- `InputEmbedding` adds sinusoidal position encoding, time encoding, and a value embedding from a circular-padded 1D convolution. The calendar features are month, day, hour, minute, and weekday.
  `InputEmbedding` 将位置编码、时间编码和一维卷积得到的数值嵌入相加。时间特征包括月、日、小时、分钟和星期。
- Each FFN uses `embd -> 4 * embd -> embd` with GELU by default. Attention and FFN outputs pass through dropout before the residual addition.
  FFN 默认采用 `embd -> 4 * embd -> embd` 和 GELU 激活函数，注意力和 FFN 输出在残差相加前经过 dropout。
- The model returns the full decoder sequence. Training and inference select the final `pred_len` outputs in `main_Informer.py`. Future observed temperatures are masked to zero in the decoder input by `WeatherDataset`.
  `model.py` 返回整个解码器序列，`main_Informer.py` 再截取最后 `pred_len` 步。数据集会将解码器输入中的未来真实气温设为零。
- This is a simplified sparse-attention implementation: query selection is shared across heads, and keys are sampled during evaluation too. `mask=True` masks future key positions for selected queries; it does not establish strict autoregressive behavior for the whole model. The task here is direct multi-step forecasting with known future calendar features.
  这里是简化的稀疏注意力实现，多个注意力头共享查询选择，评估时也会采样键。`mask=True` 会遮住选中查询之后的键，但不表示整个模型严格满足自回归因果性。本项目使用已知的未来日历特征，直接预测多个时间步。

## Adjustable parameters / 可修改参数

Architecture and training settings are defined in `Config.py`. The following table describes the existing code; no new configuration interface is required.

模型和训练参数位于 `Config.py`。下表对应现有代码的参数。

| Parameter / 参数 | Current default / 当前默认值 | Meaning and suggestions / 含义与建议 |
| --- | --- | --- |
| `input_dim` | `20` | Number of numeric weather columns, including `T`; keep 20 for this dataset. / 包括 `T` 在内的数值列数量，当前数据保持 20。 |
| `enc_len` | `96` | History length; start with 96, then compare 192 if longer history is useful. / 历史长度，先用 96，再尝试 192。 |
| `seq_len` | `48` | Known temperature history supplied to the decoder; must be at most `enc_len`. Start with half of `enc_len`. / 解码器已知气温长度，不得大于 `enc_len`，可先取其一半。 |
| `pred_len` | `24` | Forecast horizon: 12 = 2 hours, 24 = 4 hours, 48 = 8 hours. / 预测长度，分别对应 2、4、8 小时。 |
| `embd` | `512` | Model width; try 64 on CPU or 128 on GPU for a smaller first experiment. / 模型宽度，CPU 可先试 64，GPU 可先试 128。 |
| `n_head` | `8` | Attention heads; try 4 with `embd=64` or 128. / 注意力头数，宽度 64 或 128 时可先用 4。 |
| `batch_size` | `32` | Try 4-8 on CPU or 16-32 on GPU; reduce it if memory is insufficient. / CPU 可先用 4-8，GPU 用 16-32，内存不足时减小。 |
| `k_fact` | `1` | Controls sampled key count and selected query count: approximately `k_fact * log(sequence length)`, clamped to the sequence length. Start with 1, then compare 2 or 3. / 控制采样键和选中查询的数量，先保持 1，再比较 2 或 3。 |
| `dropout` | `0.05` | Start with 0.05; compare 0.1 if the validation loss is much higher than training loss. / 先用 0.05；训练与验证差距明显时可试 0.1。 |
| `lr` | `1e-4` | Adam learning rate; start with `1e-4`, then compare `3e-4` using validation loss. / Adam 学习率，先用 `1e-4`，再通过验证集比较 `3e-4`。 |
| `lr_flag` | `'fixed'` | Available: `'fixed'`, `'half_decay'`, `'cos_decay'`. Start with `'fixed'`. / 可选择固定、每轮减半或余弦衰减，先用固定学习率。 |
| `max_epochs` | `30` | Try 5-10 for a quick CPU experiment or 30 for an initial GPU run. Early stopping may finish earlier. / CPU 快速练习可用 5-10，GPU 首次训练可用 30，早停可能提前结束。 |
| `patience` | `3` | Consecutive validation checks without enough improvement before stopping; try 3-5. / 验证效果连续未充分改善时的等待轮数，可用 3-5。 |
| `min_delta` | `0` | Required validation MSE improvement for early stopping; start with 0. / 早停要求的最小验证 MSE 改善量，先用 0。 |
| `sliding_window_stride` | `1` | Distance between window starts; 1 uses all windows, 2-4 reduces overlapping training examples and runtime. / 窗口起点步长，1 使用所有窗口，2-4 可减少重叠样本和训练时间。 |
| `time_flag` | `'fixed'` | Available: `'fixed'` sinusoidal time embeddings or `'features'` learned projection. Start with `'fixed'`. / 固定时间编码或可学习线性映射，先用 `'fixed'`。 |
| `value_factor` | `1` | Multiplier on the value embedding; keep 1 initially. / 数值嵌入的权重，初始保持 1。 |
| `activation` | `nn.GELU(approximate='tanh')` | FFN activation; keep GELU for the initial experiment. / FFN 激活函数，初始保持 GELU。 |
| `loss_fn` | `nn.MSELoss(reduction='mean')` | Training loss; keep MSE initially. Validation/checkpoint selection currently uses MSE even if the training loss is changed. / 训练损失，先保持 MSE；修改训练损失不会自动改变验证和选模所用的 MSE。 |
| `_seed` | `42` | Random seed set by `run.py`; record it when comparing experiments. / `run.py` 使用的随机种子，比较实验时应记录。 |
| `train_loss_show_step` | `200` | Interval for recording batch training loss internally; validation still runs once per epoch. / 内部记录 batch 损失的间隔，验证仍为每个 epoch 一次。 |
| `sample_idx` | `75` in `Config.py` | Test window used for a forecast plot; the CLI defaults to 0 and overrides this value. / 预测图使用的测试窗口编号；命令行默认值为 0，会覆盖此项。 |
| `data_path`, `Checkpoint_root_path`, `device`, `show_plots` | Local paths, automatic device, plots enabled / 本地路径、自动设备、显示图像 | Runtime settings; use `--data`, `--output-dir`, `--device`, and `--no-show` when running. / 运行设置，可通过对应命令行参数指定。 |

Important constraints / 需要满足的条件：

- `embd` must be even and divisible by `n_head`; `enc_len >= 4`; `0 < seq_len <= enc_len`; `pred_len` and stride must be positive. Each split needs at least `enc_len + pred_len` rows.
  `embd` 必须为偶数且能被 `n_head` 整除；编码器长度至少为 4；解码器历史长度不能超过编码器长度；预测长度和步长需为正数。每个数据分区至少需要 `enc_len + pred_len` 行。
- The numbers of encoder and decoder blocks are fixed in `model.py`. They are not adjustable through `Config.py`. Increasing `embd` changes model width, not layer count.
  编码器和解码器的模块数量由 `model.py` 固定，不能通过 `Config.py` 修改。`embd` 改的是宽度，不是层数。
- `run.py` overrides `max_epochs`, `batch_size`, and `sample_idx` with CLI defaults of 30, 32, and 0. Set these through `--epochs`, `--batch-size`, and `--sample-index`. The smoke test also replaces model sizes with its tiny CPU settings.
  `run.py` 会用命令行默认的 30、32、0 覆盖这三个配置。需要更改时，请传对应命令行参数。快速运行检查也会将模型替换为很小的 CPU 配置。

### Suggested starting points / 建议起点

These are practical starting points for learning, not tuned best-performing settings. The original 512-dimensional defaults are kept as written in the code. Compare validation MSE and the persistence baseline before drawing conclusions about accuracy.

以下只是练习时的起点，不是调参后得到的最优结果。代码中的原始 512 维默认值保持不变。应通过验证集和简单基线比较实际效果。

| Setting / 设置 | Quick CPU experiment / CPU 快速练习 | Initial GPU experiment / GPU 首次练习 | Existing defaults / 现有默认值 |
| --- | --- | --- | --- |
| `enc_len / seq_len / pred_len` | `96 / 48 / 24` | `96 / 48 / 24` | `96 / 48 / 24` |
| `embd / n_head` | `64 / 4` | `128 / 4` | `512 / 8` |
| Batch size / batch 大小 | `8` | `16` initially, then 32 / 先 16，再试 32 | `32` |
| `k_fact` | `1` | `1`, then compare 2-3 / 再比较 2-3 | `1` |
| `dropout` | `0.05` | `0.05`, optionally 0.1 / 可再比较 0.1 | `0.05` |
| `lr / lr_flag` | `1e-4 / fixed` | `1e-4 / fixed` | `1e-4 / fixed` |
| Epochs / 最大轮数 | `5-10` | `30` | `30` |
| `patience` | `3` | `3-5` | `3` |

To try the smaller GPU setting, change only `embd` to 128 and `n_head` to 4 in `Config.py`, then run:

如果想试较小的 GPU 配置，可自行将 `Config.py` 中的 `embd` 改为 128、`n_head` 改为 4，再运行：

```bash
python run.py train --device cuda --epochs 30 --batch-size 16 --no-show
```

Change one group of settings at a time, keep the same data split, and use the validation set for selection. Reusing the test set to choose parameters would make the final test result less useful.

每次只比较一组参数，保持相同的数据划分，并使用验证集选参数；不要反复根据测试集结果调参。

## Data / 数据

Used the [Weather Long-term Time Series Forecasting dataset on Kaggle](https://www.kaggle.com/datasets/alistairking/weather-long-term-time-series-forecasting), shared by Alistair King.

使用 Alistair King 在 Kaggle 分享的天气时间序列数据集。

Download the CSV separately and place a compatible file at `Data/cleaned_weather.csv`. The default model expects a `date` column and 20 numeric weather features, including air temperature (`T`). Format and cleanup details are in [Data/README.md](Data/README.md).

单独下载 CSV，并将符合格式的文件放到 `Data/cleaned_weather.csv`。默认模型需要 `date` 时间列和 20 个数值型天气特征，其中 `T` 是气温。文件格式和清理方式见 [数据说明](Data/README.md)。

## Dependencies / 依赖与环境

The GPU environment used for this project was checked with the following versions:

本项目使用的 GPU 环境已核实如下：

| Component / 组件 | Version / 版本 |
| --- | --- |
| Python | 3.10.16 |
| PyTorch | 2.5.1 |
| PyTorch CUDA runtime | 11.8 (`cu118`) |
| NumPy | 1.24.4 |
| pandas | 1.5.3 |
| scikit-learn | 1.7.2 |
| Matplotlib | 3.7.1 |
| GPU checked / 已检查显卡 | NVIDIA GeForce RTX 4070 Laptop GPU |

The CUDA version above comes from `torch.version.cuda`. The CUDA version shown by `nvidia-smi` describes the driver's supported CUDA level and can differ; the checked driver reports 12.7 while this PyTorch build uses 11.8. See the [NVIDIA driver documentation](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html) for the distinction.

上表中的 CUDA 版本来自 `torch.version.cuda`。`nvidia-smi` 显示的是驱动支持的 CUDA 版本，两者可以不同；当前检查到的驱动显示 12.7，而 PyTorch 实际使用的是 11.8。

### Environment setup / 创建环境

With Python 3.10 selected, create a virtual environment:

选用 Python 3.10 后，创建虚拟环境：

```bash
python -m venv .venv
```

Activate on Windows PowerShell / 在 Windows PowerShell 中激活：

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux / 在 Linux 中激活：

```bash
source .venv/bin/activate
```

### NVIDIA GPU installation / NVIDIA GPU 安装

For Windows/Linux with a compatible NVIDIA GPU and driver, install the CUDA 11.8 build first, then the project dependencies:

在具有兼容 NVIDIA 显卡和驱动的 Windows/Linux 环境中，先安装 CUDA 11.8 版本的 PyTorch，再安装项目依赖：

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

The build selection follows the [official PyTorch 2.5.1 installation instructions](https://pytorch.org/get-started/previous-versions/#v251). No `torchvision` or `torchaudio` dependency is needed by this project.

安装方式参考 [PyTorch 2.5.1 官方说明](https://pytorch.org/get-started/previous-versions/#v251)。本项目没有使用 `torchvision` 或 `torchaudio`。

Check the installation / 检查安装结果：

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

For a working GPU installation, the CUDA runtime should be `11.8` and GPU availability should be `True`.

GPU 安装正常时，CUDA runtime 应为 `11.8`，GPU available 应为 `True`。

### CPU alternative / CPU 版本

For CPU-only use on Windows/Linux, install the CPU build in a separate environment:

如果在 Windows/Linux 上仅使用 CPU，可在单独的环境中安装 CPU 版本：

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Run / 运行

A quick installation check can be run without downloading the dataset:

无需下载数据集即可进行一次快速运行检查：

```bash
python run.py --smoke-test --no-show
```

This runs one small CPU training epoch on generated data, then reloads the checkpoint, predicts, and saves plots. It checks the workflow rather than real weather forecasting quality.

该命令使用生成的数据，在 CPU 上训练一个小模型一个 epoch，然后重新加载权重、预测并保存图像，用于检查流程是否正常。

Train with the weather CSV on GPU / 使用天气 CSV 在 GPU 上训练：

```bash
python run.py train --data Data/cleaned_weather.csv --device cuda --epochs 30 --no-show
```

Use `--device cpu` for CPU training. Model settings are in `Config.py`. Each run saves weights, plots, and metrics in a new folder under `Checkpoint/`.

在 CPU 上训练时将参数改为 `--device cpu`。模型设置位于 `Config.py`。每次运行会在 `Checkpoint/` 下新建文件夹，保存权重、图像和指标。

Evaluate or plot a saved model. Replace `<run>` and `<N>` with the folder and selected epoch shown in the training output:

评估或绘制已保存模型的预测结果。将 `<run>` 和 `<N>` 替换为训练输出中的文件夹名称和选中 epoch：

```bash
python run.py evaluate --checkpoint "Checkpoint/<run>/epoch<N>_state_dict.pth" --no-show
python run.py predict --checkpoint "Checkpoint/<run>/epoch<N>_state_dict.pth" --sample-index 0 --no-show
```

Use the same CSV, feature order, and model settings as the training run. These commands use held-out historical data. See `python run.py --help` for other options.

评估时应使用与训练时相同的 CSV、特征顺序和模型设置。这些命令使用留出的历史数据，其他参数可通过 `python run.py --help` 查看。

## Checks and limitations / 检查与当前限制

```bash
python -m unittest discover -s tests -v
```

The regression tests and a small synthetic training run passed on CPU. With the real local CSV, the default model also passed forward/backward computation, one optimizer update, and single-window prediction on the CUDA 11.8 GPU environment.

CPU 上的回归测试和小规模模拟数据训练已通过。使用本地真实 CSV 时，默认模型在 CUDA 11.8 GPU 环境中也通过了前向计算、反向传播、一次参数更新和单个窗口预测。

Recent fixes covered attention output handling, positional embeddings, batch sizes, and saving the first checkpoint. A full training run has not been repeated after these fixes. Existing old weights and plots do not represent the current code, and no updated accuracy or advantage over the baseline is claimed.

近期修复涉及注意力输出、位置编码、batch 大小和首轮权重保存。修复后尚未重新完成完整训练，因此旧权重和旧图像不代表当前代码的效果，目前也没有新的准确率或优于基线的结论。

## Files / 文件

| File / 文件 | Purpose / 用途 |
| --- | --- |
| `Config.py` | Model and training settings / 模型与训练设置 |
| `run.py` | Training, evaluation, and prediction commands / 训练、评估和预测入口 |
| `clean_data.py` | Data cleanup, splitting, and normalization / 数据清理、划分与标准化 |
| `data_loader.py` | Sliding-window dataset / 滑动窗口数据集 |
| `layers.py` | Attention and embedding layers / 注意力与嵌入层 |
| `blocks.py` | Encoder and decoder blocks / 编码器与解码器模块 |
| `model.py` | Model structure / 模型结构 |
| `main_Informer.py` | Training, checkpoints, metrics, and plotting / 训练、权重、指标和绘图 |
| `utils.py` | Learning-rate schedules and early stopping / 学习率与早停 |
| `tests/` | Regression tests / 回归测试 |

Datasets, generated checkpoints, and old result images are excluded from Git. A code license has not been selected yet.

数据集、生成的模型权重和旧结果图像不会纳入 Git。代码许可证尚未选择。

## Reference / 参考

Used ideas from [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436) as a reference for this simplified learning implementation.

此简化练习实现参考了 Informer 论文中的一些思路。
