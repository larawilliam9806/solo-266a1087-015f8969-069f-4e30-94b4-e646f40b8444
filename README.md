# 训练试跑 API：激活留存 vs 重算（FastAPI + NumPy）

一个纯 NumPy 实现的小型全连接网络训练试跑服务，用来回答：**少留几层激活能省多少
内存、要多算多少次前向？**

- 网络：输入 → `[全连接 → ReLU → Dropout] × 4` → 全连接 → Softmax 交叉熵
- 共 **5 个权重层**（编号 1..5），层 1..4 为隐藏层（ReLU + inverted dropout），
  层 5 为输出层；优化器为固定学习率 SGD，权重 He 正态初始化、偏置置零
- 所有计算使用 `float64`，相同种子与批次下两种模式结果按位一致

## 两种激活留存模式

| 模式 | 前向留存内容 | 缺失激活如何取得 |
| --- | --- | --- |
| `full` | 全部预激活 `z`、激活 `a` 与 dropout 掩码 | 不需要重算 |
| `checkpoint` | 输入 `a0`、`keep_layers` 指定层的 `a_l` 与 `z_l`（留存层反传所需的前向状态），以及全部 dropout 掩码 | 反传时从前面**最近的留存层**输出开始重算；没有留存层就从网络输入开始 |

约定与口径：

- **重算次数**：每执行一层计一次。每个未留存层每批恰好重算一次，因此每批重算
  次数 = `5 − len(keep_layers)`；返回值为跨所有批次的累计值。
- **内存生命周期**：前向中未留存的激活用完即释放（未留存的 `z_l` 在 `a_l`
  算出后立即注销，未留存的 `a_{l-1}` 在被第 `l` 层消费后释放）；反传按留存
  边界分段，每段的重算暂存（`rc_z{l}` / `rc_a{l}`）在该段反传结束时由
  `_SegmentScratch.close()` 注销 tracker 条目并清空引用，**段末立即释放、
  绝不滞留到下一段**；指定留存的 `a_l` / `z_l` 在前向只分配登记一次，各段
  直接引用 tracker 中的**同一数组**，不复制、不重复计数。
- **字节峰值**：仅统计**激活与 dropout 掩码**两类张量（含该批输入 `a0`、
  全部掩码与段内重算暂存），权重、偏置、梯度、优化器状态及 softmax 内部
  临时量不计入。字节按**单批内实际同时存活**的集合逐事件累加，同一数组
  （含输出层 `z5` 与 `a5` 这种同体异名）只计一次；每批取一个高水位
  （`peak_bytes_per_batch`），`peak_activation_bytes` 取各批最大值，
  全程不回落。`/train/compare` 的 `peak_bytes_saved` 即
  `full.peak_activation_bytes − checkpoint.peak_activation_bytes`。
- **随机序列**：权重初始化与所有 dropout 掩码共用一个
  `numpy.random.Generator`；掩码在每批首次前向时按层顺序一次性抽取，重算只
  复用已生成的掩码、**绝不重新抽样**，因此重算不会改变下一批使用的随机序列。

## 启动（Docker Compose）

```bash
docker compose up --build
# 服务监听 http://localhost:8000，交互文档 http://localhost:8000/docs
```

## API

### `POST /train`

请求体：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `seed` | int | 随机种子（同时控制初始化与 dropout 掩码） |
| `batches` | 数组 | 按训练顺序排列的批次，每项含 `x`（`[B, D]` 二维）与 `y`（长度 `B` 的标签） |
| `mode` | string | `full`（默认）或 `checkpoint` |
| `keep_layers` | int 数组 / null | checkpoint 模式留存输出的层号（1..5）；缺省/空数组表示除输入外不留层 |
| `hidden_sizes` | 4 个 int | 四个隐藏层宽度，默认 `[16,16,16,16]` |
| `num_classes` | int / null | 类别数，缺省由标签自动推断 |
| `keep_prob` | float | dropout 保留概率，范围 `(0, 1]`，默认 0.5 |
| `learning_rate` | float | SGD 学习率，默认 0.01 |

响应体：`losses`（逐步损失）、`final_weights`（各层 W/b）、
`peak_activation_bytes`（各批峰值的最大值，激活与掩码合计字节）、
`peak_bytes_per_batch`（每个批次各自的字节高水位，`max` 即上一字段）、
`recompute_count`（累计重算次数）、`layer_sizes`。

### `POST /train/compare`

同一份种子与批次同时跑 `full` 与 `checkpoint`，返回两种模式的峰值、重算次数、
`peak_bytes_saved`、`extra_recomputations`，以及逐步损失与最终权重的
**按位一致**判定（`losses_bitwise_equal` / `weights_bitwise_equal`）。

### `GET /health`

健康检查。

## curl 示例

```bash
# 全留存
curl -s localhost:8000/train -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]},
    {"x": [[-0.5, 0.2], [0.7, -0.1]], "y": [1, 0]}
  ],
  "mode": "full"
}'

# 只留第 2 层输出，其余反传时重算
curl -s localhost:8000/train -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]},
    {"x": [[-0.5, 0.2], [0.7, -0.1]], "y": [1, 0]}
  ],
  "mode": "checkpoint",
  "keep_layers": [2]
}'

# 两种模式一键对比
curl -s localhost:8000/train/compare -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]}
  ],
  "keep_layers": [2]
}'
# 多段重算对比：保留第 1、3 层，反传形成 (0,1]、(1,3]、(3,4] 三段
curl -s localhost:8000/train/compare -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]},
    {"x": [[-0.5, 0.2], [0.7, -0.1]], "y": [1, 0]}
  ],
  "keep_layers": [1, 3]
}'
```

也可不经 HTTP 直接跑引擎对比：

```bash
python examples/run_demo.py --local
python examples/run_demo.py            # 走 HTTP（需先启动服务）
```

多段重算专题演示（遍历 `[]`、`[2]`、`[1,3]`、`[2,4]`、`[1..5]` 五组留存
选择，打印分段重算层、逐批峰值、节省字节与按位一致性；批次行数故意不同以
验证「取各批最大值」）：

```bash
python examples/demo_multisegment.py --local          # 直接调用引擎
python examples/demo_multisegment.py                  # 走 HTTP /train/compare
```

## 本地开发与自测

```bash
pip install -r requirements.txt
pytest                       # 56 个用例：数值一致性、重算计数、RNG、峰值公式、
                             # weakref 真实存活审计、段末释放/同数组复用、API
uvicorn app.main:app --reload
```

其中 `tests/test_memory_lifetime.py` 含一个 weakref 审计：用弱引用跟踪每个
登记过的激活数组，在每个分配/释放事件点统计进程内**真实同时存活**的激活
字节，断言修复后跟踪器峰值与该真实峰值逐字节相等（旧实现多段配置下存在
上一段暂存被局部字典滞留、账本低报的问题，该用例会失败）。

## 目录结构

```
app/
  main.py      FastAPI 路由与请求/响应模型
  model.py     网络前向/反传、full 与 checkpoint 两条训练路径（段级暂存生命周期）
  memory.py    激活与掩码的字节峰值跟踪器（逐批高水位 + id 去重）
examples/
  run_demo.py            HTTP / 本地两种试跑方式
  demo_multisegment.py   多段重算留存层选择对比演示（HTTP / --local）
tests/
  test_model.py             引擎数值、重算计数、RNG、既有峰值口径
  test_api.py               API 端到端
  test_memory_lifetime.py  峰值公式、真实存活审计、段释放与跨段同数组复用
Dockerfile, docker-compose.yml, requirements.txt
```
