# LTX-Video 2B · 独立训练显存均衡版

在 Linux 上运行 LTX-Video 0.9.6 dev 的成对推理与评测。固定 946 条 VBench 元数据记录、944 条唯一英文提示词和 3 个实际生成种子。每个提示词和种子组合在同一张卡上生成四版，共 **11,328 个视频**。把同包的 [精简任务说明](PROMPT.txt) 交给新机器上的执行者即可。

| 版本 | 命令名 | β | 视频数 |
|---|---|---:|---:|
| 原生 | native | — | 2,832 |
| Low | low | 0.1 | 2,832 |
| Mid | mid | 1.0 | 2,832 |
| High | high | 2.0 | 2,832 |

固定种子 0、42、114514，直接用于生成。四版均用 1216×704、121 帧、30 fps、50 步、CFG 3、STG 1、rescale 0.7、block 19、动态 flow 0.1。三档共用一个恢复器，前 10 步稠密，后 40 步自适应刷新，τ=0.01。仅 β 随档位变化。旧试跑的 β=3 不在主表中。

## 1. 下载和校验

[下载代码](https://github.com/wangwei64/ltx-restore-balanced/releases/download/ltx-balanced-independent-v1-20261219/ltx-balanced.zip) · [下载恢复权重](https://github.com/wangwei64/ltx-restore-balanced/releases/download/ltx-balanced-independent-v1-20261219/ltx-independent-restorer.pt) · [查看发布页](https://github.com/wangwei64/ltx-restore-balanced/releases/tag/ltx-balanced-independent-v1-20261219)

无需登录 GitHub。在 Linux 新空目录执行以下命令即可下载并校验文件。若已克隆本仓库，可将恢复权重放到仓库根目录的 `weights/` 下，再从创建 Python 环境的命令开始。

```bash
base='https://github.com/wangwei64/ltx-restore-balanced/releases/download/ltx-balanced-independent-v1-20261219'
for name in ltx-balanced.zip ltx-independent-restorer.pt PROMPT.txt SHA256SUMS; do
  curl -fL --retry 3 "$base/$name" -o "$name" || exit 1
done
sha256sum -c SHA256SUMS || exit 1
unzip ltx-balanced.zip
cp ltx-independent-restorer.pt ltx-balanced/weights/
cd ltx-balanced
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_weights.py
python -m unittest -v test_protocol
python benchmark.py plan
```

目标环境为 Linux x86_64、Python 3.12、PyTorch 2.5.1+cu124、支持 BF16 和 Triton 的 NVIDIA GPU、可用的 nvidia-smi。原 A800 四例 β=3 试跑中，加速版 PyTorch 分配峰值约 26.57 GiB。该数字不能保证其他档位或硬件的峰值。优先给每个进程留足独立显存和主存，先实测。计时检查要求本进程与 nvidia-smi 使用相同的 PID 命名空间。

## 2. 准备外部模型

```bash
git clone https://github.com/Lightricks/LTX-Video.git ../LTX-Video
git -C ../LTX-Video checkout 4b2d053057623ddd4d0a1d3e9cd28890e9ef487f
python download_external_models.py --directory models
python run.py --doctor --verify-weights
```

程序从相邻目录加载上游源码。下载器核对 LTX 2B dev 与 PixArt T5 官方分片哈希。可复用同哈希文件，通过 `LTX_REPO`、`LTX_CHECKPOINT` 和 `LTX_TEXT_ENCODER` 指定源码根目录、单个模型文件以及包含 text_encoder 和 tokenizer 的目录。T5 官方分片在 CPU 加载并按原实现转 BF16。每卡主存需考虑多份加载开销。启动时核对 29 个 LTX 源文件、15 个恢复模块及权重，不自动回退至旧权重。

## 3. 试跑、正式生成与续跑

```bash
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0 python -u benchmark.py smoke
```

打开 `outputs/smoke/smoke_summary.json` 和四个 MP4。核对画面、全长、实际40步刷新、各档活跃比例、显存和可用空间。试跑的耗时和存储外推仅供估算，还需为模型、缓存、配对指标、评分模型和日志留空间。试跑与正式目录隔离。通过后选择单卡或多卡其中一种方式。

```bash
# 单卡
CUDA_VISIBLE_DEVICES=0 python -u benchmark.py run
```

```bash
# 四卡示例，使用同一支持 flock 和硬链接的文件系统
mkdir -p outputs/logs
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -u benchmark.py run --shards 4 --shard "$i" \
    >"outputs/logs/gpu-$i.log" 2>&1 &
done
wait
```

每个进程只暴露一张卡。按完整的提示词与种子组合分片，轮换首个方法。重启时使用相同分片数、编号、GPU 映射和目录。已完成项按请求、视频、报告哈希验收，未完成项留在 partial_runs。其他进程占卡时暂缓该项。完整性由导出程序复核，不能仅凭进程退出判定。自定义目录用 `--output`，各阶段保持一致。

```bash
python benchmark.py summarize
python benchmark.py export
CUDA_VISIBLE_DEVICES=0 python score_pairs.py
```

`outputs/full` 保存冻结协议、提示词到原始行的映射、每条视频、刷新事件、运行配置、分片状态和计时。按需单独调试可用 `CUDA_VISIBLE_DEVICES=0 python run.py --method high --prompt "A boat glides across a lake" --seed 42 --out outputs/demo`。

## 4. VBench 与最终表

用独立环境按 [VBench 固定提交](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490) 的说明安装官方依赖和评分权重，保持跟踪文件不变。将下方 `VB_PY` 设为该环境的 Python 绝对路径。在生成环境调用包装脚本。

```bash
git clone https://github.com/Vchitect/VBench.git ../VBench
git -C ../VBench checkout fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490
# 在独立环境按上游说明完成安装后设置该路径
VB_PY=/path/to/vbench-env/bin/python
python evaluate_vbench.py --vbench-repo ../VBench --python "$VB_PY" --dry-run
CUDA_VISIBLE_DEVICES=0 python evaluate_vbench.py --vbench-repo ../VBench --python "$VB_PY"
python report.py
```

- `comparison.csv` 与 `comparison.json` 汇总四版耗时、加速比、峰值显存、配对质量、16 维分数及 Quality、Semantic、Total。保留上游原始数值。官方归一化与聚合由固定提交的 scripts/cal_final_score.py 提供。缺少生成或评分记录时停止汇总。
- **本轮是全提示词三种子实验**。文件序号 0、1、2 依次对应种子 0、42、114514。官方查找器还会提示缺少序号 3、4，本包检查每条记录恰有前三个真实视频。闪烁维度直接评估这三条，未额外生成 25 条候选并筛静态视频。请单列此口径，不能当作官方 5/25 采样榜单结果。颜色检测器未检出目标时，按上游逻辑排除并保留明细。
- LPIPS 使用 AlexNet、416×240，SSIM 使用 832×480，PSNR 使用原分辨率。按每条视频全部 121 帧计算，再对 2,832 对等权平均。首次使用 LPIPS 需准备 AlexNet 权重。
- 均衡调度在 CPU 构建管线，文本编码后释放 T5，去噪结束后释放 DiT 存储，再将 VAE 移至 GPU。每条请求重建管线，避免复用已经释放的模块。在线计时包括文本编码、采样与恢复、解码、视频编码，不含模型加载和离线评分。加速比为匹配原生平均在线秒数除以该档平均在线秒数。另报含加载和输出检查的任务秒数。混合卡型须另列各硬件结果。

## 权重来源和范围

独立训练集使用 500 条训练、50 条验证，另留 50 条内部测试，训练与校准未读取测试集。使用新版独立 Wan 的兼容参数初始化，未使用旧 V5 LTX 权重。训练三阶段分别为 1,200、6,000、3,000 次更新，导出恢复器第 2,250 步与 RGB 质量头第 3,000 步。原始文件与精简文件的 SHA-256 分别记录在 [权重清单](weights/manifest.json)，968 个张量完全一致。保留 [训练与环境摘要](configs/training_provenance.json) 和验证集校准。VBench 元数据只作本包评测用，无法由此排除基础模型预训练语料重叠。

恢复代码来自本项目。VBench 元数据保留[来源信息](data/vbench_source.json)与[许可证](docs/licenses/VBench_APACHE_2_0.txt)。上游 LTX 源码、基础权重、评分模型按各自条款另行获取。包内无新机器上的实测成绩。
