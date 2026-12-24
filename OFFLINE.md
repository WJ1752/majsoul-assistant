# 桌面模型的自对抗训练与离线验收

一场指一个完整半庄，一位率按终局第一名的半庄数除以总半庄数。和牌率、放铳率按小局计算。四麻目标为 25%，三麻目标为 30%，两种规则分开统计。均等席位的一位率分别是 25% 和 33.33%。达到目标本身不能证明超过同桌对手。

正式对战、王座牌谱回放和桌面程序共用 `ScreenActor`、同一份完整权重、Mikiri 原生 CPU 推理和动作检查。模拟器直接提供等价的可见牌面，负责发牌、裁判和过局。识别像素、窗口焦点、鼠标点击、跨结算页和真人对局需要另行验收。程序默认关闭托管。

## 模型、数据和许可

- 基于 [Miai Mahjong by nanomena](https://riichi.miai.moe/) 和 [Mikiri v2612](https://github.com/nanomena/mikiri/releases/tag/v2612)。三麻与四麻分别使用相应规则的预训练网络。冻结六层 Transformer 编码器和结局预测部分，重新训练 `actor.readout.tile` 和 `actor.readout.global` 的矩阵和偏置。三麻有 409 种动作编码，四麻有 684 种。部署时每种人数只需一份完整文件，详见[修改说明](models/actors/NOTICE.txt)及[许可证](models/actors/MODEL-LICENSE.txt)。
- 四麻主对手为 [Mortal v3 b40c192](https://huggingface.co/hhim8826/mortal3-b40c192)，独立对手只做评估。交叉检查可用 [Mortal S42](https://huggingface.co/xzhe121/Mortal-S42-onnx)。三麻主对手为 [Hakugin V8 Boost1b](https://github.com/Nagarashima/sanma-mahjong-ai-hakugin/releases/tag/v1.0.0)。遵守各上游授权，Hakugin 仅用于离线研究和非商业对抗。
- 采用 [RiichiEnv](https://github.com/smly/RiichiEnv) 的 `default_mjsoul` 红宝半庄规则。每场从东一局零本场开始，目标席按种子对人数取余轮换。每个对手独立维护状态。主赛对手的权重和选择不参加训练。
- [王座年度牌谱](https://huggingface.co/datasets/nikketryhard/tenhou-houou-mjai) 只用来检查回放流程和评估动作。2026 年指定档案中按原顺序、整场去重并通过初始点数、手牌变化、跨局得分与终局完整性检查的前 256 场用于四麻验收。三麻暂缺已核实的同类王座南档案。

独立对手的含义是使用与候选不同的模型权重和决策实现。每桌对手各自维护状态，使用同一对手模型。两个四麻对照均属于 Mortal 系列。[v3 模型卡](https://huggingface.co/hhim8826/mortal3-b40c192)说明了它与同次训练中其他检查点的相对强度，缺少对应真人段位的标定。因此离线达标只适用于表中具体对手及赛制。

王座档案按来源、文件摘要和条目命名筛选。2025 年分包有[混入天凤数据的问题报告](https://huggingface.co/datasets/nikketryhard/tenhou-houou-mjai/discussions/1)，本次训练、验证、回放均未使用它。MJAI 转换会丢失部分原始房间元数据，年份和标识符核对不能代替对游戏服务器的逐场认证。2026 年 16 MiB 前缀只覆盖 1 月 1 日至 3 日，不能视为全年随机抽样。

## 安装与复现

在 Windows x64 项目根目录下运行。现有环境可直接用对应的 Python，无需重建。依赖和外部模型都放在本机的 build-next 目录。命令中的 CPU 推理可用于小规模运行。

~~~powershell
uv venv --python 3.12 build-next/arena
$py = "build-next/arena/Scripts/python.exe"
uv pip install --python $py -r requirements-arena.txt
uv pip install --python $py --no-deps mjai==0.2.1
uv pip install --python $py torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
& $py prepare_arena.py --data --opponents
~~~

桌面引擎需要 mahjong 2.3.0，mjai 只用单独安装的原生状态编码器，所以安装时略过它的旧版 mahjong 依赖。prepare_arena.py 校验下载文件的 SHA-256，下载 Mikiri、Python 绑定和 Mortal v3。带 --data 时额外取四份指定大小的王座档案前缀。--opponents 在本地准备白银 V8 和 S42 的权重、许可和编码器源码，已有的正确文件会复用。仅运行四麻主赛可省略这两个选项和下面的编译步骤。

额外对手依赖各自的 PyO3 状态编码器。使用同一 CPython 3.12 ABI。若已有安装，先检查文件，避免覆盖。下列路径相对 build-next/external。

| 对手 | 源码 | 权重与编译产物 |
| --- | --- | --- |
| 三麻 | [Hakugin v1.0.0](https://github.com/Nagarashima/sanma-mahjong-ai-hakugin/tree/v1.0.0) 放入 hakugin/upstream | hakugin/weights/hakugin-v8-boost1b-best.pth，hakugin/.venv/Lib/site-packages/libriichi.pyd |
| 四麻补充 | [Mortal 固定提交](https://github.com/Equim-chan/Mortal/tree/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2) 放入 s42/runtime | s42/model.onnx，s42/libriichi.pyd |

在安装了 Rust 及 Windows 链接器的机器上，首次使用这两位对手时从项目根目录执行以下步骤。三麻应输出 780×34 的 v5 观测，四麻 S42 应输出 1012×34 的 v4 观测。保留各上游许可证，原始权重、编译产物、牌谱和临时环境都不随源码提交。

~~~powershell
$env:PYO3_PYTHON = (Resolve-Path $py).Path
$h = 'build-next/external/hakugin'
$s = 'build-next/external/s42'
cargo build --locked --manifest-path "$h/upstream/libriichi/Cargo.toml" --target-dir "$h/target" --release --lib --no-default-features --features pymod -j 4
if ($LASTEXITCODE) { throw '白银编码器编译失败' }
New-Item -ItemType Directory -Force -Path "$h/.venv/Lib/site-packages" | Out-Null
Copy-Item -LiteralPath "$h/target/release/libriichi.dll" -Destination "$h/.venv/Lib/site-packages/libriichi.pyd"
cargo build --locked --manifest-path "$s/runtime/libriichi/Cargo.toml" --target-dir "$s/target" --release --lib --no-default-features --features pymod -j 4
if ($LASTEXITCODE) { throw 'S42 编码器编译失败' }
Copy-Item -LiteralPath "$s/target/release/riichi.dll" -Destination "$s/libriichi.pyd"
~~~

## 从自对抗到桌面权重

1. 同桌各席独立使用 Miai A。若首两项都是不同的普通切牌且分数差不超过 1.25，以 30% 概率选择次选。先抽样，再由裁判克隆局面分别结算两种弃牌会产生的即时荣和支付。保存全场终局顺位、每局点数、各席可见信息和教师的动作分布。
2. 用连续可见牌面重建公开事件。未公开的对手摸牌一律为未知牌。根据可见的牌河、巡目、立直和鸣牌估计摸切标记。回放导入会把新摸牌放回自家手牌右侧，并从牌河移除被鸣走的牌。手切和摸切的真实标记、裁判信息、后续牌局及教师分数均不进入学生网络输入。
3. 用带因果遮罩的时序注意力计算每个动作的 512 维向量。保留最多 128 帧历史，按完整半庄划分数据。按种子十进制文本的 SHA-256 排序，前八分之一取整留作验证，同场座位和所有小局不跨分区。
4. 以教师的合法动作分布做蒸馏。对随机探索的切牌对加入终局排名和本局得失的反馈。排名奖励偏重一位，按训练场次交叉拟合局前点数基线。以已知的两种即时支付为控制变量，按实际采样概率加权，将次选的分数变化限制在 ±0.225。验证集不加入奖励，独立对手的赛果不参与选轮。
5. 用 AdamW 训练六轮，每步四个半庄，学习率 0.0001。以序列化精度下的验证集 KL 散度最低轮次生成完整 BF16 权重。训练报告记录每个分区的覆盖率，无法配对的决策不进入蒸馏分母。最终半庄对战仍须完整走完所有合法动作。

以下复现命令写入独立目录，避免覆盖已发布权重。四麻自对抗使用 CUDA 批推理，三麻使用六个 CPU 进程。特征提取、训练默认使用 CUDA。不同硬件或库版本可能产生浮点差异，应同时记录权重和赛程摘要。

~~~powershell
$d = 'build-next/reproduction'
$models = "$d/models"
& $py collect_actor.py --players 4 --start 3100000 --count 512 --batch-size 28 --output "$d/play4"
& $py collect_actor.py --players 3 --start 3200000 --count 510 --workers 6 --output "$d/play3"
foreach ($n in 4,3) {
    & $py actor_examples.py "$d/play$n" --output "$d/states$n" --workers 3 --batch-size 3
    if ($LASTEXITCODE) { throw '提取失败' }
    & $py train_actor.py "$d/play$n" --features "$d/states$n" --output $models
    if ($LASTEXITCODE) { throw '训练失败' }
}
~~~

## 本地候选送评

桌面端的[本地持续训练](README.md#本地持续训练)从当前启用的同人数模型开始。每轮预留一段新种子，训练起点至少为 10,000,000，评测从起点加 5,000 开始，下一轮起点再加 10,000。两段各至多 4,096 个种子。三麻、四麻分别记录当前模型和历史。训练、验证和评测按完整半庄隔离。

阶段一采集所有座位。阶段二、三只采集每场轮换的训练席，其余各席独立抽取策略。40% 用当前冻结模型，30% 从历史晋级版本中抽取（缺少时用内置版本），20% 用内置模型，10% 用带随机探索的当前模型。经验回放会核查冻结层、特征提取代码和原始对局摘要，排除旧验证集。阶段三使用末层前馈网络之前的特征，训练 `actor.blocks.5.post_ffn` 的两个权重矩阵以及四个读出参数。只对随机化的弃牌对计算带采样概率修正的策略梯度，编码器学习率为读出层的十分之一。

本地晋级至少使用 24 个独立牌山。候选与当前版本分别坐遍每个座位，与同样的冻结对手交手。每个种子先取全部座位的平均顺位差（当前减候选），再计算样本均值减去 2.07 倍标准误。该近似 95% 区间的下限须大于零，同时一位次数不能减少、末位次数不能增加，平均每局放铳损失的增量不超过 25 点。CPU 使用原生推理，CUDA 模式批量计算神经网络，两者均使用桌面可见信息和合法动作检查。此规则用于单轮筛选，反复尝试会增加偶然晋级的可能，且本地对手与候选同源。

维护者取得导出的 ZIP 后，使用上面的完整离线环境，在**新目录**暂存。可以一次导入三麻、四麻各一个包。只提交一种规则时，另一种规则沿用内置权重及训练报告。以下示例将路径替换成实际文件后执行。

~~~powershell
$d = 'build-next/candidate-review'
$models = "$d/models"
& $py stage_candidates.py 'D:\incoming\actor3-candidate.zip' --output $models
if ($LASTEXITCODE) { throw '候选校验失败' }
~~~

导入器按固定文件名核对大小、SHA-256、许可、模型结构、冻结参数和本地评测，保留本地评测到训练报告的 `local_evaluation` 字段。摘要可检查文件一致性，不能证明提交人身份。此时目录中没有发布清单。保持上述 `$d` 和 `$models`，完成下节所有独立评测及 `certify_actors.py` 验收。只有全部通过并经维护者复核后，才将该目录的权重、报告、清单、许可和修改说明作为一组更新到 `models/actors`，同步更新成绩文档，再按 README 重新打包。导入和本地晋级均不会改写内置权重。

## 冻结验收

评测已发布权重时可跳过训练，先设置 `$models = 'models/actors'` 和新的结果目录 `$d`。每个子目录只接受原权重和原赛程续跑。下表中末种子包含在评测范围内。评测采用严格的可见牌面重建。桌面端另有连续画面确认摸牌后的恢复逻辑，模拟对战和王座回放都没有启用这项容错。

| 项目 | 种子 | 完整半庄 | 判定 |
| --- | --- | ---: | --- |
| 四麻主赛，三家 Mortal v3 | 4100000 至 4101535 | 1,536 | 一位率及 95% Wilson 区间下限均至少 25% |
| 三麻主赛，两家白银 V8 | 4200000 至 4201535 | 1,536 | 一位率及 95% Wilson 区间下限均至少 30% |
| 四麻交叉检查，三家 Mortal S42 | 4300000 至 4300255 | 256 | 独立列出，不混入主赛 |
| 四麻王座回放 | 2026 年留出牌谱 | 256 | 全部完成、无非法动作和非法候选 |

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py arena.py --players 4 --candidate "actor:$models/actor4.safetensors" --rivals mortal --start 4100000 --count 1536 --workers 8 --device cpu --output "$d/final4"
& $py arena.py --players 3 --candidate "actor:$models/actor3.safetensors" --rivals hakugin --start 4200000 --count 1536 --workers 6 --device cpu --output "$d/final3"
& $py arena.py --players 4 --candidate "actor:$models/actor4.safetensors" --rivals s42 --start 4300000 --count 256 --workers 8 --device cpu --output "$d/cross4"
& $py throne_replay.py build-next/data/2026-16.tar --model "$models/actor4.safetensors" --screen --device cpu --split test --count 256 --workers 4 --cache "$d/replay4" --output "$d/throne4.json"
~~~

最后对**独立的复现模型目录**运行下列命令，生成两份验收记录、校验清单和逐场明细。该命令会写入指定权重目录。只核对随附版本时，使用 README 中的自检和打包命令即可。

~~~powershell
& $py certify_actors.py --actors "$d/models" --sanma "$d/final3" --yonma "$d/final4" --cross "$d/cross4" --replay "$d/throne4.json" --csv "$d/matches.csv"
~~~

验收逐场核对种子、起庄、座位、对手、推理次数、点数守恒和终局顺位。忽略同牌的物理副本，区分赤五和普通五。回放依据真人实际选择推进，判断策略与真人动作的一致率，以及双方弃牌当时是否会被立即荣和。回放无法提供模型在真人牌桌上完成半庄的胜率。
