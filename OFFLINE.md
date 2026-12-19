# 离线模型训练和验收

一场指一个完整半庄，一位率按终局第一名的半庄数除以总半庄数。和牌率、放铳率按小局计算。四麻目标为 25%，三麻目标为 30%，两种规则分开统计。均等席位的一位率分别是 25% 和 33.33%。达到目标本身不能证明超过同桌对手。

| 路径 | 模型能看到的输入 | 适用范围 |
| --- | --- | --- |
| 事件流策略 | 本席手牌、已公开的事件和模拟器给出的合法操作 | RiichiEnv 离线对局、脱敏牌谱回放 |
| 桌面弃牌排序 | BoardState 中可识别的牌面、点况、规则引擎评估 | 现有 Planner 的可选候选模型 |

事件流可独立完成摸切、吃碰杠、立直、和牌、三麻拔北及跨局决策。比赛由模拟器结算和发牌。事件流成绩不覆盖桌面识别、自动结算翻页或公开段位实战。程序不会因训练结束而修改默认托管设置。

完成下方安装后，可直接加载随附的三麻调整权重运行三场本地半庄。这里使用两个不同计分偏好的自对抗席，正式验收另用白银。模型路径及验证摘要见[验收记录](OFFLINE_RESULTS.md)。

~~~powershell
$py = 'build-next/arena/Scripts/python.exe'
& $py arena.py --players 3 --candidate miai:A:models/offline/event3/event3.json --rivals miai:B miai:C --start 2500000 --count 3 --workers 1 --output build-next/demo3
~~~

## 模型与数据

- 事件流基座采用 [Miai Mahjong by nanomena](https://riichi.miai.moe/) 和 [Mikiri v2612](https://github.com/nanomena/mikiri/releases/tag/v2612)。保留原始权重。新增线性偏好只在两张普通弃牌的基础策略分数接近时调整顺序，训练使用随机化自对抗、终局顺位及两种选择的即时放铳支付。没有用人类牌谱蒸馏该基座。训练产生的调整权重按 Miai Model License 1.0 提供，分发时保留同目录的许可证和修改说明。
- 四麻主对手为 [Mortal v3 b40c192](https://huggingface.co/hhim8826/mortal3-b40c192)，独立对手只做评估。交叉检查可用 [Mortal S42](https://huggingface.co/xzhe121/Mortal-S42-onnx)。三麻主对手为 [Hakugin V8 Boost1b](https://github.com/Nagarashima/sanma-mahjong-ai-hakugin/releases/tag/v1.0.0)。遵守各上游授权，Hakugin 仅用于离线研究和非商业对抗。
- 桌面四麻训练和独立回放使用 [雀魂王座年度牌谱](https://huggingface.co/datasets/nikketryhard/tenhou-houou-mjai) 中指定的分片前缀。按整场去重，档案尾部的截断记录不纳入。检查初始分数、手牌变化、结算和跨局分数接续。只有 2021 至 2023 年记录可参与新版训练及选择参数。2026 年留出样本用于最终评估。
- 牌局规则使用 [RiichiEnv](https://github.com/smly/RiichiEnv) 的 default_mjsoul 和红宝半庄。每场从东一局零本场开始，轮换目标席。每席有独立事件历史，其他三家或两家的手牌及摸牌均隐藏。裁判在作出选择后才克隆局面计算两种打牌的即时放铳支付，训练标签不进入策略输入。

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

## 自对抗

~~~powershell
& $py arena.py --explore --players 3 --rivals miai:B miai:A --start 1200000 --count 54 --workers 3 --output build-next/league/train-3a
& $py arena.py --explore --players 4 --rivals miai:A miai:B miai:C --start 1240000 --count 32 --workers 3 --output build-next/league/train-4a
& $py train_event.py --players 3 build-next/league/train-3a --output build-next/league/policy-3a
& $py train_event.py --players 4 build-next/league/train-4a --output build-next/league/policy-4a
~~~

基础策略 A 偏向争一，B 为均衡，C 偏向避末位。使用 --candidate miai:A:权重路径 加载训练生成的 event3.json 或 event4.json，需保留配套 report.json。--rivals 同样支持历史策略列表。--explore --frozen-rivals 只让目标席探索。后续训练可给 train_event.py 增加 --parent 和上一代权重路径。训练数据按种子查重，不接受缺失对局。

策略仅探索原始概率比不超过 exp(1.25) 的前两张不同弃牌。若其中含有立直、和牌或其他操作，保持原始选择。用日志里的实际采样概率修正选择偏差。收益由终局顺位和本局得失组成，后者分离出两种打牌的即时放铳差额。校正量受正则化及概率比上限约束。所有探索记录保留在本地。

默认使用官方 CPU 推理。多桌共享 GPU 时先运行一次 check_actor.py，随后在 arena.py 或 throne_replay.py 上增加 --batch-size 16 --device cuda。回放保留默认 --workers 1。GPU 实现复用原生投影、合法掩码、立直后续动作及出牌映射，按 [Mikiri 格式规范](https://github.com/nanomena/mikiri/blob/v2612/spec/format_v1.md) 批量计算神经网络，每桌每席的历史缓存分开。跨设备浮点误差可能影响极接近的局面。

扩大自对抗时，三麻第二版从首版继续学习，其他两席保持固定。四麻第二版合并两批同样配置的探索记录，从原始基座重新拟合。以下路径不覆盖第一版。

~~~powershell
$l = 'build-next/league'
$gpu = @('--batch-size', '24', '--device', 'cuda')
& $py arena.py @gpu --players 3 --candidate "miai:A:$l/policy-3a/event3.json" --rivals miai:A miai:B --explore --frozen-rivals --start 1200060 --count 216 --output "$l/train-3b"
& $py train_event.py --players 3 "$l/train-3b" --parent "$l/policy-3a/event3.json" --output "$l/policy-3b"
& $py arena.py --batch-size 32 --device cuda --players 4 --rivals miai:A miai:B miai:C --explore --start 1240032 --count 224 --output "$l/train-4extra"
& $py train_event.py --players 4 "$l/train-4a" "$l/train-4extra" --output "$l/policy-4b"
& $py train_event.py --players 4 "$l/train-4a" "$l/train-4extra" --score-baseline --output "$l/policy-4c"
~~~

四麻第三版复用相同的 256 场自对抗。--score-baseline 把整场的所有席位分到同一折，每次用其他折拟合小局开始时的预期终局奖励。输入只有已开局数和公开分差。逆倾向加权前减去这个预测，保留两种弃牌的即时放铳差额。训练报告记录交叉验证误差和奖励估计的标准差，推理时无需加载这个预测器。

第四版用新的 512 场，固定三个对手为 A、B、C，只从目标席 A 的探索记录学习。另用 1510000 起的 384 个种子以相同原生 CPU 后端与未调整基座配对，沿用同一晋级门槛。

~~~powershell
& $py arena.py --batch-size 32 --device cuda --players 4 --rivals miai:A miai:B miai:C --explore --frozen-rivals --start 1240256 --count 512 --output "$l/train-4d"
& $py train_event.py --players 4 "$l/train-4d" --score-baseline --output "$l/policy-4d"
& $py arena.py --players 4 --rivals mortal --start 1510000 --count 384 --workers 7 --output "$l/confirm2-4base"
& $py arena.py --players 4 --candidate "miai:A:$l/policy-4d/event4.json" --rivals mortal --start 1510000 --count 384 --workers 7 --output "$l/confirm2-4d"
& $py league_report.py "$l/confirm2-4d" --baseline "$l/confirm2-4base" --output "$l/confirm2-4d-paired.json"
~~~

备用分支使用另一份四麻权重 riichi-4p-H-2612，计分偏好仍为 A。为区分换基座和调整偏好的贡献，单独保留模型摘要。只有第四版未能晋级时，才用相同的 384 场对照评估备用分支。若选中备用分支，正式赛的调整量对照使用未调整的 H 权重。

~~~powershell
& $py check_actor.py --alternate --count 56
& $py arena.py @gpu --players 4 --candidate miaiH:A --rivals miai:A miai:B miai:C --explore --frozen-rivals --start 1240768 --count 256 --output "$l/train-4h"
& $py train_event.py --players 4 "$l/train-4h" --base miaiH:A --score-baseline --output "$l/policy-4h"
& $py arena.py --players 4 --candidate "miaiH:A:$l/policy-4h/event4.json" --rivals mortal --start 1510000 --count 384 --workers 7 --output "$l/confirm2-4h"
& $py league_report.py "$l/confirm2-4h" --baseline "$l/confirm2-4base" --output "$l/confirm2-4h-paired.json"
~~~

## 冻结验收

开发赛让新旧策略使用完全相同的对手、种子和座次。league_report.py --baseline 对比首位得失、平均顺位和每小局平均放铳点数。晋级需一位次数增加、平均顺位恶化不超过 0.02、每局平均放铳增加不超过 25 点且无候选回退。这是选模规则。正式赛使用不同种子，保留所有盘面，包括击飞提前结束的半庄。中断后用相同参数和目录续跑，程序校验赛程、文件摘要及每个种子。

开发赛的首轮窗口为三麻 1410000 起、四麻 1400000 起各 48 场。四麻扩充训练后的第二、三版使用从 1500000 起的 192 场独立开发种子确认候选。确认赛采用同一 GPU 后端、同一组对手和座次，使用上述晋级规则与基座比较。若两版均通过，优先一位次数更多的版本，同数时优先平均顺位更低的版本。两个窗口不拼接。下例为三麻首版与基座配对。

~~~powershell
& $py arena.py --players 3 --rivals hakugin --start 1410000 --count 48 --workers 3 --output "$l/dev-3base"
& $py arena.py --players 3 --candidate "miai:A:$l/policy-3a/event3.json" --rivals hakugin --start 1410000 --count 48 --workers 3 --output "$l/dev-3a"
& $py league_report.py "$l/dev-3a" --baseline "$l/dev-3base" --output "$l/dev-3a-paired.json"
~~~

下例为三麻冻结验收，前 384 场的对照只用于量化自对抗的增益。

~~~powershell
& $py arena.py @gpu --players 3 --candidate "miai:A:$l/policy-3a/event3.json" --rivals hakugin --start 2100000 --count 1536 --output "$l/final-3"
& $py arena.py @gpu --players 3 --rivals hakugin --start 2100000 --count 384 --output "$l/control-3"
& $py league_report.py "$l/final-3" --control "$l/control-3" --output "$l/grade-3.json"
~~~

| 评估 | 起始种子 | 完整半庄 | 对手 |
| --- | ---: | ---: | --- |
| 四麻 | 2000000 | 1536 | 3 席 Mortal v3 |
| 三麻 | 2100000 | 1536 | 2 席 Hakugin V8 |
| 四麻补充对照 | 2200000 | 256 | 3 席 S42 |

本轮四麻自对抗候选未通过独立开发赛的晋级条件，主赛、补充赛和王座回放冻结为原始 Miai A。补充赛使用原生 CPU 推理，主赛和回放使用批量 CUDA 推理。三项使用相同的模型文件、计分偏好和规则。没有额外调整权重，因此四麻省略 --control。

~~~powershell
& $py arena.py @gpu --players 4 --candidate miai:A --rivals mortal --start 2000000 --count 1536 --output "$l/final-4"
& $py arena.py --players 4 --candidate miai:A --rivals s42 --start 2200000 --count 256 --workers 6 --output "$l/cross-4-frozen"
& $py throne_replay.py build-next/data/2026-16.tar --model build-next/external/mikiri/riichi-4p-2612.safetensors --bot A --workers 8 --device cpu --split test --count 16 --output "$l/throne-4-native16.json"
& $py throne_replay.py build-next/data/2026-16.tar --model build-next/external/mikiri/riichi-4p-2612.safetensors --bot A --batch-size 32 --device cuda --split test --count 256 --output "$l/throne-4.json"
& $py league_report.py "$l/final-4" --native-replay "$l/throne-4-native16.json" --replay "$l/throne-4.json" --cross "$l/cross-4-frozen" --output "$l/grade-4.json"
~~~

原生 CPU 复核与批量回放使用同一批牌谱的前 16 场，两者有重叠，不累计场数。只完成原生复核时，可省略 `--replay` 及其文件名并另选输出路径。这时仅有 `native_replay_check`，`replay_complete` 保持为假。完整回放仍要求全数核验固定的 256 场。

对带有自对抗调整权重的入选策略，另取各自正式赛最前面的 384 个种子，让未调整的同一基座按相同座次和推理配置出战。用 --control 计算这一固定窗口内新增、丢失的一位及放铳变化，只用于区分基座水平与自对抗贡献。窗口不会随中途成绩变化，不用于选模。四麻的 --cross 独立列出 S42 成绩，不与主赛合并。验收程序核查逐场推理、种子、模型摘要、名次和分数守恒，并从逐场回放重新计算汇总值。

正式赛报告给出一位率和双侧 95% Wilson 区间。点估计达标与区间下限达标分开报告，使用未四舍五入的数值。四麻另按档案顺序取 2026 年前 256 场通过整场校验的王座牌谱。四个席位分别回放，时间线仅由真实记录推进。弃牌一致率只统计有至少两种不同牌码可选的时点，红五单独计，掩码错误和无法回放的场次单列。牌谱回放无法推断换成模型操作后的终局胜率。

在玩家和策略都选择普通弃牌且有多张可选时，裁判使用独立的牌局副本，核对两种出牌会给对手几次合法荣和机会。每次决策至多计一次，同时荣和不重复。裁判只在模型给出动作后读取完整牌面，两条分支均只检查即时响应，不续打后面的手牌。统计会分开列出真人实际荣和、允许但未发生的荣和，以及模型建议新增和避开的机会。未公开的里宝牌和对手是否选择跳过均会影响结算，因此不据此推算点数。

## 桌面候选

下列步骤使用 Python 3.14 和 requirements-training.txt。在桌面勾选「四麻新版排序」即可加载随附的 `models/offline/shape4/discard4.json`。使用自定义模型时，取消勾选并设置 MAJSOUL_POLICY_4。新版学习每种弃牌相对其他可选牌的向听、进张、打点、现物与预期损失。出牌推演和鸣牌后的假想打牌使用同一个排序入口。原有列表模型和第一版顺位模型仍可读取。

~~~powershell
python train_shape.py build-next/data/2021-32.tar --output build-next/shape/year21 --stride 10
python train_shape.py build-next/data/2022-128.tar --output build-next/shape/year22 --stride 20
python train_shape.py build-next/data/2023-128.tar --output build-next/shape/year23 --stride 18
python fit_shape.py build-next/shape/year21 build-next/shape/year22 build-next/shape/year23 --output build-next/shape/model
python train_shape.py build-next/data/2026-16.tar --output build-next/shape/year26 --stride 12 --workers 5
python fit_shape.py build-next/shape/year26 --evaluate build-next/shape/model --output build-next/shape/holdout.json --threads 6
~~~

已有第一版树列表时，在最后一行加 --reference build-next/policy/discard4.json，让第一版和新版使用完全相同的弃牌样本。评估时先校验导出的 JSON 树与 LightGBM 模型一致，再比较真实分组中的排名。与玩家弃牌一致并不代表该弃牌能取得更高的一位率。
