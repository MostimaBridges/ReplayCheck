# ReplayCheck 4 · 同步多环境回放与续跑

用 Gymnasium 原生 SyncVectorEnv 收集动作与状态证据。允许各路独立结束，在下一次调用时自动重置，并从另一进程恢复。默认核对各路当前回合的全部前缀。指定 interval 后只保存最新锚点及其后缀。两种方式的验证范围不同，见 ReplayCheck-v4-ZH.md。

## 运行顺序

解压后在 ReplayCheck4 目录执行。Linux x86_64，CPython 3.12.16。第一条仅需要标准库，会检查发行包校验和、原生对照和续跑数组、原始计时和故障记录。其余命令需要预先安装两组依赖中的一组。运行不需要显示器、GPU 或外部服务。

~~~bash
python3 verify.py
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r stack-A.lock
python -m pip wheel --no-deps . -w rebuilt
python -m pip install --no-deps rebuilt/*.whl
python -m pip check
python examples/quickstart.py
python -m unittest discover -s tests -v
python examples/lanes.py trial
replaycheck --inspect-sync trial/batch.rc
replaycheck --sync trial/batch.rc
python examples/faults.py trial
~~~

trial 必须是未占用目录。B 组请单独建虚拟环境，使用 stack-B.lock。打包时生成的存档只用于相同系统、相同 Python 补丁版本和匹配任务实现。若随包存档被拒绝，请在目标机器用 examples/lanes.py 创建新记录，不要改写版本字段。仓库后续维护以当前源码构建为准；dist/ 中的 4.0.0 wheel 与 evidence/ 是初版归档，不代表后续改动已重新进行性能测试。不要在同一个环境并装旧版 wheel。

## 在现有循环中接入

~~~python
import numpy as np
from replaycheck import SyncSession

with SyncSession("Swimmer-v5", [3, 10], interval=2) as s:
    obs, info = s.reset(seed=[41, 52])
    for tick in range(3):
        obs, reward, terminated, truncated, info = s.step(s.action_space.sample())
    s.save("batch.rc", policy="my-policy-v1", trainer={"ticks": np.int64(3)})

# 新进程只需导入 SyncSession，传入相同策略 ID 和状态规格。
with SyncSession.open("batch.rc", policy="my-policy-v1",
                      spec={"ticks": ("i8", ())}) as restored:
    print(restored.diagnostics, restored.trainer["ticks"])
    print(restored.pending)  # [True, False]
    obs = restored.observation
    obs, reward, terminated, truncated, info = restored.step(
        restored.action_space.sample()
    )
~~~

在训练循环中，s.generators[i] 是第 i 路专用的 NumPy PCG64 生成器。保持各路及批量/环境随机源的底层 PCG64 对象独立；共享对象（即使是不同 Generator 包装同一 bit_generator）会在保存前拒绝。不要从环境内部随机源额外采样。保存时显式传入扁平的数值数组字典，包括自己的参数、计分和隐状态。由调用方提供 policy 标识，建议绑定脚本及配置摘要。 首次保存成功后锁定该标识，直到显式 reset 开始新会话；保存失败不会锁定。恢复必须提供完整键、dtype 和 shape。CLI 的 --sync 会重建环境并核对保留区间，不知道外部调用者期望的策略和数组规格。失败返回 2。未加参数则沿用 V3 单回合文件的元数据检查。 V3 检查拒绝类型错误的基本元数据和不一致的步数，但不会重放物理、解码数组或证明完整存档可恢复。V4 可先执行 `replaycheck --inspect-sync batch.rc`（或调用 `inspect_sync_checkpoint(path)`），只查看元数据和校验和，包括 runtime_match、任务、路数、步数、时间上限和训练状态键。即使运行时版本不同也能显示其差异；这不构造环境、不执行回放，也不代表物理状态或训练状态已通过校验。

## 支持范围

- V4 直接构造同一任务的原生同步向量，TimeLimit 允许各路不同，保留 OrderEnforcing，关闭被动环境检查器。任务仅限 InvertedPendulum、Swimmer、HalfCheetah、Ant、Humanoid 的 v5。支持 1–32 路、各路上限 1–50,000。Gymnasium / MuJoCo 组合锁定为 1.2.2 / 3.3.7 或 1.4.0 / 4.2.0，依赖环境私有字段。只支持 NEXT_STEP，不接收任意现成 wrapper、部分 reset、SAME_STEP、异步向量、渲染或外部回调。
- 构造函数接收每路时间上限，reset 要求每路显式 seed 列表。调用 step 前查看 pending；标为真的路只重置、不消耗传入控制，奖励为 0。为确保整批安全，仍需提交完整、在界内的有限 float32 或 float64 动作。不要把该步当成策略转移。原生 step 若在中途异常，禁止继续保存半批数据，请销毁该会话。
- interval=None 每路只保留当前回合。interval 为 1–50,000 的整数时，非终止的第 N、2N 等步会滚动替换锚点。停止步仍保存为后缀，便于验证终止和截断。若刚重置，后缀可为空。锚点桥接仅通过真实物理推进重新生成派生量，不重建历史奖励。诊断中的 suffix 是逐步验证的长度，不含额外的一次物理推进。
- 仅对规定环境与通过会话执行的 step 提供支持。不能绕过会话操作内部模型或包装器。支持独立的环境、动作空间、观测空间、每路控制器和批量空间 PCG64 状态。不自动保存 Python random、PyTorch、GPU RNG、优化器、经验池、异步 worker、未申报的训练状态、info 或上一步奖励。需要这些数据时应由调用方一并管理。
- 文件为有大小限制的明文 JSON，含逐路校验、头部校验、任务与模型指纹、时钟、随机源及数值数组。不可覆盖同名文件，要求本地文件系统支持硬链接。只读取本人可信存档，不能认证作者或抵抗恶意构造的模拟器状态。校验和不能证明已滚动丢弃的历史。文件上限 64 MiB，内存可能高于文件大小。两个协议均有界读取 JSON，并拒绝重复 JSON 键与非对象根节点；同步回放还会校验任务白名单、版本、动作、维度以及缺失字段。
- 单环境仍可使用 Recorder 和 restore，协议与 V3 相同。这与 SyncSession 的存档格式不同。未发布到软件仓库，CI 配置仅随包提供。

## 重建证据

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/benchmark.py mybench
python examples/lanes.py mybatch
python examples/faults.py mybatch
~~~

benchmark 的输出目录需不存在。timing.csv 保存单次计时，period=0 代表完整前缀。capture.csv 的 -1 代表原生向量。两组结果随包存放于 evidence/A、evidence/B。图表从这两个目录的 timing.csv 直接重算中位数。可在单独的绘图环境安装 matplotlib==3.10.8 后运行 python examples/plot.py myplot.png。examples/lanes.py 可用 --worker 分别运行 oracle、alternate、save、resume 和 branch，目标目录须预建，save 必须先于两个恢复进程。

无需模拟器即可先阅读两组 batch/summary.json、boundary.json、faults.json 和 summary.csv。NPZ 中 trace 的列名见 batch/summary.json，draw 为最后每路 8 个随机数。所有路索引从 0 开始，控制步从 1 开始。
