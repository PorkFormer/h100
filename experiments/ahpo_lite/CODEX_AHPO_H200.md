# 给 H200 本地 Codex 的执行提示词

请直接在当前 H200 主机完成 AHPO-Lite 的实现、验证、双卡训练和离线评测。请实际执行，保留日志和可恢复状态。先查看项目 AGENTS.md、git status、原始启动脚本及运行配置。不要覆盖已有修改、训练目录或 checkpoint，不要清理其他进程、全局 Ray 或 GPU。输出中文报告，区分已执行、未执行和失败。若只拿到此提示词，按下文自行实现分配器与测试。若有同目录 ahpo_lite.py 和 test_ahpo.py，先运行测试，再接入真实项目。

## 1. 只做一个正式实验

复用本机 2×H200 上 Qwen3-4B-Base、DAPO、B64 的 NCBR S100 完整状态，分支续训 S101–S300。方法名 AHPO-Lite，主实验 rho=0.90。比较已有 Fixed NCBR、Vanilla 2K、Vanilla 8K。不要顺带启动其他消融或从头训练。S1–100 保持原 NCBR，后续由当步模型行为自适应，不设人为分阶段长度、不引入 EMA、随机完整组、额外模型或重要性加权。这是 S100 分支干预，不能标成从 Base 全程使用 AHPO。

定位 B64 三条历史 run 的 resolved config、启动命令、代码版本、数据及模板、打分器和 S100。用 NCBR 离线 S100 四集等权 Avg@16 约 37.86% 交叉核对身份。查明训练实际奖励是否以完整轨迹长度和 8192 为惩罚上限，buffer 与系数从本机历史 DAPO 8K 读取，不凭论文默认值推断。若旧 S100 实际惩罚为 2K，主方案仍按完整 8K 奖励续训，清楚标记为联合干预，不能归因给 H 单因素。若找不到唯一匹配的完整 S100、无法确认奖励定义或关键状态缺失，先完成可独立执行的开发和测试，报告具体阻塞，不静默重置状态或换用其他 run。

核对 train_batch_size=64、rollout.n=8、ppo_mini_batch_size=4 题、每步 16 次 actor optimizer update、lr=1e-6。核对 gen_batch_size（历史通常 192）、seed、PPO epochs、clip、token-mean、无 ref-KL、采样和精度等实际值，保持原 B64 配方。优先物理 GPU 5,6，先核对 nvidia-smi、调度分配和空闲情况，使用已授权的该对卡或调度器分配的两张 H200，注意容器逻辑卡号。通过作业系统排队或等卡，避免抢占。单独设置日志、端口、输出目录、实验名和跟踪 ID。记录版本及配置差异。

## 2. 接入位置与目标

优先复用本地 Vanilla DAPO 8K 完整生成路径，从 S100 恢复同一策略。也可沿用 NCBR 两段生成，但必须保留前后缀真实 token IDs、终止状态和对齐的 logprob，严格按 trajectory_id 拼接，无重复 prompt、虚假 EOS 或重复惩罚。旧投稿版 reward_adapter.py 只替换 task delta 并保留前缀惩罚，不能原样复用。不要对只剩 2K 的 Actor batch 做分配。

处理顺序为完整 rollout 至 EOS 或 8192 → 完整 verifier 和原 DAPO 8K 长度惩罚一次 → 按原正确性指标动态过滤和补采 → 保留 64 个完整组，每组 8 条 → 用完整轨迹计算原 DAPO/GRPO advantage → 全局分配 H → 截取 actor 数据 → PPO 更新。保持原来的 old logprob 定义及策略快照。首版允许先完整计算 old logprob，再切 actor；分开计时。不要让短截断改变奖励、过滤、补采或组内归一化。若代码将 advantage 和 actor update 合并，拆出两个步骤之间的钩子。新功能由默认关闭的配置项控制，兼容旧运行。

令 T_ij 为完整有效 response token 数，遵循旧代码的 EOS 口径，不含 prompt/pad。A_ij 为实际完整序列的有符号标量优势。确认有效 token 上 A 恒定，不能对已广播的优势沿长度求和。若实际实现为逐 token 不同的优势，改为逐 token 累积 A_ijk² 并另写测试，不可擅取第一个值。对每个真实采样组 i 选择共同 H_i，候选为 2048,3072,4096,5120,6144,7168,8192。

- C_i(h) = Σ_j min(T_ij,h)
- V_i(h) = Σ_j A_ij² min(T_ij,h)
- 最小化 Σ_i C_i(H_i)，约束 Σ_i V_i(H_i) ≥ 0.90 Σ_i V_i(8192)。

这是全局覆盖率，不是每组达标。不得将 A² 写进 PPO loss。用 float64、真实 token 整数成本和多选背包求解。DP 按额外 token 成本保存最大覆盖量和回溯选择，剪掉成本更高且覆盖不优的状态。总能量为零选择最短长度并单列标记。保留双精度容差。参考模块 allocate(T,A,rho,grid) 输入 [64,8]，返回 horizons、actor_tokens、full_tokens、base_tokens、coverage、zero_energy。仅在分配时对稳定组顺序按 run_seed 和 global_step 确定性置乱以处理并列，分配完按 UID、trajectory_id 还原，不改变 PPO 顺序和训练 RNG。多轮补采注意 UID 唯一性。全局分配一次，广播映射或在 driver 完成后再分片。禁止按 rank 或 4 题 mini-batch 独立求解。

按 min(T,H_i) 保留连续前缀，物理截短、unpad/repack，检查 response/input_ids、attention、positions、优势、old/rollout logprob、importance weights 和其他逐 token 字段。保留最后一个有效 response token 的正确因果移位。不要仅 mask loss 后仍执行完整 8K 反传。完整奖励、长度、正确率和采样统计单独保留，防止终端奖励被切掉后重算。沿用 DAPO 的有符号优势、clipping 和实际保留 token 的 token-mean，核实 FSDP、动态 microbatch 累积后分母与单卡等价，记录不同 H 引入的权重变化。不声称无偏恢复 Full 梯度。

## 3. 先验收再训练

1. CPU 测试包含小组穷举最优性、混合长短、零能量、并列、组排序及还原、重复补采、EOS/边界、恢复同一步重放。rho=1 可能跳过零优势 token，强制全长对照请设置 grid=[8192]。
2. 用 S100 生成并缓存真实完整 batch，固定轨迹、权重和采样。离线扫描 rho=0.8/0.9/0.95/1，仅报告，不根据测试集改主参数。断言真实覆盖率达标、每组同 H、总成本介于 2K 和完整之间。测分配器时间和峰值内存。
3. 双卡重放同一 batch。强制 grid=[8192] 对照标准 DAPO 8K；强制 grid=[2048] 对照完整奖励的 2K prefix loss。仅在旧 NCBR 奖励完全一致时比较旧路径。验证完整奖励、过滤 UID、优势一致；对混合 H 比较物理裁剪与全长 masked reference 的保留 token logprob、loss、梯度范数、梯度方向和单步参数差异。先测重复运行的 BF16 漂移，报告最大误差及容差，异常先修复。检查双卡无死锁、实际送入 actor 的非 padding token、显存、forward/backward 时间。
4. 从完整 S100 在隔离目录冒烟 S101–103，检查 optimizer、scheduler、RNG、数据游标及 step 连续，验证保存后重启可恢复。正式训练重新从原 S100 恢复，不能带入 smoke 的更改。若显存不足仅调整等效 microbatch/packing，保持有效批量、归一化和 16 次更新。

## 4. 正式执行与交付

验收通过立即启动一个可恢复的双卡正式任务，目标 global_step=300（新增 200 步）。按本机作业系统或持久会话运行，记录启动命令、job ID/PID、日志和恢复命令，监控到完成。每 25 步保存轻量诊断与可用验证结果，每 50 步保留可恢复状态，先查磁盘。原训练目录保持只读。失败从最后完整 checkpoint 恢复，不能重复启动。

每步保存 JSONL。报告真实覆盖率、2K 固定覆盖率、active/full/base tokens、H 分布、每组实际保留比例、正负优势后缀保留率、超过 2K/4K 比例、8K 截断率、续写恢复和净增益、reward、entropy、KL、clip fraction、grad norm、optimizer steps、分配/rollout/old_logprob/actor 的耗时、显存、GPU-hours。分别记录候选与过滤后数据。抽样核查稀有长正确回答与稀有长错误回答的预算差异。覆盖率仅是代理，不能宣称恢复 90% 的真实梯度或性能。

按历史协议评测 S200、S300，复用同源 S100；资源允许加 S150、S250。8K 自然生成，每题 16 次，AIME24/25、AMC23、MATH500，复用相同模板、seed、采样参数、两卡分片和 scorer。原轨迹截断至 2K/4K 重判，保存 0→1、1→0、到达边界概率和条件恢复率。报告 Avg@16、Pass@16、四集等权均值、长度 P50/P90、按题配对 bootstrap 95% CI。比较相同步与累计 GPU-hours，分支成本加上共享 S1–100，无法核实则仅比较续训区间。不得用测试集选 checkpoint。输出中文报告、CSV、配置、代码 diff、测试日志及训练曲线。明确是否实际跑完、与基线的差异及未完成项。
