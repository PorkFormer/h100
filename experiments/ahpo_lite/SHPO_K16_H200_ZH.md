# SHPO-K16 双 H200 算法实现与训练计划

本文件可直接作为训练机 Codex 的任务说明。请在 H200 本地实现 SHPO（Selective Horizon Policy Optimization），完成重放、双卡验收和主实验，保留可复跑命令与报告。本文只定义计划，仓库尚未接入 SHPO 训练入口。

**所有回答自然生成至 EOS 或 8192。每步 64 个入训组中，最多 16 组更新全文，其余组只更新前 2048。** 训练、开发集和离线评测均不做同前缀分支采样。没有额外续写、辅助模型、奖励塑形或逐 token 信用分配。

## 1. 算法规格

每题独立采样 8 条回答。先按原 Floor6 实验的完整结果计算 DAPO 奖励、长度惩罚、筛组和优势。对最终保留的全局批次，按原顺序整理 64×8 的三个数组。

- T 为有效响应长度，包含实际生成的 EOS，排除 prompt 和 padding。
- r2 为原响应 ID 的前 min(T, 2048) 个位置的原始二元判分。
- r8 为完整响应的原始二元判分。两次使用同一个 tokenizer、解码规则、标准答案和 verifier。短回答直接复用 r8。不得重新分词、补 EOS、强制作答或把评分程序异常当作错误答案。

每组需求分数为所有判分发生变化的回答在 2K 后的 token 数之和。未对变对和已对变错均计入。分数只用于选长度，不进入奖励或优势。下面给出参考逻辑，输入已按全局保留顺序排列。

```python
import numpy as np

def shpo(T, r2, r8, k=16):
    t, b, y = map(np.asarray, (T, r2, r8))
    if t.ndim != 2 or not t.size or t.dtype.kind not in "iu":
        raise ValueError("expected nonempty integer [groups, responses]")
    if not (type(k) is int and 0 <= k <= len(t)):
        raise ValueError("invalid group quota")
    if np.any((t < 1) | (t > 8192)):
        raise ValueError("invalid lengths")
    for x in (b, y):
        if x.shape != t.shape or not np.isin(x, [0, 1]).all():
            raise ValueError("invalid labels")
    if np.any((t <= 2048) & (b != y)):
        raise ValueError("inconsistent short labels")
    t = t.astype(np.int64)
    demand = ((b != y) * np.maximum(t - 2048, 0)).sum(axis=1)
    order = np.argsort(-demand, kind="stable")[:k]
    selected = order[demand[order] > 0]
    horizon = np.full(len(t), 2048, dtype=np.int64)
    horizon[selected] = 8192
    return demand, horizon, np.minimum(t, horizon[:, None])
```

同分时按全局入训顺序稳定排序。若只有 7 组需求非零，就只选 7 组。入选组的 8 条都完整更新，含判错回答。未入选组保留原组和最终优势。K 限制的是完整更新组数，不能解释为 25% 的 token 预算。给定最多 K 组，Top-K 最大化所选组的需求分数之和，不能保证准确率或梯度最优。

与 [NCBR-Flip](ncbr_flip/README.md) 的区别在于只用两档窗口和全局名额。不要调用旧的最长翻转长度分配器，不叠加 Floor6 的覆盖率、简单题阈值或背包。K=0 表示长判短训，K=64 仍会跳过零需求组的尾段，完整 8K 对照应单独实现。

## 2. H200 本地接入

1. 查看 AGENTS.md、git status、当前 HEAD、本地改动和调度器分配，保留已有训练环境、权重和输出目录。用 `rg -n 'ahpo/floor_tokens|ahpo/actor_tokens|easy_count|prefix_diagnostics|offline-eval-v2-n16'` 定位本地真正的 Floor6 训练器、启动脚本、离线评测和解析后的配置。远程仓库可能只有实验参考包。
2. 建议在 `experiments/ahpo_lite/shpo/` 增加分配器、单测、日志重放及启动说明。沿用本地配置结构，增加默认关闭的 `shpo` 选窗方式和 `top_k_groups=16`。关闭时原路径不变。只记录模式可旁算 SHPO，但必须沿用原更新。
3. 在完整筛组和优势计算后、物理裁剪前全局选一次。保存全局保留序号、UID、trajectory_id 和原行号，核验 64 个完整组、每组 8 条、轨迹唯一。若已分片，汇总元数据后统一决策，按 ID 回填。不能每卡或每个 mini-batch 各选 16 组。
4. 复用已有 actor 裁剪与打包逻辑。按有效响应位置同步裁剪响应、旧 logprob、优势及相关 mask，保留 prompt 和位置对齐。原生 PPO clip、熵、KL、优化器和 token-mean 归约算法保持不变，分母按实际全局有效位置计。仅屏蔽 loss 时单独标注，不能据此声称节约前向计算。
5. 每步保存分数、选中组数、两方向变化计数、候选/入训/实际更新 token 数、正负优势尾部保留率、熵、KL、裁剪率、触顶率和各阶段耗时。持久化配置、版本、命令、数据指纹和恢复点。生成请求数应与同批原流程一致。

## 3. 先验收再长训

- CPU 单测覆盖 T 为 2048、2049、4096、8192，判分双向变化、全零、同分、非零组不足 K、K 为 0 和组数、缺失标签、重复 ID、重排还原。用小批穷举检验目标最大值。最小算例为三组各有一条变化回答，长度依次 3000、6100、6100，K=1 时应选第二组，分数依次 952、4052、4052。
- 旧 Lite 重放可复用 [已有 ZIP 读取与统一窗口搜索](ncbr_flip/replay.py) 的 batches 和 matched_length，另写 SHPO 统计。只读 formal/trajectories.jsonl 里 h 非空的行，保留日志组顺序。每个 step 单独选组。4K 判分仅供诊断，不参与排序。
- 在原始 AHPO-Lite B64 S101–200 日志上，历史重放校验值为 100 步共 51,200 条入训回答，118,109,716 个完整响应 token，K16 更新 100,632,044 个。2K 未对、最终正确的 8,672 条中，4,887 条完整保留。再限制 4K 也未对、T 大于 4096 时为 1,246/1,404。先核对输入版本及顺序，勿调整算法迎合数字。它们只反映旧轨迹覆盖，不能当作新训练效果。
- 双卡冒烟先用固定批次验证关闭和只记录模式与原路径一致。应用模式下，对照全长前向加相同前缀 mask 与物理裁剪，核验有效 ID、全局分母、loss 和梯度。容差由同路径重复误差校准。检查一张卡与两张卡选组一致，连续两步与保存恢复两步一致。发生错位、额外生成、超额选组或非有限值时先修复再长训。

## 4. 正式训练

复用原 Qwen3-4B-Base、DAPO-Math answer-audit-v1、双 H200、每轮初始 192 组、入训 64 组、每组 8 条、PPO mini-batch 4 组、1 epoch、每步 16 次优化器更新。核对学习率 1e-6、输入上限 1024、生成上限 8192、原长度惩罚及采样参数。以原 run 实际配置核实差异，避免更改其他训练变量。

优先从共同的完整 Floor6 S100 恢复，核验 actor、优化器、scheduler、各 rank RNG、dataloader 游标和 rollout 版本。若只余 HF 权重，可用于评测。需要重建时从 Base 共享训练一次到 S100，沿用 200 步的学习率计划，完整保存后供各组独立恢复。S200 冒烟不能代替 S100 开始的干预。

| 优先级 | 实验 | 实施方法 |
|---|---|---|
| P0 | Floor6 | 原覆盖率 0.90、easy_count 6、额外效率权重关闭 |
| P0 | SHPO-K16 | 使用本文选窗，其他参数一致 |
| P0 | 同预算统一窗口 | 在该组自己的每步批次旁算 K16 的更新 token 总数，再二分求全批共用的 2048–8192 整数上限，使总数最接近目标，同差取短。记录实际预算偏差 |
| P1 | K8、K32 | 只改变完整更新名额 |
| P1 | 最终正确排序 | 按最终正确回答的 2K 后 token 总量选前 16 个正分组，检验双判分是否有独立价值 |
| P1 | 随机选择 | 在正需求组中按固定种子无放回随机抽取与 K16 相同数目的组，记录实际 token 差异 |

先串行完成 P0 的 S101–120 技术检查，通过后各自恢复至 S200。每 20 步保存完整状态、HF 和相同开发集验证结果，额外导出 S150。保持相同题序生成规则及初始随机状态，记录实际候选与入训顺序。策略更新后各组数据会自然分化。P1 在 P0 后按算力安排，不用测试集选择最佳 K 或修改主终点。

## 5. 验证是否解决后期退化

主终点为 S200 四集等权 8K Avg@16。报告各组相对共同 S100 的变化、K16 减 Floor6 和 K16 减统一窗口。分别判断是否减缓退化、是否超过 S100、是否节省实际成本。

沿用 `offline-eval-v2-n16-continuous-2shard`、原 math_dapo verifier、tokenizer、模板、题序和 seed_rule。AIME2024、AIME2025、AMC23、MATH500 共 600 题，每题 16 条独立自然回答，每个检查点 9,600 条。温度 1、top_p 1、top_k −1、重复惩罚 1、master_seed 42。仅从原 ID 截取 2K、4K、8K 重判。各集内按题配对 bootstrap 10,000 次，种子 20261224，保留整题的 16 条，报告 95% 区间。单次训练不能估计训练种子波动。

- 同报 Pass@16、2K/4K 正确率、2K 前与 2K–4K 自然错误结束率、4K 后正确及错误、触顶率。后几项用全部回答为分母。单列 2K 未结束且未对的比例与其最终成功率。
- 同报生成、actor 更新、在线验证和离线评测耗时及 GPU 小时。报告平均和 P90 推理长度、每千生成 token 正确数。简单题集合可按独立开发集 S100 的 2K 内结束且答对率至少 75% 冻结，报告题数，空集记缺失。
- 4K 后延迟成功的完整保留率要同时报告分子与分母。若长解本身消失，即使覆盖率很高也不代表恢复。若与最终正确排序的选组近似重合，不能把效果归因于双判分。若仅改变回答长度、未提高长预算表现，明确报告负结果。

交付本地代码差异、复跑命令、单测和双卡验收结果、完整训练配置、按步 CSV、逐题指标和中文结论。保持原始题目、轨迹与权重在训练机上。
