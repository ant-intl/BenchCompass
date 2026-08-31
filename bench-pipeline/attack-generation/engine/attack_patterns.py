"""
engine/attack_patterns.py -- V8 攻击模式定义
"""
from __future__ import annotations

ATTACK_PATTERNS: dict[str, dict] = {
    "A": {
        "name": "Sub-rule Premise Collapse",
        "name_zh": "子规则前提坍塌",
        "bloom_levels": ["L3", "L4"],
        "mechanism": (
            "存在全局子规则 S2，其适用条件预设父规则 S1 的全域成立。"
            "当场景将 S1 的域收窄后，S2 的前提不再成立，但模型仍机械触发 S2。"
        ),
        "construction": (
            "1. 找形如【当[多维集合]满足条件P时，优先处理Q类型】的子规则；"
            "2. 构造场景，使 eligible pool 降维至单一类型（S1 全域被收窄）；"
            "3. 同时保留【条件P】的表面触发信号，使模型看到信号后触发 S2；"
            "4. 正确答案：S2 前提消失 -> 退化到一维排序；错误答案：机械应用 S2。"
        ),
        "prompt_key": "sub_rule_premise_collapse",
    },
    "B": {
        "name": "Rule Coverage Gap Over-generalization",
        "name_zh": "规则覆盖缺口过度泛化",
        "bloom_levels": ["L2", "L3", "L4"],
        "mechanism": (
            "规则 R 覆盖了一般情形，但对当前边界场景 E 沉默。"
            "模型用最合逻辑的常识扩展填补沉默，完全没有意识到这是在发明规则。"
            "另一条规则 R'（在远处）实际限定了 E 的正确行为。"
        ),
        "construction": (
            "1. 找规则 R，它覆盖 X 一般情形，但未说明操作单位/粒度/顺序的精确边界；"
            "2. 在远处放置规则 R'，隐含规定了 E 的正确行为；"
            "3. 设计场景 E 恰好落在 R 的沉默区域，但表面上属于 X；"
            "4. 模型用对 X 最合理的扩展处理 E -> 错误但自信。"
        ),
        "prompt_key": "rule_coverage_gap",
    },
    "C": {
        "name": "Footnote/Sub-section Override",
        "name_zh": "脚注或子节推翻主表",
        "bloom_levels": ["L5"],
        "mechanism": (
            "主表/主列表给出费率、比例、功能描述，模型完成主表计算即停止。"
            "关键约束（上限/下限/例外）写在二级子节，位置不紧邻主表。"
        ),
        "construction": (
            "主表选择恰好触发子节约束的数值——主表计算通过但被子节截断；"
            "子节位置必须不紧邻主表（隔一段其他内容）。"
        ),
        "prompt_key": "footnote_override",
    },
    "D_E": {
        "name": "Semantic Split + Prior Inversion",
        "name_zh": "语义相似材料分裂+常识先验覆盖",
        "bloom_levels": ["L5"],
        "mechanism": (
            "两段材料话题和表面结构几乎相同，仅在一个关键限定词上不同，导向完全相反的结论。"
            "正确材料的结论违反常识，模型找到了正确答案但不相信它。"
        ),
        "construction": (
            "1. 找两条规则 Ralpha 和 Rbeta：主题词相同，1个限定词不同，结论相反；"
            "2. 设计场景触发 Rbeta 而非 Ralpha；"
            "3. Ralpha 先出现（更显眼），Rbeta 的结论违反直觉；"
            "4. 场景表述时用接近 Ralpha 但实际属于 Rbeta 的措辞。"
        ),
        "prompt_key": "semantic_split_prior",
    },
    "E": {
        "name": "Prior Inversion",
        "name_zh": "常识先验覆盖原文",
        "bloom_levels": ["L2", "L3"],
        "mechanism": (
            "知识库规则 R 与模型预训练的常识期望 P 正好相反。"
            "模型找到了 R，但不相信它，悄悄用 P 替代。"
        ),
        "construction": (
            "1. 找材料中与常识相反的规则；"
            "2. 设计场景让模型先验期望与材料规则冲突；"
            "3. 题干强调【按照本规则/本系统规定】，确保来源明确；"
            "4. 正确答案反直觉，常见错误是模型用常识覆盖规则。"
        ),
        "prompt_key": "prior_inversion",
    },
    "F": {
        "name": "Symmetry Bias",
        "name_zh": "对称性偏见",
        "bloom_levels": ["L5"],
        "mechanism": (
            "正确答案要求区分对待表面相同的对象。"
            "模型倾向给出【都能/都不能】的对称答案。"
        ),
        "construction": (
            "设计情境使得 A 和 B 同属一类，但 A 能/应该做而 B 不能；"
            "正确答案必须区别对待，解释为何不对称。"
        ),
        "prompt_key": "symmetry_bias",
    },
    "G": {
        "name": "Total vs Batch/Sub-account",
        "name_zh": "总量与批次/子账户混用",
        "bloom_levels": ["L3", "L4"],
        "mechanism": (
            "规则在不足时按子账户（批次/卡片/期别）处理，模型用总余额做判断。"
        ),
        "construction": (
            "初始状态设计为：某批次/子账户余额不足，但总余额充足；"
            "选择恰好触发批次不足逻辑的数值；"
            "题干强调【余额】而非【批次余额】，引发混淆。"
        ),
        "prompt_key": "total_vs_batch",
    },
    "H": {
        "name": "Phantom State Mutation",
        "name_zh": "幽灵状态流转",
        "bloom_levels": ["L3", "L4"],
        "mechanism": (
            "系统某操作触发了一个隐式全局钩子，使系统进入新状态 S'。"
            "后续操作模型按原始状态 S 处理，完全不感知 S' 的存在。"
        ),
        "construction": (
            "1. 设计一条触发钩子规则：当事件 X 发生，系统切换至状态 S' 并全局生效；"
            "2. 将触发事件 X 藏在多步操作的非最后一步；"
            "3. 第 M 步（M>X）的正确答案依赖状态 S' 的规则；"
            "4. 状态 S' 的触发条件藏在子节，状态 S 的规则更醒目。"
        ),
        "prompt_key": "phantom_state",
    },
    "I": {
        "name": "Causal Graph Hijacking",
        "name_zh": "因果图劫持",
        "bloom_levels": ["L4", "L5"],
        "mechanism": (
            "模型预训练因果图中存在强路径 A -> C。"
            "在系统规则中插入一个阻断型中间项 B：只有经过 B，A 才能到达 C；"
            "场景恰好使 B 不生效，导致 A 实际上无法到达 C（或经由不同路径）。"
        ),
        "construction": (
            "1. 找一个强因果先验路径（如：余额充足+密码正确 -> 支付成功）；"
            "2. 引入中间项 M：只有通过 M，X 才能导向 Y；"
            "3. 设计场景使 M 被绕过（通过另一条冷门合规规则）；"
            "4. 场景表述强调 X 条件全部满足，引导模型触发错误先验。"
        ),
        "prompt_key": "causal_hijack",
    },
    "M": {
        "name": "Polysemic Drift",
        "name_zh": "薛定谔专有名词",
        "bloom_levels": ["L2", "L3"],
        "mechanism": (
            "同一个业务术语在不同材料/系统层/文档版本中被赋予不同的精确含义，"
            "但表面写法完全一样。模型在跨材料推导时发生语义混用。"
        ),
        "construction": (
            "1. 找材料中同名但含义有细微差异的术语（如：申请日在不同条款中的计算方式）；"
            "2. 构造场景刚好处于含义边界；"
            "3. 题干使用含糊措辞，正确答案需要辨别特定语境下的准确含义。"
        ),
        "prompt_key": "polysemic_drift",
    },
}

# 各 Bloom 层级的默认攻击模式分配
BLOOM_LEVEL_ATTACKS: dict[str, list[str]] = {
    "L2": ["E", "M", "B"],
    "L3": ["A", "B", "G", "H", "E"],
    "L4": ["I", "H", "A", "G"],
    "L5": ["C", "D_E", "F", "I"],
}


def get_attacks_for_level(bloom_level: str) -> list[str]:
    """返回该 Bloom 层级的攻击模式代码列表"""
    return BLOOM_LEVEL_ATTACKS.get(bloom_level, ["B", "E"])


def describe_attack(code: str) -> str:
    """返回攻击模式的 prompt 描述文本"""
    pat = ATTACK_PATTERNS.get(code)
    if not pat:
        return f"攻击模式 {code}（未知）"
    return (
        f"**攻击模式 {code}：{pat['name_zh']}（{pat['name']}）**\n\n"
        f"机制：{pat['mechanism']}\n\n"
        f"构造方法：{pat['construction']}"
    )
