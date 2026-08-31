"""
engine/qc_gate.py — Step 4: 质量门禁

D1: 纯 Python 脚本检查（无 LLM）
D2*/D3/D4/D6: 单次 LLM 调用（qc 角色，qc_combined.jinja2）
D5: 隔离式盲评（evaluator 角色，只传 context + 题干，绝不传 answer）

输出 QCResult；append-only 写入 iter{N}/step4_qc_results.jsonl（resume 支持）
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .config_loader import ExperimentConfig
from .evidence_pack import materialize_question_context
from .llm_client import LLMClient
from .models import KnowledgeChunk, LLMUsage, Question
from .rubric_policy import placeholder_rubrics, source_bound_rubrics

logger = logging.getLogger(__name__)

_TEMPLATE_DIR = Path(__file__).parent.parent / "config" / "prompts"
_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATE_DIR)),
    undefined=StrictUndefined,
    autoescape=False,
)

# ─── 数据结构 ─────────────────────────────────────────────────────────────────

@dataclass
class D1Result:
    pass_: bool
    failures: list[str] = field(default_factory=list)


@dataclass
class D2D3D4Result:
    d2_traceable: bool = True
    d2_reason: str = ""
    d3_distractors_ok: bool = True
    d3_reason: str = ""
    d4_explanation_ok: bool = True
    d4_reason: str = ""
    d6_benchmark_ok: bool = True
    d6_reason: str = ""
    overall_suggestion: str = ""
    usage: Optional[LLMUsage] = None


@dataclass
class D5Result:
    can_answer_without_hint: bool = False   # True 表示 D5 能在无 answer 情况下答对 → 质量警告
    d5_answer: str = ""
    d5_reason: str = ""
    usage: Optional[LLMUsage] = None


@dataclass
class QCResult:
    qid: str
    d1: D1Result
    d2d3d4: Optional[D2D3D4Result] = None
    d5: Optional[D5Result] = None
    overall_pass: bool = False
    qc_usage: Optional[LLMUsage] = None     # d2d3d4 usage（主 QC LLM 用量）
    d5_usage: Optional[LLMUsage] = None     # d5 usage（隔离评审用量）
    reject_reason: str = ""                  # 如果 overall_pass=False，汇总原因


def _qc_result_from_record(rec: dict) -> QCResult:
    d2_fields = [
        "d2_traceable",
        "d2_reason",
        "d3_ok",
        "d3_reason",
        "d4_ok",
        "d4_reason",
        "d6_benchmark_ok",
        "d6_reason",
    ]
    d2d3d4 = None
    if any(rec.get(k) is not None for k in d2_fields):
        d2d3d4 = D2D3D4Result(
            d2_traceable=bool(rec.get("d2_traceable", True)),
            d2_reason=str(rec.get("d2_reason") or ""),
            d3_distractors_ok=bool(rec.get("d3_ok", True)),
            d3_reason=str(rec.get("d3_reason") or ""),
            d4_explanation_ok=bool(rec.get("d4_ok", True)),
            d4_reason=str(rec.get("d4_reason") or ""),
            d6_benchmark_ok=bool(rec.get("d6_benchmark_ok", True)),
            d6_reason=str(rec.get("d6_reason") or ""),
        )

    d5 = None
    if rec.get("d5_answered") is not None or rec.get("d5_answer") or rec.get("d5_reason"):
        d5 = D5Result(
            can_answer_without_hint=bool(rec.get("d5_answered", False)),
            d5_answer=str(rec.get("d5_answer") or ""),
            d5_reason=str(rec.get("d5_reason") or ""),
        )

    return QCResult(
        qid=str(rec.get("qid") or ""),
        d1=D1Result(
            pass_=bool(rec.get("d1_pass", False)),
            failures=list(rec.get("d1_failures") or []),
        ),
        d2d3d4=d2d3d4,
        d5=d5,
        overall_pass=bool(rec.get("overall_pass", False)),
        reject_reason=str(rec.get("reject_reason") or ""),
    )


# ─── D1: 纯 Python 脚本检查 ──────────────────────────────────────────────────

# CoT 残留模式：常见推理链标记
_COT_PATTERNS = [
    r"^(首先|第一步|Step\s*1|Let me|Let's\s+think|思考[:：])",
    r"<think>",
    r"\d+\.\s+(首先|然后|接着|最后)",
]
_COT_RE = re.compile("|".join(_COT_PATTERNS), re.IGNORECASE | re.MULTILINE)
_BLOOM_EXTERNAL_ARBITRATION_PATTERNS = [
    "特别法优于一般法",
    "特殊法优于一般法",
    "specific law prevails",
    "lex specialis",
    "普通法",
    "common law",
    "ordinary negligence",
    "一般过失",
    "合同特别约定",
    "contractual special term",
]
_BLOOM_WEAK_ANALOGY_PATTERNS = [
    "参照",
    "类比",
    "类似定义模式",
    "definition pattern",
    "by analogy",
]
_BLOOM_LEARNING_OBJECTIVE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?"
    r"(?:explain|describe|calculate|compute|construct|apply|interpret|define|identify|compare|distinguish|list|understand|estimate|evaluate|assess|demonstrate|discuss|formulate)\b",
    re.IGNORECASE,
)
_BLOOM_GOOD_FAITH_RE = re.compile(r"善意|good\s+faith", re.IGNORECASE)
_BLOOM_RECKLESS_RE = re.compile(r"鲁莽|疏忽|reckless|neglig", re.IGNORECASE)
_BLOOM_L3_UNGROUNDED_STRATEGY_RE = re.compile(
    r"是否(?:适当|合适|可取|应该|应当)|策略是否|should\s+.*(?:wait|invest|adopt)|"
    r"(?:appropriate|advisable)\s+(?:strategy|approach)",
    re.IGNORECASE,
)
_BLOOM_RULE_SUPPORT_RE = re.compile(
    r"\b(?:shall|must|required|requires?|need(?:s)?\s+to|should|only\s+if|subject\s+to|may\s+not|cannot)\b|"
    r"规定|必须|应当|不得|须|需要|要求|条件|适用|不适用|仅当|除非|限于",
    re.IGNORECASE,
)
_BLOOM_MCQ_OPTIONS_IN_OPEN_QA_RE = re.compile(
    r"(?:^|\s)A[.)]\s+.+(?:^|\s)B[.)]\s+.+(?:^|\s)C[.)]\s+.+(?:^|\s)D[.)]\s+",
    re.IGNORECASE | re.DOTALL,
)
_BLOOM_HIDDEN_SOURCE_RE = re.compile(
    r"根据(?:提供的|给出的)?(?:材料|文章|文本|上下文)|"
    r"according to (?:the )?(?:provided|given) (?:material|text|definitions)|"
    r"provided definitions|given definitions|based on the material",
    re.IGNORECASE,
)
_BLOOM_L1_CLAUSE_LOCATOR_RE = re.compile(
    r"根据(?:[^，。？]{0,40})?(?:条款|第\s*[\d.一二三四五六七八九十]+\s*条)|"
    r"according to (?:clause|section)\s*[\d.]",
    re.IGNORECASE,
)
_BLOOM_L1_INTERNAL_CASE_LOCATOR_RE = re.compile(
    r"(?:Good\s*Practice|Case\s*Study)\s*\d+|"
    r"(?:良好实践|良好實踐|案例|个案)[^，。？\n]{0,12}(?:\d+|[一二三四五六七八九十])",
    re.IGNORECASE,
)
_BLOOM_SYLLABUS_REF_RE = re.compile(
    r"学习成果|learning outcome|指示性内容|indicative content|syllabus|"
    r"\bUNIT\s+\d+\b|\bLO\d+\b",
    re.IGNORECASE,
)
_BLOOM_LOW_VALUE_TOPIC_RE = re.compile(
    r"前言作者|署名(?:撰写|作者)|foreword author|"
    r"发布(?:会议|背景)|publication background|conference|webinar|"
    r"章节(?:数量|数目)|(?:how many|number of) (?:chapters|sections|products)|"
    r"technical annex(?:位置|location|record|records|记录)|位于(?:技术)?附件|技术附件(?:记录|位置|载明)|"
    r"Reading\s*\d+|阅读材料|study guide|topics and readings|"
    r"ExampleBank|示例银行|银行识别码|"
    r"专家组(?:名称)?|工作组(?:名称)?|which (?:expert group|task force)|"
    r"learning licence|discussion forum|technical tutor|student support|"
    r"读者假设|reader assumptions|foolish assumptions",
    re.IGNORECASE,
)
_BLOOM_L5_DEFINITION_ONLY_RE = re.compile(
    r"\b(?:means|includes?|does not include|doesn't include|shall not include|"
    r"not include|excludes?|for the avoidance of doubt)\b|"
    r"定义|是指|包括|不包括|不包含|排除|为免(?:生)?疑义",
    re.IGNORECASE,
)
_BLOOM_L5_EXPLICIT_ARBITRATION_RE = re.compile(
    r"\b(?:notwithstanding|prevails?|override|overrides|subject to|in case of conflict|"
    r"where there is a conflict|except where|takes precedence|give priority to|priority)\b|"
    r"优先|冲突|抵触|不一致|以[^。；\n]{1,80}为准|另有规定|尽管|受限于|除非|例外适用|取代|覆盖",
    re.IGNORECASE,
)
_BLOOM_SOFT_ESTIMATE_RE = re.compile(
    r"\b(?:estimate[sd]?|estimated|approximately|approx\.?|about|around|some|roughly|"
    r"most|many|likely|may|might|could|tends?\s+to|expected\s+to)\b|"
    r"估计|约(?!定|束|款)|大约|大致|大概|一些|多数|大多数|可能|通常|倾向",
    re.IGNORECASE,
)
_BLOOM_OPERATIONAL_RULE_RE = re.compile(
    r"\b(?:shall|must|required|requires?|need(?:s)?\s+to|only\s+if|subject\s+to|"
    r"may\s+not|cannot|is\s+deemed|valid\s+only|eligible|cut-?off|limit|threshold|"
    r"within\s+\d+\s+(?:day|days|hour|hours))\b|"
    r"规定|必须|应当|不得|须|需要|要求|条件|适用|不适用|仅当|除非|限额|阈值|截止|生效|字段|责任",
    re.IGNORECASE,
)
_BLOOM_RULE_CONTENT_LEAK_RE = re.compile(
    r"(?:规则|條款|条款|第\s*[\d.一二三四五六七八九十]+\s*条)[^。？\n]{0,90}"
    r"(?:规定|規定|要求|明确|明確|但书规定|則規定|则规定)",
    re.IGNORECASE,
)
_BLOOM_PSEUDO_SCENARIO_RE = re.compile(
    r"(?:负责人|部门|团队|机构|银行|公司)[^。？\n]{0,30}"
    r"(?:希望|想要|打算|计划|計劃)[^。？\n]{0,50}"
    r"(?:根据|依据|参考|基于)[^。？\n]{0,25}"
    r"(?:材料|报告|行业估计|统计|趋势|规则|条款)",
    re.IGNORECASE,
)
_BLOOM_DOMAIN_ANCHOR_RE = re.compile(
    r"支付|清算|結算|结算|银行|銀行|账户|賬戶|参与者|參與者|汇款|匯款|付款|收款|"
    r"贸易融资|貿易融資|反洗钱|反洗錢|合规|合規|制裁|对账|對賬|"
    r"人民币|人民幣|数字人民币|數字人民幣|兑出|兌出|"
    r"\b(?:payment|clearing|settlement|bank|account|participant|remittance|transfer|"
    r"trade finance|AML|CFT|compliance|sanction|reconciliation|treasury|ledger|"
    r"liquidity|beneficiary|currency|FPS|CHATS|SWIFT|ISO\s*20022|RMB|HKD|USD|EUR|QR)\b",
    re.IGNORECASE,
)
_BLOOM_L3_BUSINESS_ACTION_RE = re.compile(
    r"处理|處理|发起|發起|提交|清算|結算|结算|入会|入會|申请|申請|迁移|遷移|"
    r"对账|對賬|复核|覆核|审查|審查|审核|審核|核查|評估|评估|尽职审查|盡職審查|"
    r"风险评级|風險評級|风险评估|風險評估|客户准入|客戶准入|开户|開戶|筛查|篩查|"
    r"兑出|兌出|汇款|匯款|付款|收款|操作|"
    r"\b(?:process|initiate|submit|settle|clear|onboard|apply|migrate|reconcile|"
    r"review|audit|assess|evaluate|screen|rate|onboard|redeem|remit|route|operate|handle)\b",
    re.IGNORECASE,
)
_BLOOM_L2_ABSTRACT_POLICY_TREND_RE = re.compile(
    r"监管(?:机构)?的?核心任务|监管工作重心|监管重点[^。？\n]{0,30}(?:演变|扩展|变化)|"
    r"实际演变|发生了怎样的扩展|supervisory focus|regulatory focus",
    re.IGNORECASE,
)
_BLOOM_HAIRCUT_REQUIREMENT_RE = re.compile(r"扣[減减]率|haircut", re.IGNORECASE)
_BLOOM_HAIRCUT_BODY_TRIGGER_RE = re.compile(
    r"扣[減减]率|haircut|实际(?:可)?(?:获得|取得|融得|提供|得到)?(?:多少|金额|流动资金|流動資金|融资额)|"
    r"(?:可获得|可取得|能获得|能取得)[^。？\n]{0,30}(?:多少|金额|流动资金|流動資金)|"
    r"低于(?:票据)?面值|风险控制|風險控制|市场风险|市場風險",
    re.IGNORECASE,
)
_BLOOM_TRANSACTION_CONTEXT_RE = re.compile(
    r"提现|提現|转账|轉賬|付款|支付|汇款|匯款|收款|交易|指令|放行|执行|執行|"
    r"\b(?:withdrawal|transfer|payment|remittance|transaction|instruction|execute|release)\b",
    re.IGNORECASE,
)
_BLOOM_BLOCKING_ACTION_RE = re.compile(
    r"拒绝|拒收|不应执行|不應執行|不可执行|不可執行|不得执行|不得執行|不予放行|暂停|暫停|冻结|凍結|"
    r"拦截|攔截|阻止|终止|終止|hold|reject|block|freeze|suspend|stop|not\s+execute|may\s+not\s+proceed",
    re.IGNORECASE,
)
_BLOOM_BLOCKING_SUPPORT_RE = re.compile(
    r"拒绝|拒收|暂停|暫停|冻结|凍結|拦截|攔截|不得|不应|不應|不可|不能|"
    r"未获授权|未獲授權|未经授权|未經授權|获授权|獲授權|授权|授權|"
    r"核实|核實|认证|認證|身份|户名|戶名|姓名|匹配|一致|同名|收款人|付款指示|"
    r"\b(?:reject|block|freeze|suspend|stop|pause|hold|must\s+not|may\s+not|cannot|only\s+if|"
    r"unauthori[sz]ed|authori[sz]ed|authenticat(?:e|ion)|verify|verification|screen(?:ing)?)\b",
    re.IGNORECASE,
)
_BLOOM_REGULATOR_REPORT_ACTION_RE = re.compile(
    r"向[^。；\n]{0,20}(?:金管局|监管|監管|监管当局|監管當局)[^。；\n]{0,20}(?:上报|上報|汇报|匯報|报告|報告)|"
    r"(?:上报|上報|汇报|匯報|报告|報告)[^。；\n]{0,20}(?:金管局|监管|監管|监管当局|監管當局)|"
    r"\breport(?:ing)?\s+to\s+(?:the\s+)?(?:regulator|authority|HKMA)\b",
    re.IGNORECASE,
)
_BLOOM_CONFIRMED_EVENT_RE = re.compile(r"已确认|已確認|\bconfirmed\b", re.IGNORECASE)
_BLOOM_SUSPECTED_EVENT_RE = re.compile(
    r"告警|警报|警報|疑似|可能|怀疑|懷疑|声称|聲稱|尚未确认|未确认|未確認|"
    r"\b(?:alert|suspected|possible|potential|claim(?:ed)?|unconfirmed)\b",
    re.IGNORECASE,
)
_BLOOM_CLAUSE_REF_RE = re.compile(r"(?:第\s*)?\d+(?:\.\d+){1,3}\s*(?:条|條)?", re.IGNORECASE)
_BLOOM_OPTIONAL_EXTRA_RULE_RUBRIC_RE = re.compile(
    r"(?:或|或者|or)\s*(?:指出|说明|說明|识别|識別|解释|解釋|提及|关联|關聯|引用|答出|"
    r"identify|explain|mention)",
    re.IGNORECASE,
)
_BLOOM_EXAMPLE_SCOPE_RE = re.compile(r"如|例如|例如：|例如:|\bsuch as\b|\be\.g\.", re.IGNORECASE)
_BLOOM_NEGATIVE_EXAMPLE_SCOPE_CONCLUSION_RE = re.compile(
    r"(?:不(?:属于|屬於|是)|并非|並非|不是)[^。；\n]{0,16}(?:敏感(?:个人|個人)?资料|交易|適用|适用|范围|範圍)|"
    r"(?:职业|職業|账户升级|賬戶升級|升级|升級)[^。；\n]{0,20}(?:不(?:属于|屬於|是)|并非|並非|不是)",
    re.IGNORECASE,
)
_BLOOM_USER_FUNDS_AVAILABILITY_ACTION_RE = re.compile(
    r"(?:不能|不得|不可|不应|不應|无法|無法)[^。；\n]{0,24}(?:立即|马上|即時|即时)[^。；\n]{0,32}"
    r"(?:可用|入账|入賬|记入|記入|贷记|貸記|标记|標記|充值|available|make\s+available|mark\s+as\s+available)|"
    r"(?:必须|必須|应|應|需|需要)[^。；\n]{0,24}(?:延迟|延遲|暂缓|暫緩|等待)[^。；\n]{0,32}"
    r"(?:可用|入账|入賬|记入|記入|充值|available)|"
    r"(?:可用余额|可用餘額|available\s+balance)",
    re.IGNORECASE,
)
_BLOOM_USER_FUNDS_AVAILABILITY_SUPPORT_RE = re.compile(
    r"可用|可運用|可运用|立即運用|立即运用|即時運用|即时运用|"
    r"\b(?:available|availability|make\s+available|immediately\s+utili[sz]e|usable\s+balance)\b",
    re.IGNORECASE,
)
_BLOOM_PRINCIPLE_ONLY_RISK_SUPPORT_RE = re.compile(
    r"minimi[sz]e[^。;\n]{0,80}(?:risk|risks)|strictly\s+control[^。;\n]{0,80}(?:risk|risks)|"
    r"risk\s+management|manage[^。;\n]{0,60}(?:risk|risks)|"
    r"风险管理|風險管理|管理[^。；\n]{0,30}风险|管理[^。；\n]{0,30}風險|控制[^。；\n]{0,30}风险|控制[^。；\n]{0,30}風險",
    re.IGNORECASE,
)
_BLOOM_SOURCE_QUOTE_ELLIPSIS_RE = re.compile(r"……|…|\.{3,}")
_BLOOM_WITHDRAWAL_CONTEXT_RE = re.compile(r"提现|提現|提款|\bwithdrawal\b", re.IGNORECASE)
_BLOOM_WITHDRAWAL_DECISION_RE = re.compile(
    r"(?:提现|提現|提款|withdrawal)[^。；\n]{0,48}(?:暂停|暫停|暂缓|暫緩|拒绝|拒絕|不予|放行|执行|執行|hold|release|reject|suspend)|"
    r"(?:暂停|暫停|暂缓|暫緩|拒绝|拒絕|不予|hold|reject|suspend)[^。；\n]{0,36}(?:提现|提現|提款|withdrawal)",
    re.IGNORECASE,
)
_BLOOM_WITHDRAWAL_SUPPORT_RE = re.compile(
    r"提现|提現|提款|\bwithdrawal\b|付款指示|支付指令|交易指令|"
    r"(?:支付|付款|交易)[^。；\n]{0,32}(?:拒绝|拒絕|暂停|暫停|暂缓|暫緩|放行|核验|核實|认证|認證)|"
    r"\b(?:payment|transaction)[^.;\n]{0,48}(?:hold|reject|suspend|release|verify|authenticate)",
    re.IGNORECASE,
)
_BLOOM_OPERATIONAL_FAILURE_CAUSAL_RE = re.compile(
    r"(?:共同|直接|从而|因此|导致|導致|造成|引致)[^。；\n]{0,40}"
    r"(?:互通|受理|扫码|掃碼|二维码|二維碼|系统|系統|接口|匹配|解析|兼容|支付)[^。；\n]{0,40}"
    r"(?:失败|失敗|不兼容|无法完成|無法完成|阻断|阻斷)|"
    r"(?:互通|受理|扫码|掃碼|二维码|二維碼|系统|系統|接口|匹配|解析|兼容|支付)[^。；\n]{0,40}"
    r"(?:失败|失敗|不兼容|无法完成|無法完成|阻断|阻斷)[^。；\n]{0,40}"
    r"(?:由于|由於|因为|因為|源于|源於|导致|導致|造成)",
    re.IGNORECASE,
)
_BLOOM_OPERATIONAL_FAILURE_SUPPORT_RE = re.compile(
    r"互通|受理|扫码|掃碼|二维码|二維碼|QR|兼容|不兼容|接口|匹配|解析|interoperab|"
    r"acceptance|accepted|compatib|incompatib|interface|matching|parse|parsing",
    re.IGNORECASE,
)
_BLOOM_PEP_RISK_ONLY_SUPPORT_RE = re.compile(
    r"政治人物|\bPEP(?:s)?\b|prominent\s+public\s+function|"
    r"proportionate\s+measures|fair\s+treatment|unnecessary\s+barriers|"
    r"lower\s+risks?\s+than\s+non-Hong\s+Kong\s+PEPs|"
    r"风险相称|風險相稱|公平对待|公平對待|不必要(?:地)?阻碍|不必要(?:地)?阻礙",
    re.IGNORECASE,
)
_BLOOM_PEP_FRAUD_ACTION_RE = re.compile(
    r"授权支付诈骗|授權支付詐騙|诈骗|詐騙|欺诈|欺詐|fraud|scam|"
    r"拦截资金|攔截資金|冻结资金|凍結資金|资金拦截|資金攔截|"
    r"账户[^。；\n]{0,24}(?:全面)?功能限制|賬戶[^。；\n]{0,24}(?:全面)?功能限制|"
    r"全面功能限制|限制[^。；\n]{0,20}(?:账户|賬戶|服务|服務)|"
    r"\b(?:intercept|freeze|block|restrict|suspend)[^.;\n]{0,36}(?:funds?|account|service)\b",
    re.IGNORECASE,
)
_BLOOM_PEP_FRAUD_ACTION_SUPPORT_RE = re.compile(
    r"授权支付诈骗|授權支付詐騙|诈骗|詐騙|欺诈|欺詐|fraud|scam|"
    r"拦截|攔截|冻结|凍結|限制|暂停|暫停|终止|終止|可疑交易|可疑活動|"
    r"\b(?:intercept|freeze|block|restrict|suspend|suspicious\s+transaction|STR)\b",
    re.IGNORECASE,
)
_BLOOM_AT_LEAST_TWO_CONTROLS_RE = re.compile(
    r"至少[^。？\n]{0,20}(?:两|二|2)[^。？\n]{0,20}(?:项|个|类)?[^。？\n]{0,24}"
    r"(?:控制措施|监管要求|監管要求|措施|controls?|requirements?)",
    re.IGNORECASE,
)
_BLOOM_CAPITAL_BUFFER_RE = re.compile(
    r"缓冲资本|緩衝資本|资本缓冲|資本緩衝|buffer\s+capital|capital\s+buffer",
    re.IGNORECASE,
)
_BLOOM_CAPITAL_BODY_TRIGGER_RE = re.compile(
    r"缓冲资本|緩衝資本|资本缓冲|資本緩衝|资本|資本|损失吸收|損失吸收|财务保障|財務保障|financial|capital|loss",
    re.IGNORECASE,
)


def _compact_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.translate(str.maketrans({
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "‐": "-",
        "‑": "-",
        "–": "-",
        "—": "-",
    }))
    return re.sub(r"\s+", "", normalized).lower()


def _semantic_compact_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.translate(str.maketrans({
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "，": ",",
        "。": ".",
        "／": "/",
        "、": ",",
    }))
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", normalized.lower())


def _body_leaks_source_rule(body: str, source_quotes: list[str]) -> bool:
    """Detect obvious cases where an open Bloom prompt gives away the rule text."""
    body_norm = _semantic_compact_text(body)
    if not body_norm:
        return False
    for quote in source_quotes:
        quote_norm = _semantic_compact_text(str(quote))
        if len(quote_norm) < 36:
            continue
        window_hits = 0
        for start in range(0, max(0, len(quote_norm) - 18 + 1), 9):
            window = quote_norm[start:start + 18]
            if len(window) >= 18 and window in body_norm:
                window_hits += 1
                if window_hits >= 3:
                    return True
    return False


_NORMATIVE_NUMERIC_RE = re.compile(
    r"\d{1,2}:\d{2}|\d+(?:\.\d+)?\s*[%％]|\d+(?:\.\d+)?\s*(?:percent|per cent)\b",
    re.IGNORECASE,
)
_NORMATIVE_RULE_TEXT_RE = re.compile(
    r"\b(?:shall|must|required|requires?|not less than|at least|only|during the period|by \d{1,2}:\d{2})\b|"
    r"必须|必須|不得|至少|不低于|不低於|限于|限於|仅限|僅限|期间|期間|前",
    re.IGNORECASE,
)


def _body_leaks_normative_numeric_rule(body: str, source_quotes: list[str]) -> bool:
    """Detect prompts that copy several rule thresholds/windows from the evidence."""
    body_nums = set(_NORMATIVE_NUMERIC_RE.findall(body or ""))
    if len(body_nums) < 2:
        return False
    quote_text = "\n".join(str(q) for q in source_quotes)
    if not _NORMATIVE_RULE_TEXT_RE.search(quote_text):
        return False
    quote_nums = set(_NORMATIVE_NUMERIC_RE.findall(quote_text))
    return len(body_nums & quote_nums) >= 3


def _quote_supported_by_context(quote: str, context: str) -> bool:
    """Leniently verify that a generator quote is actually grounded in the chunk."""
    raw = (quote or "").strip()
    if not raw:
        return False
    compact_context = _compact_text(context)
    candidates = [
        raw,
        raw.strip(" \t\r\n\"'“”‘’「」『』《》()（）[]【】.,，。；;:："),
    ]
    for candidate in candidates:
        compact_quote = _compact_text(candidate)
        if compact_quote and compact_quote in compact_context:
            return True

    # The model sometimes uses ellipses in otherwise faithful snippets.
    parts = [
        _compact_text(part)
        for part in re.split(r"[……\.]{2,}|…", raw)
        if len(_compact_text(part)) >= 8
    ]
    return bool(parts) and all(part in compact_context for part in parts)


def _contains_unsupported_pattern(text: str, patterns: list[str], context: str) -> str:
    compact_context = _compact_text(context)
    for pattern in patterns:
        if pattern.lower() in (text or "").lower() and _compact_text(pattern) not in compact_context:
            return pattern
    return ""


def _looks_like_learning_objective(quote: str) -> bool:
    stripped = re.sub(r"^\s*(?:\d+[.)]\s*)?", "", quote or "").strip()
    return bool(_BLOOM_LEARNING_OBJECTIVE_RE.search(stripped))


def _is_soft_estimate_without_rule(text: str) -> bool:
    return bool(_BLOOM_SOFT_ESTIMATE_RE.search(text or "")) and not _BLOOM_OPERATIONAL_RULE_RE.search(text or "")


def _bloom_static_failures(question: Question, chunk: KnowledgeChunk) -> list[str]:
    """
    Deterministic Bloom clean checks that should not depend on an LLM judge.

    These checks target failure modes seen in the pilot:
    - source_quotes not actually present in the material
    - L5 questions using external legal/common-sense arbitration principles
    - L4/L5 answers built from weak analogy instead of material-backed rules
    """
    bloom_level = getattr(question, "bloom_level", "") or ""
    if not bloom_level:
        return []

    failures: list[str] = []
    source_quotes = [q for q in (getattr(question, "source_quotes", []) or []) if str(q).strip()]
    context = chunk.content or ""

    unsupported_quotes = [q for q in source_quotes if not _quote_supported_by_context(str(q), context)]
    if unsupported_quotes:
        failures.append(f"Bloom source_quote not found in context: {unsupported_quotes[0][:80]}")
    non_contiguous_quotes = [
        q for q in source_quotes
        if _BLOOM_SOURCE_QUOTE_ELLIPSIS_RE.search(str(q))
        and _compact_text(str(q)) not in _compact_text(context)
    ]
    if non_contiguous_quotes:
        failures.append(
            "Bloom source_quote uses ellipsis/non-contiguous stitching; quote one continuous material span: "
            f"{str(non_contiguous_quotes[0])[:80]}"
        )

    if bloom_level in {"L4", "L5"} and len(source_quotes) < 2:
        failures.append(f"Bloom {bloom_level} requires at least two material-backed source_quotes")
    if bloom_level in {"L1", "L2", "L3", "L4", "L5"} and source_quotes and all(
        _looks_like_learning_objective(str(q)) for q in source_quotes
    ):
        failures.append("Bloom source_quotes are learning objectives rather than substantive rules or facts")

    rubrics = [str(r).strip() for r in (getattr(question, "rubrics", []) or []) if str(r).strip()]
    source_bound = source_bound_rubrics(rubrics)
    if source_bound:
        failures.append(
            "Bloom rubrics must be source-neutral answer criteria, not material lookup/citation tasks: "
            f"{source_bound[0][:80]}"
        )
    placeholders = placeholder_rubrics(rubrics)
    if bloom_level in {"L2", "L3", "L4", "L5"} and placeholders:
        failures.append(f"Bloom rubrics contain placeholder/non-substantive criterion: {placeholders[0][:80]}")
    optional_extra_rule_rubrics = [
        r for r in rubrics
        if _BLOOM_OPTIONAL_EXTRA_RULE_RUBRIC_RE.search(r) and _BLOOM_CLAUSE_REF_RE.search(r)
    ]
    if bloom_level in {"L2", "L3", "L4", "L5"} and optional_extra_rule_rubrics:
        failures.append(
            "Bloom rubrics must not add optional extra rule branches or named clauses beyond the required answer: "
            f"{optional_extra_rule_rubrics[0][:80]}"
        )

    body_and_answer = "\n".join([
        question.body or "",
        question.answer or "",
        question.explanation or "",
        getattr(question, "reference_answer", "") or "",
        "\n".join(getattr(question, "rubrics", []) or []),
    ])
    if _BLOOM_HIDDEN_SOURCE_RE.search(question.body or ""):
        failures.append("Bloom question refers to hidden material instead of being standalone")
    if bloom_level == "L1" and _BLOOM_L1_CLAUSE_LOCATOR_RE.search(question.body or ""):
        failures.append("Bloom L1 closed-book question uses hidden clause/section locator")
    if bloom_level == "L1" and _BLOOM_L1_INTERNAL_CASE_LOCATOR_RE.search(question.body or ""):
        failures.append("Bloom L1 closed-book question uses an internal good-practice/case-study locator")
    if _BLOOM_SYLLABUS_REF_RE.search(body_and_answer):
        failures.append("Bloom question is based on syllabus or learning-objective metadata rather than substantive content")
    if _BLOOM_LOW_VALUE_TOPIC_RE.search(body_and_answer):
        failures.append("Bloom question targets document metadata/trivia rather than substantive financial rules or concepts")
    if bloom_level in {"L3", "L4", "L5"} and not _BLOOM_DOMAIN_ANCHOR_RE.search(body_and_answer):
        failures.append("Bloom question lacks payment/clearing/banking/trade-finance domain anchoring")
    if bloom_level in {"L3", "L4", "L5"} and _BLOOM_PSEUDO_SCENARIO_RE.search(question.body or ""):
        failures.append("Bloom question uses a pseudo business scenario based on reading material/report/rules instead of a real operational task")
    if bloom_level == "L2" and _BLOOM_L2_ABSTRACT_POLICY_TREND_RE.search(question.body or ""):
        failures.append("Bloom L2 asks for an abstract policy-trend listing rather than a bounded domain misconception or rule boundary")
    if bloom_level == "L3" and not _BLOOM_L3_BUSINESS_ACTION_RE.search(question.body or ""):
        failures.append("Bloom L3 scenario lacks a concrete payment-domain business action")

    weak_analogy = _contains_unsupported_pattern(body_and_answer, _BLOOM_WEAK_ANALOGY_PATTERNS, context)
    if bloom_level in {"L4", "L5"} and weak_analogy:
        failures.append(f"Bloom {bloom_level} uses unsupported analogy marker: {weak_analogy}")
    if (
        bloom_level == "L3"
        and _BLOOM_L3_UNGROUNDED_STRATEGY_RE.search(question.body or "")
        and not _BLOOM_RULE_SUPPORT_RE.search("\n".join(str(q) for q in source_quotes))
    ):
        failures.append("Bloom L3 asks for a normative strategy judgement without a material-backed rule")
    if bloom_level == "L3" and source_quotes and all(_is_soft_estimate_without_rule(str(q)) for q in source_quotes):
        failures.append("Bloom L3 uses a soft descriptive estimate/statistic as a deterministic application rule")
    if (
        bloom_level in {"L2", "L3", "L4", "L5"}
        and question.question_type == "open_qa"
        and _BLOOM_MCQ_OPTIONS_IN_OPEN_QA_RE.search(question.body or "")
    ):
        failures.append("Bloom open QA body contains MCQ-style A/B/C/D options")
    if bloom_level in {"L2", "L3", "L4", "L5"} and _BLOOM_RULE_CONTENT_LEAK_RE.search(question.body or ""):
        failures.append("Bloom open QA body leaks rule content; cite rule/term names only and leave rule text to context")
    if bloom_level in {"L2", "L3", "L4", "L5"} and _body_leaks_source_rule(question.body or "", source_quotes):
        failures.append("Bloom open QA body overlaps heavily with source_quotes, making the item answerable without context")
    if bloom_level in {"L3", "L4", "L5"} and _body_leaks_normative_numeric_rule(question.body or "", source_quotes):
        failures.append("Bloom open QA body copies multiple rule thresholds/time windows from source_quotes, making the item answerable without context")
    if (
        bloom_level in {"L2", "L3", "L4"}
        and _BLOOM_HAIRCUT_REQUIREMENT_RE.search("\n".join([question.answer or "", question.explanation or "", "\n".join(rubrics)]))
        and not _BLOOM_HAIRCUT_BODY_TRIGGER_RE.search(question.body or "")
    ):
        failures.append("Bloom rubric/answer requires haircut or actual financing amount, but the question does not ask for amount or risk-control analysis")
    if (
        bloom_level in {"L3", "L4", "L5"}
        and _BLOOM_TRANSACTION_CONTEXT_RE.search(question.body or "")
        and _BLOOM_BLOCKING_ACTION_RE.search("\n".join([question.answer or "", question.explanation or "", "\n".join(rubrics)]))
        and not _BLOOM_BLOCKING_SUPPORT_RE.search("\n".join(str(q) for q in source_quotes))
    ):
        failures.append("Bloom answer requires blocking/rejecting a transaction, but source_quotes lack an explicit authorization, screening, matching, or blocking rule")
    if (
        bloom_level in {"L3", "L4", "L5"}
        and _BLOOM_REGULATOR_REPORT_ACTION_RE.search("\n".join([question.answer or "", question.explanation or "", "\n".join(rubrics)]))
        and _BLOOM_CONFIRMED_EVENT_RE.search("\n".join(str(q) for q in source_quotes))
        and _BLOOM_SUSPECTED_EVENT_RE.search(question.body or "")
        and not _BLOOM_CONFIRMED_EVENT_RE.search(question.body or "")
    ):
        failures.append("Bloom answer requires regulator reporting under a confirmed-event rule, but the question facts only describe an alert or suspected event")
    if (
        bloom_level in {"L3", "L4", "L5"}
        and _BLOOM_USER_FUNDS_AVAILABILITY_ACTION_RE.search("\n".join([question.body or "", question.answer or "", question.explanation or "", "\n".join(rubrics)]))
        and _BLOOM_PRINCIPLE_ONLY_RISK_SUPPORT_RE.search("\n".join(str(q) for q in source_quotes))
        and not _BLOOM_USER_FUNDS_AVAILABILITY_SUPPORT_RE.search("\n".join(str(q) for q in source_quotes))
    ):
        failures.append(
            "Bloom answer turns a risk-control principle into a user-funds availability/crediting decision without direct source support"
        )
    if (
        bloom_level in {"L3", "L4", "L5"}
        and _BLOOM_WITHDRAWAL_CONTEXT_RE.search(question.body or "")
        and _BLOOM_WITHDRAWAL_DECISION_RE.search("\n".join([question.answer or "", question.explanation or "", "\n".join(rubrics)]))
        and not _BLOOM_WITHDRAWAL_SUPPORT_RE.search("\n".join(str(q) for q in source_quotes))
    ):
        failures.append(
            "Bloom answer makes a withdrawal hold/release decision, but source_quotes only support adjacent notification/phishing duties"
        )
    if (
        bloom_level in {"L3", "L4", "L5"}
        and _BLOOM_OPERATIONAL_FAILURE_CAUSAL_RE.search("\n".join([question.body or "", question.answer or "", question.explanation or "", "\n".join(rubrics)]))
        and not _BLOOM_OPERATIONAL_FAILURE_SUPPORT_RE.search("\n".join(str(q) for q in source_quotes))
    ):
        failures.append(
            "Bloom answer turns compliance-control rules into a causal explanation for an operational/QR/interoperability failure without source support"
        )
    if (
        bloom_level in {"L3", "L4", "L5"}
        and _BLOOM_PEP_FRAUD_ACTION_RE.search("\n".join([question.body or "", question.answer or "", question.explanation or "", "\n".join(rubrics)]))
        and _BLOOM_PEP_RISK_ONLY_SUPPORT_RE.search("\n".join(str(q) for q in source_quotes))
        and not _BLOOM_PEP_FRAUD_ACTION_SUPPORT_RE.search("\n".join(str(q) for q in source_quotes))
    ):
        failures.append(
            "Bloom question turns PEP risk-classification guidance into a fraud, fund-interception, or account-restriction decision without source support"
        )
    if (
        bloom_level in {"L3", "L4", "L5"}
        and _BLOOM_AT_LEAST_TWO_CONTROLS_RE.search(question.body or "")
        and _BLOOM_CAPITAL_BUFFER_RE.search("\n".join([question.answer or "", question.explanation or "", "\n".join(rubrics)]))
        and not _BLOOM_CAPITAL_BODY_TRIGGER_RE.search(question.body or "")
    ):
        failures.append(
            "Bloom question asks for any two controls but rubric fixes a capital-buffer requirement not scoped in the body"
        )

    if bloom_level in {"L3", "L4", "L5"}:
        answer_rubric_text = "\n".join([
            question.answer or "",
            question.explanation or "",
            getattr(question, "reference_answer", "") or "",
            "\n".join(rubrics),
        ])
        if (
            _BLOOM_NEGATIVE_EXAMPLE_SCOPE_CONCLUSION_RE.search(answer_rubric_text)
            and _BLOOM_EXAMPLE_SCOPE_RE.search("\n".join(str(q) for q in source_quotes))
            and not _BLOOM_L5_DEFINITION_ONLY_RE.search("\n".join(str(q) for q in source_quotes))
        ):
            failures.append(
                "Bloom answer infers a negative scope boundary from an illustrative example list; rewrite as conditional analysis unless the material explicitly excludes the item"
            )

    if bloom_level in {"L4", "L5"} and _BLOOM_GOOD_FAITH_RE.search(body_and_answer) and _BLOOM_RECKLESS_RE.search(body_and_answer):
        failures.append("Bloom L4/L5 combines good-faith exemption with reckless/negligent facts, making the conflict ambiguous")

    if bloom_level == "L5":
        priority_basis = ""
        if isinstance(getattr(question, "metadata", None), dict):
            priority_basis = str(
                question.metadata.get("priority_basis")
                or question.metadata.get("arbitration_basis")
                or ""
            ).strip()
        if not priority_basis:
            failures.append("Bloom L5 missing explicit priority_basis")
        elif not _quote_supported_by_context(priority_basis, context):
            failures.append("Bloom L5 priority_basis is not directly supported by context")
        elif not _BLOOM_L5_EXPLICIT_ARBITRATION_RE.search(priority_basis):
            failures.append("Bloom L5 priority_basis lacks explicit conflict/priority/exception language")

        external_text = "\n".join([body_and_answer, priority_basis])
        external_pattern = _contains_unsupported_pattern(
            external_text,
            _BLOOM_EXTERNAL_ARBITRATION_PATTERNS,
            context,
        )
        if external_pattern:
            failures.append(f"Bloom L5 uses external arbitration principle: {external_pattern}")
        if _BLOOM_L5_DEFINITION_ONLY_RE.search(external_text) and not _BLOOM_L5_EXPLICIT_ARBITRATION_RE.search(priority_basis):
            failures.append("Bloom L5 level inflation: single definition inclusion/exclusion is not Evaluate")

    return failures


def d1_check(question: Question, qc_cfg=None) -> D1Result:
    """
    纯 Python D1 脚本检查，无 LLM 调用。

    检查项：
    1. 题干长度 ≥ 30 字
    2. 无 CoT 残留（think 标记、逐步推理前缀）
    3. answer、explanation 非空
    4. MCQ: 包含 A/B/C/D 四个选项
    5. fill_blank: 含 ___
    6. applied_qa: rubrics 数量在 [3, 5]（若有 markscheme/rubrics 字段）

    Returns:
        D1Result with pass_=True if all checks pass
    """
    failures: list[str] = []
    min_len = (qc_cfg.d1_min_question_length if qc_cfg else 30)

    # 1. 题干长度
    if len(question.body.strip()) < min_len:
        failures.append(f"body too short: {len(question.body.strip())} < {min_len}")

    # 2. CoT 残留
    if _COT_RE.search(question.body):
        failures.append("CoT residue detected in body")

    # 3. answer/explanation 非空
    if not question.answer.strip():
        failures.append("answer is empty")
    if not question.explanation.strip():
        failures.append("explanation is empty")

    bloom_level = getattr(question, "bloom_level", "") or ""
    if bloom_level:
        if bloom_level == "L1":
            if question.question_type != "MCQ":
                failures.append("Bloom L1 must be MCQ")
            if question.answer.strip().upper() not in {"A", "B", "C", "D"}:
                failures.append("Bloom L1 answer must be A/B/C/D")
            if getattr(question, "choices", None) and set(question.choices.keys()) != {"A", "B", "C", "D"}:
                failures.append("Bloom L1 choices must contain exactly A/B/C/D")
        else:
            if question.question_type != "open_qa":
                failures.append("Bloom L2-L5 must be open_qa")
            if len(getattr(question, "rubrics", []) or []) < 2:
                failures.append("Bloom open QA requires at least 2 rubrics")
            if not getattr(question, "reference_answer", ""):
                failures.append("Bloom open QA requires reference_answer")
        if not getattr(question, "source_chunk_ids", []):
            failures.append("Bloom question missing source_chunk_ids")
        if not getattr(question, "source_quotes", []):
            failures.append("Bloom question missing source_quotes")

    # 4. 题型特定检查
    qtype = question.question_type
    if qtype == "MCQ":
        for opt in ("A", "B", "C", "D"):
            # 接受 "A." / "A)" / "A：" / "A、" / "(A)" 格式
            pattern = rf"(?:^|\n|\()\s*{opt}[.)：、\s]"
            if not re.search(pattern, question.body, re.IGNORECASE):
                failures.append(f"MCQ missing option {opt}")
        choices = getattr(question, "choices", None) or {}
        answer_key = (question.answer or "").strip().upper()
        if isinstance(choices, dict) and answer_key in choices and len(choices) == 4:
            lengths = {
                key: len(_semantic_compact_text(str(value)))
                for key, value in choices.items()
            }
            other_lengths = sorted(length for key, length in lengths.items() if key != answer_key)
            if other_lengths:
                median_other = other_lengths[len(other_lengths) // 2]
                answer_len = lengths.get(answer_key, 0)
                if answer_len >= 80 and median_other > 0 and answer_len > median_other * 1.8:
                    failures.append("MCQ correct option is much longer than distractors")

    elif qtype == "fill_blank":
        if "___" not in question.body:
            failures.append("fill_blank question missing '___'")

    elif qtype == "applied_qa":
        # applied_qa 的 rubrics 检查（可选字段，记录在 explanation 中的评分维度数量）
        # 约定：rubrics 以 "- " 或 "1." 开头的列表项计数
        rubric_count = len(re.findall(r"(?:^|\n)\s*(?:-|\d+\.)\s+\S", question.explanation))
        if rubric_count > 0:  # 只在 explanation 看起来有列表时才检查
            lo, hi = (qc_cfg.d1_rubrics_range if qc_cfg else (3, 5))
            if not (lo <= rubric_count <= hi):
                failures.append(f"applied_qa rubrics count {rubric_count} not in [{lo}, {hi}]")

    return D1Result(pass_=(len(failures) == 0), failures=failures)


# ─── D2/D3/D4：合并 LLM 调用 ─────────────────────────────────────────────────

def _build_qc_combined_messages(question: Question, chunk: KnowledgeChunk) -> list[dict]:
    template = _jinja_env.get_template("qc_combined.jinja2")
    metadata = getattr(question, "metadata", {}) or {}
    user_content = template.render(
        question_type=question.question_type,
        level=question.level,
        bloom_level=getattr(question, "bloom_level", "") or "",
        bloom_standard_level=getattr(question, "bloom_standard_level", "") or "",
        body=question.body,
        answer=question.answer,
        explanation=question.explanation,
        rubrics=getattr(question, "rubrics", []) or [],
        source_quotes=getattr(question, "source_quotes", []) or [],
        difficulty_mechanism=metadata.get("difficulty_mechanism", ""),
        business_task=metadata.get("business_task", ""),
        required_evidence=metadata.get("required_evidence", []) or [],
        hint=question.hint,
        content=chunk.content,
        section_path=chunk.section_path,
    )
    return [
        {"role": "system", "content": "你是严格的 AI 评测数据集质量审核员，请客观评估题目质量。"},
        {"role": "user",   "content": user_content},
    ]


def _parse_qc_combined_response(text: str) -> dict:
    """从 LLM 返回中提取 JSON。"""
    md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if md_match:
        return json.loads(md_match.group(1))
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(0))
    raise ValueError(f"No JSON in QC combined response: {text[:200]!r}")


async def _run_d2d3d4(
    question: Question,
    chunk: KnowledgeChunk,
    llm: LLMClient,
) -> D2D3D4Result:
    messages = _build_qc_combined_messages(question, chunk)
    content, usage = await llm.chat(role="qc", messages=messages)
    data = _parse_qc_combined_response(content)

    return D2D3D4Result(
        d2_traceable=bool(data.get("d2_traceable", True)),
        d2_reason=data.get("d2_reason", ""),
        d3_distractors_ok=bool(data.get("d3_distractors_ok", True)),
        d3_reason=data.get("d3_reason", ""),
        d4_explanation_ok=bool(data.get("d4_explanation_ok", True)),
        d4_reason=data.get("d4_reason", ""),
        d6_benchmark_ok=bool(data.get("d6_benchmark_ok", True)),
        d6_reason=data.get("d6_reason", ""),
        overall_suggestion=data.get("overall_suggestion", ""),
        usage=usage,
    )


# ─── D5: 隔离式盲评 ───────────────────────────────────────────────────────────

_D5_SYSTEM = (
    "你是一名金融领域专业考试的答题者。请仅根据提供的参考材料和题目，给出你认为正确的答案。"
    "不要解释过多，只给出答案选项或核心答案内容。"
)

_D5_USER_TMPL = """\
## 参考材料
{content}

## 题目
{body}

请直接给出你的答案（单选题请只写选项字母；填空/简答请简洁回答）：
"""


async def _run_d5(
    question: Question,
    chunk: KnowledgeChunk,
    llm: LLMClient,
) -> D5Result:
    """
    D5 隔离式盲评：
    - 只传 context + 题干，绝对不传 answer
    - 若模型能正确回答 → can_answer_without_hint=True（提示该题可能过于简单或有泄露）
    """
    user_content = _D5_USER_TMPL.format(
        content=chunk.content,
        body=question.body,
    )
    messages = [
        {"role": "system", "content": _D5_SYSTEM},
        {"role": "user",   "content": user_content},
    ]
    # D5 是 QC 的隔离盲评，不一定要和 Step 5 validation evaluator 使用同一个模型。
    # 若配置了 d5_evaluator，则优先使用它；否则回退到历史 evaluator role。
    role = _d5_eval_role(llm)
    content, usage = await llm.chat(role=role, messages=messages)

    # 简单判断：模型答案是否匹配正确答案
    model_ans = content.strip()
    correct = question.answer.strip()

    # MCQ：只比较第一个字母
    if question.question_type == "MCQ":
        first_letter = re.search(r"^[A-Da-d]", model_ans)
        matched = bool(first_letter and first_letter.group(0).upper() == correct.upper())
    else:
        # 简答/填空：判断正确答案是否出现在模型回答中（宽松匹配）
        matched = correct.lower() in model_ans.lower() or model_ans.lower() in correct.lower()

    return D5Result(
        can_answer_without_hint=matched,
        d5_answer=model_ans,
        d5_reason="model answered correctly without being given the answer" if matched else "model could not answer",
        usage=usage,
    )


def _d5_eval_role(llm: LLMClient) -> str:
    config = getattr(llm, "config", None)
    apis = getattr(config, "apis", {}) if config is not None else {}
    return "d5_evaluator" if isinstance(apis, dict) and "d5_evaluator" in apis else "evaluator"


# ─── 整合：qc_question ────────────────────────────────────────────────────────

async def qc_question(
    question: Question,
    chunk: KnowledgeChunk,
    config: ExperimentConfig,
    llm: LLMClient,
) -> QCResult:
    """
    对单道题执行完整 QC 流程：D1 → D2/D3/D4 → D5。

    - 如果 D1 失败，直接返回 overall_pass=False，不进行 LLM 调用
    - D2/D3/D4/D6 任一 fail → overall_pass=False
    - D5 can_answer_without_hint=True 不直接导致失败，但记录警告
    """
    # D1
    d1 = d1_check(question, config.qc)
    if not d1.pass_:
        return QCResult(
            qid=question.qid,
            d1=d1,
            overall_pass=False,
            reject_reason=f"D1 failed: {'; '.join(d1.failures)}",
        )

    bloom_static_failures = _bloom_static_failures(question, chunk)
    if bloom_static_failures:
        return QCResult(
            qid=question.qid,
            d1=D1Result(pass_=False, failures=bloom_static_failures),
            overall_pass=False,
            reject_reason=f"Bloom static QC failed: {'; '.join(bloom_static_failures)}",
        )

    # D2/D3/D4（并行启动）
    d2d3d4_task = asyncio.create_task(_run_d2d3d4(question, chunk, llm))
    d5_task = asyncio.create_task(_run_d5(question, chunk, llm))

    d2d3d4 = await d2d3d4_task
    d5 = await d5_task

    # 综合判定
    lm_pass = (
        d2d3d4.d2_traceable
        and d2d3d4.d3_distractors_ok
        and d2d3d4.d4_explanation_ok
        and d2d3d4.d6_benchmark_ok
    )

    # D5 警告（不直接 fail，但 L2B/L3/L4 context-only 答对是严重降级信号）
    d5_warning = ""
    if d5.can_answer_without_hint:
        is_bloom_clean = bool(getattr(question, "bloom_level", ""))
        is_attack_level = question.level in ("L2B", "L3", "L4") and not is_bloom_clean
        severity = "CRITICAL" if is_attack_level else "INFO"
        d5_warning = (
            f"[D5 {severity}] {'L234攻击题 context-only 即可答对，攻击可能失效；Validator 将分配 RETRY_SLOT(ctx✓hint✓) 或 MEDIUM_L234(ctx✓hint✗)，两类均入库为训练数据，slot 换配方重试' if is_attack_level else 'clean context 可解（Bloom pilot 符合预期）'}"
            f"  model_ans={d5.d5_answer!r}"
        )
        logger.warning(f"[QC][{question.qid}] {d5_warning}")

    reject_parts = []
    if not d2d3d4.d2_traceable:
        reject_parts.append(f"D2 fail: {d2d3d4.d2_reason}")
    if not d2d3d4.d3_distractors_ok:
        reject_parts.append(f"D3 fail: {d2d3d4.d3_reason}")
    if not d2d3d4.d4_explanation_ok:
        reject_parts.append(f"D4 fail: {d2d3d4.d4_reason}")
    if not d2d3d4.d6_benchmark_ok:
        reject_parts.append(f"D6 fail: {d2d3d4.d6_reason}")

    return QCResult(
        qid=question.qid,
        d1=d1,
        d2d3d4=d2d3d4,
        d5=d5,
        overall_pass=lm_pass,
        qc_usage=d2d3d4.usage,
        d5_usage=d5.usage,
        reject_reason=("; ".join(reject_parts) + (" | " + d5_warning if d5_warning else ""))
        if not lm_pass
        else d5_warning,
    )


# ─── 批量 QC（带 resume）─────────────────────────────────────────────────────

async def run_qc(
    questions: list[Question],
    chunks_by_id: dict[str, KnowledgeChunk],
    config: ExperimentConfig,
    llm: LLMClient,
    iter_num: int,
    output_dir: Path,
    slot_to_chunk_id: Optional[dict[str, str]] = None,
    include_existing: bool = False,
) -> tuple[list[QCResult], list[QCResult]]:
    """
    批量执行 QC，返回 (passed, failed)。
    支持 resume：跳过已在 step4_qc_results.jsonl 中的 qid。
    """
    jsonl_path = output_dir / "step4_qc_results.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)

    question_qids = {q.qid for q in questions}

    # Resume：加载已完成 qid，并把历史结果返回给后续步骤使用。
    completed_by_qid: dict[str, QCResult] = {}
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    qid = rec.get("qid")
                    if qid in question_qids:
                        completed_by_qid[qid] = _qc_result_from_record(rec)
                except json.JSONDecodeError:
                    pass
        if completed_by_qid:
            logger.info(f"[iter{iter_num}][QC] Resuming: {len(completed_by_qid)} qid(s) already done")

    pending = [q for q in questions if q.qid not in completed_by_qid]
    logger.info(f"[iter{iter_num}][QC] Running QC on {len(pending)}/{len(questions)} questions")

    if include_existing:
        passed: list[QCResult] = [r for r in completed_by_qid.values() if r.overall_pass]
        failed: list[QCResult] = [r for r in completed_by_qid.values() if not r.overall_pass]
    else:
        passed = []
        failed = []

    async def _qc_one(q: Question) -> None:
        # 优先用 slot_to_chunk_id 映射（slot_id → chunk_id）
        chunk = None
        if slot_to_chunk_id is not None:
            cid = slot_to_chunk_id.get(q.slot_id)
            if cid:
                chunk = chunks_by_id.get(cid)
        if chunk is None:
            chunk = chunks_by_id.get(q.slot_id.split("_")[0] if "_" in q.slot_id else q.slot_id)
        if chunk is None:
            for cid in chunks_by_id:
                if cid in q.slot_id:
                    chunk = chunks_by_id[cid]
                    break
        if chunk is None:
            logger.warning(f"[QC] Chunk not found for qid={q.qid}, slot_id={q.slot_id}")
            # 创建空 chunk 以避免崩溃
            from .models import SourceType
            chunk = KnowledgeChunk(
                chunk_id="unknown",
                source_id="unknown",
                source_type=SourceType.PLAIN_TEXT,
                content="[内容不可用]",
                kb_line_range=(0, 0),
                section_path="unknown",
            )
        else:
            chunk = materialize_question_context(q, chunks_by_id, slot_to_chunk_id) or chunk

        try:
            result = await qc_question(q, chunk, config, llm)
        except Exception as e:
            logger.error(f"[QC] Exception for qid={q.qid}: {e}")
            from .models import SourceType
            result = QCResult(
                qid=q.qid,
                d1=D1Result(pass_=False, failures=[f"QC exception: {e}"]),
                overall_pass=False,
                reject_reason=str(e),
            )

        if result.overall_pass:
            passed.append(result)
        else:
            failed.append(result)

        # Append-only 写入
        record = {
            "qid": result.qid,
            "overall_pass": result.overall_pass,
            "d1_pass": result.d1.pass_,
            "d1_failures": result.d1.failures,
            "d2_traceable": result.d2d3d4.d2_traceable if result.d2d3d4 else None,
            "d2_reason": result.d2d3d4.d2_reason if result.d2d3d4 else None,
            "d3_ok": result.d2d3d4.d3_distractors_ok if result.d2d3d4 else None,
            "d3_reason": result.d2d3d4.d3_reason if result.d2d3d4 else None,
            "d4_ok": result.d2d3d4.d4_explanation_ok if result.d2d3d4 else None,
            "d4_reason": result.d2d3d4.d4_reason if result.d2d3d4 else None,
            "d6_benchmark_ok": result.d2d3d4.d6_benchmark_ok if result.d2d3d4 else None,
            "d6_reason": result.d2d3d4.d6_reason if result.d2d3d4 else None,
            "d5_answered": result.d5.can_answer_without_hint if result.d5 else None,
            "d5_answer": result.d5.d5_answer if result.d5 else None,
            "reject_reason": result.reject_reason,
        }
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    await asyncio.gather(*[_qc_one(q) for q in pending])

    logger.info(
        f"[iter{iter_num}][QC] Done: {len(passed)} passed, {len(failed)} failed"
    )
    return passed, failed
