"""
engine/scenario_bank.py — deterministic scenario frames for Bloom question generation.

The bank separates paper-facing corpus categories from prompt-facing business
tasks.  Prescreen can still propose a coarse business_scenario, but generation
gets a more concrete scaffold: actor, task, decision form, knobs, and common
anti-patterns.
"""
from __future__ import annotations

import copy
import random
import re
from typing import Any, Iterable, Optional

from .models import KnowledgeChunk


DATA_CATEGORY_LABELS: dict[str, str] = {
    "third_party_payment_receiving": "第三方支付公司（收款为主）",
    "third_party_payment_acquiring": "第三方支付公司（收单为主）",
    "digital_wallet": "数字钱包",
    "digital_bank": "数字银行",
    "money_exchange": "汇兑机构",
    "commercial_bank": "商业银行",
    "remittance_provider": "专业汇款机构",
    "virtual_asset_institution": "虚拟币机构",
    "cross_border_payment_system": "跨境支付系统",
    "technical_service_provider": "技术支持商",
    "payment_regulator": "跨境支付监管机构",
    "international_card_scheme": "国际卡组织",
}


_BUSINESS_SCENARIO_DEPTH_DEFAULTS: dict[str, dict[str, list[str]]] = {
    "settlement_operations": {
        "evidence_hooks": ["系统/渠道身份", "指令状态或时间窗口", "清算/结算/入账/退回处理结果"],
        "depth_checks": ["必须要求判定真实处理动作或状态转换", "不能只问术语定义或简单到账时间"],
    },
    "participant_onboarding": {
        "evidence_hooks": ["申请主体类型", "准入/接入条件", "资料、审批或限制结果"],
        "depth_checks": ["必须区分可准入、需补件、升级审批和拒绝", "不能退化为泛泛KYC建议"],
    },
    "liquidity_management": {
        "evidence_hooks": ["账户或账簿类型", "余额/抵押/窗口状态", "流动性调拨或结算影响"],
        "depth_checks": ["必须体现资金状态对结算可执行性的影响", "不能只做普通余额加减"],
    },
    "message_migration": {
        "evidence_hooks": ["报文/接口类型", "字段或标准要求", "缺失、映射或迁移阶段的处理结果"],
        "depth_checks": ["必须考察字段、报文或系统兼容性", "不能只问ISO 20022的通用好处"],
    },
    "compliance_review": {
        "evidence_hooks": ["主体风险画像", "交易/客户触发条件", "监控、尽调、报告或限制动作"],
        "depth_checks": ["必须区分材料中的具体控制动作", "不能把所有风险都写成可疑交易或冻结"],
    },
    "customer_dispute": {
        "evidence_hooks": ["交易生命周期状态", "客户/商户/机构责任边界", "退款、拒付、退汇或补救动作"],
        "depth_checks": ["必须要求判断流程阶段和责任归属", "不能把所有争议都写成普通退款"],
    },
    "product_design": {
        "evidence_hooks": ["产品/服务对象", "功能、字段或渠道限制", "上线、展示、授权或不可用结论"],
        "depth_checks": ["必须体现产品规则和运营限制", "不能只问功能有什么意义"],
    },
    "reconciliation": {
        "evidence_hooks": ["付款/收款附加信息", "发票或受益人标识", "自动对账或人工补录结果"],
        "depth_checks": ["必须判断信息是否足以完成对账", "不能只说提高效率"],
    },
    "treasury_operations": {
        "evidence_hooks": ["币种/账户/起息日", "报价、换汇或资金窗口", "资金安排或重新处理结果"],
        "depth_checks": ["必须体现币种、起息日或资金安排的约束", "不能依赖实时市场价格"],
    },
    "policy_interpretation": {
        "evidence_hooks": ["被监管/适用主体", "规则范围或例外", "适用、不适用或优先适用结论"],
        "depth_checks": ["必须解释适用范围、例外或责任边界", "不能变成抽象法条背诵"],
    },
}


def _frame(
    scenario_id: str,
    data_category: str,
    business_scenario: str,
    actor_role: str,
    business_task: str,
    decision_form: str,
    required_knobs: list[str],
    domain_objects: list[str],
    good_question_shape: str,
    anti_patterns: list[str],
    allowed_bloom_levels: list[str],
    evidence_hooks: Optional[list[str]] = None,
    depth_checks: Optional[list[str]] = None,
) -> dict[str, Any]:
    defaults = _BUSINESS_SCENARIO_DEPTH_DEFAULTS.get(business_scenario, {})
    return {
        "scenario_id": scenario_id,
        "data_category": data_category,
        "data_category_label": DATA_CATEGORY_LABELS[data_category],
        "business_scenario": business_scenario,
        "actor_role": actor_role,
        "business_task": business_task,
        "decision_form": decision_form,
        "required_knobs": required_knobs,
        "domain_objects": domain_objects,
        "good_question_shape": good_question_shape,
        "anti_patterns": anti_patterns,
        "allowed_bloom_levels": allowed_bloom_levels,
        "evidence_hooks": evidence_hooks or list(defaults.get("evidence_hooks", [])),
        "depth_checks": depth_checks or list(defaults.get("depth_checks", [])),
    }


SCENARIO_BANK: dict[str, list[dict[str, Any]]] = {
    "third_party_payment_receiving": [
        _frame(
            "tpp_receiving_merchant_settlement_notice",
            "third_party_payment_receiving",
            "settlement_operations",
            "第三方支付平台的商户结算运营人员",
            "处理一笔商户收款后的入账、通知、结算批次或资金保留判断",
            "判断该笔收款应如何通知商户、何时结算、是否触发保留或复核",
            ["商户类型", "收款渠道", "交易状态", "结算周期或通知状态"],
            ["商户收款", "支付通知", "结算批次", "入账状态"],
            "用一笔具体商户收款事件触发材料中的结算、通知或风险处理规则。",
            ["不要写成普通百分比估算", "不要只问材料列出了哪些功能"],
            ["L2", "L3", "L4"],
        ),
        _frame(
            "tpp_receiving_wallet_credit_risk_hold",
            "third_party_payment_receiving",
            "compliance_review",
            "支付平台风控运营人员",
            "复核商户收款是否需要延迟入账、补充资料或触发交易监控",
            "判断收款是否可直接入账，或应进入风险/合规处理流程",
            ["交易金额", "商户风险状态", "付款来源", "入账或释放条件"],
            ["钱包入账", "风险保留", "商户风控", "交易监测"],
            "把材料中的风控触发条件放入商户收款后的真实处理流程。",
            ["不要把所有异常都泛化为AML可疑交易", "不要引入材料外的冻结义务"],
            ["L3", "L4", "L5"],
        ),
    ],
    "third_party_payment_acquiring": [
        _frame(
            "tpp_acquiring_merchant_onboarding",
            "third_party_payment_acquiring",
            "participant_onboarding",
            "收单机构商户准入审核人员",
            "审核商户是否满足接入、资料提交、行业限制或风险等级要求",
            "判断商户可准入、需补件、需升级审批或应拒绝",
            ["商户行业", "收单产品", "提交资料", "风险或牌照状态"],
            ["商户准入", "收单服务", "MCC/行业限制", "尽职审查"],
            "围绕一名真实商户申请接入收单服务，考察材料中的准入或资料规则。",
            ["不要变成泛泛KYC常识", "不要把商户系统操作手册按钮当作稳定知识"],
            ["L2", "L3", "L4"],
        ),
        _frame(
            "tpp_acquiring_refund_chargeback_settlement",
            "third_party_payment_acquiring",
            "customer_dispute",
            "收单交易争议处理人员",
            "处理退款、拒付、撤销或清算调整对商户资金的影响",
            "判断应走退款、拒付、清算调整还是补充举证流程",
            ["交易类型", "退款/拒付时间点", "清算状态", "举证或责任条件"],
            ["退款", "拒付", "清算调整", "商户保证金"],
            "用一笔已清算或未清算交易的争议事件触发材料中的处理边界。",
            ["不要把退款和拒付混为同一机制", "不要靠卡组织常识补规则"],
            ["L3", "L4", "L5"],
        ),
    ],
    "digital_wallet": [
        _frame(
            "wallet_kyc_limit_adjustment",
            "digital_wallet",
            "compliance_review",
            "数字钱包合规运营人员",
            "根据账户等级、KYC 状态、交易限额或用途判断钱包操作是否可执行",
            "判断充值、提现、转账或消费是否受限，以及需要哪些补充动作",
            ["账户等级", "KYC状态", "操作类型", "金额或频率"],
            ["钱包账户", "充值", "提现", "转账限额", "KYC"],
            "让题目围绕钱包账户的一次具体操作，而不是抽象问限额定义。",
            ["不要把银行账户规则直接套到钱包账户", "不要省略账户等级"],
            ["L2", "L3", "L4"],
        ),
        _frame(
            "wallet_interoperability_transfer",
            "digital_wallet",
            "product_design",
            "钱包产品/运营人员",
            "处理钱包间互通、二维码支付、绑定账户或收付款标识的产品规则",
            "判断该操作需要哪些标识、字段、账户状态或互通条件",
            ["钱包类型", "收付款标识", "绑定状态", "互通渠道"],
            ["钱包互通", "二维码", "收付款标识", "绑定账户"],
            "把材料中的互通、标识或绑定规则用于一笔具体钱包交易。",
            ["不要只问二维码是什么", "不要把用户体验建议当作强制规则"],
            ["L2", "L3", "L4"],
        ),
    ],
    "digital_bank": [
        _frame(
            "digital_bank_remote_onboarding",
            "digital_bank",
            "participant_onboarding",
            "数字银行线上开户审核人员",
            "判断线上开户、身份核验、账户启用或后续限制是否符合规则",
            "判断能否开户、是否需补充核验、账户是否可启用或受限",
            ["客户类型", "核验方式", "账户状态", "风险信号"],
            ["线上开户", "远程身份核验", "账户启用", "账户限制"],
            "使用真实线上开户或账户服务场景触发材料中的身份/账户规则。",
            ["不要写成普通注册流程", "不要省略客户类型和核验状态"],
            ["L2", "L3", "L4"],
        ),
        _frame(
            "digital_bank_api_payment_control",
            "digital_bank",
            "product_design",
            "数字银行支付接口产品经理",
            "评估开放接口、支付指令、授权和风控控制是否满足规则",
            "判断接口调用是否可执行、需哪些授权字段或控制措施",
            ["接口类型", "授权状态", "支付指令状态", "风控命中情况"],
            ["支付API", "授权", "支付指令", "风控控制"],
            "围绕一次 API 发起的支付指令，考察材料中的接口或授权边界。",
            ["不要泛泛问API好处", "不要把技术建议改写成监管义务"],
            ["L3", "L4", "L5"],
        ),
    ],
    "money_exchange": [
        _frame(
            "fx_quote_execution_window",
            "money_exchange",
            "treasury_operations",
            "汇兑柜台或线上换汇运营人员",
            "处理客户按某一牌价、币种、时间窗口或用途进行换汇",
            "判断适用哪一牌价、是否可成交、是否需重新报价或补资料",
            ["币种对", "报价/成交时间", "客户身份", "换汇用途或金额"],
            ["牌价", "换汇", "成交时间", "币种"],
            "把牌价、时间或用途规则放入一笔具体换汇操作。",
            ["不要把汇率波动常识当规则", "不要让答案依赖实时市场价"],
            ["L2", "L3", "L4"],
        ),
        _frame(
            "fx_remittance_identity_limit",
            "money_exchange",
            "compliance_review",
            "汇兑机构合规复核人员",
            "判断换汇或汇款是否触发身份核验、限额、用途说明或拒绝处理",
            "判断能否处理、需补充哪些资料、是否超过机构规则边界",
            ["客户身份", "汇款目的地", "金额", "用途或资金来源"],
            ["身份核验", "换汇限额", "汇款用途", "合规复核"],
            "使用一笔真实换汇连带汇款业务，考察材料中的限额/核验条件。",
            ["不要泛化为所有大额交易都可疑", "不要引入材料外外汇管制规则"],
            ["L3", "L4", "L5"],
        ),
    ],
    "commercial_bank": [
        _frame(
            "bank_cross_border_remittance_screening",
            "commercial_bank",
            "settlement_operations",
            "商业银行跨境汇款运营人员",
            "处理客户跨境汇款的渠道、到账、筛查、退汇或补件要求",
            "判断汇款是否可发起、需补件、会延迟还是应退回",
            ["客户类型", "汇款渠道", "收款地/币种", "状态或风险信号"],
            ["跨境汇款", "收款银行", "筛查", "退汇", "补件"],
            "围绕银行侧一笔跨境汇款操作，考察材料中的产品条款或处理规则。",
            ["不要写成普通转账咨询", "不要用材料外国际汇款经验补答案"],
            ["L2", "L3", "L4", "L5"],
        ),
        _frame(
            "bank_product_terms_account_limit",
            "commercial_bank",
            "policy_interpretation",
            "商业银行产品条款解释人员",
            "解释账户、支付产品或数字人民币服务条款对具体客户操作的限制",
            "判断某项服务条款、账户限制或例外条款是否适用",
            ["产品名称", "账户类型", "操作类型", "条款适用范围"],
            ["银行账户", "产品条款", "服务限制", "数字人民币"],
            "用具体客户操作检验服务条款的适用范围和例外。",
            ["不要问条款编号", "不要省略条款适用主体"],
            ["L2", "L3", "L4", "L5"],
        ),
    ],
    "remittance_provider": [
        _frame(
            "remittance_payout_timing_fee",
            "remittance_provider",
            "settlement_operations",
            "汇款机构运营人员",
            "处理汇款发起、费用、到账时间、收款方式或状态变化",
            "判断该汇款预计如何处理、费用/到账时间是否适用、下一步是什么",
            ["收款国家/地区", "收款方式", "金额", "发起/取消时间"],
            ["remittance flow", "费用", "到账时间", "收款方式"],
            "用一笔具体 remittance flow 触发材料中的费用、到账或状态规则。",
            ["不要把到账时间写成无依据承诺", "不要用普通银行汇款规则替代机构规则"],
            ["L2", "L3", "L4"],
        ),
        _frame(
            "remittance_cancel_refund_boundary",
            "remittance_provider",
            "customer_dispute",
            "汇款机构客服/争议处理人员",
            "处理客户取消、退款、资料错误、收款失败或汇款退回",
            "判断是否可取消/退款、应由谁处理、需哪些条件",
            ["汇款状态", "取消时间点", "收款人状态", "费用或退款条件"],
            ["取消", "退款", "退汇", "收款失败"],
            "围绕客户对一笔汇款提出取消或退款请求，考察材料中的责任边界。",
            ["不要把未到账一律判为可退款", "不要忽略汇款状态"],
            ["L3", "L4", "L5"],
        ),
    ],
    "virtual_asset_institution": [
        _frame(
            "va_fiat_on_off_ramp_compliance",
            "virtual_asset_institution",
            "compliance_review",
            "虚拟资产机构出入金合规人员",
            "判断法币出入金、客户身份、钱包地址或交易监控是否满足规则",
            "判断是否可入金/出金、需增强尽调、是否触发报告或限制",
            ["客户身份", "出入金方向", "钱包地址", "金额或风险信号"],
            ["虚拟资产", "法币出入金", "钱包地址", "交易监控"],
            "把材料中的虚拟资产监管或风控边界用于出入金处理。",
            ["不要把所有虚拟资产交易都判为禁止", "不要混淆tokenization与虚拟币"],
            ["L2", "L3", "L4", "L5"],
        ),
        _frame(
            "va_payment_regulatory_boundary",
            "virtual_asset_institution",
            "policy_interpretation",
            "虚拟资产支付产品合规评估人员",
            "判断某虚拟资产支付、稳定币或托管安排是否落入监管范围",
            "判断是否适用某监管边界、牌照要求或消费者保护规则",
            ["资产类型", "支付用途", "托管/转移方式", "服务对象"],
            ["虚拟资产支付", "稳定币", "托管", "监管边界"],
            "用一项产品设计或客户交易判断监管适用范围。",
            ["不要用加密货币常识替代材料规则", "不要把未明示范围扩大为全面禁止"],
            ["L3", "L4", "L5"],
        ),
    ],
    "cross_border_payment_system": [
        _frame(
            "system_fps_chats_cutoff_settlement",
            "cross_border_payment_system",
            "settlement_operations",
            "FPS/CHATS 清算运营人员",
            "处理支付指令、cut-off、value date、清算账户或参与者状态",
            "判断指令属于哪一处理日、是否可清算、应进入哪个流程状态",
            ["系统名称", "指令接收时间", "参与者身份", "value date 或账户状态"],
            ["FPS", "CHATS", "清算", "结算", "cut-off", "value date"],
            "用真实清算指令处理场景考察系统规则，而不是问条款原文。",
            ["不要把自然日和系统工作日混淆", "不要省略系统名称"],
            ["L2", "L3", "L4", "L5"],
        ),
        _frame(
            "system_swift_cips_iso_message_route",
            "cross_border_payment_system",
            "message_migration",
            "跨境支付系统或代理行网络运营人员",
            "判断 SWIFT/CIPS/ISO 20022 报文、路由、字段或迁移规则如何适用",
            "判断应使用哪类报文/字段/路由，或某字段缺失会导致什么处理结果",
            ["系统或网络", "报文类型", "字段状态", "参与者/代理行角色"],
            ["SWIFT", "CIPS", "ISO 20022", "报文", "代理行"],
            "围绕一笔跨境支付报文或迁移场景，组合材料中的字段/路由规则。",
            ["不要把趋势报告改成强制字段规则", "不要做无依据比例计算"],
            ["L2", "L3", "L4", "L5"],
        ),
    ],
    "technical_service_provider": [
        _frame(
            "tech_gateway_api_message_mapping",
            "technical_service_provider",
            "message_migration",
            "支付网关/接口实施工程师",
            "把商户、银行或清算系统的字段要求映射到 API、报文或接口流程",
            "判断哪个字段必填/条件必填、如何映射、缺失时会怎样",
            ["接口名称", "字段状态", "消息类型", "调用方/接收方角色"],
            ["支付网关", "API", "接口", "报文字段", "消息映射"],
            "用一次接口接入或报文字段迁移任务考察材料中的技术流程。",
            ["不要把技术附件位置当知识点", "不要只问字段英文名"],
            ["L2", "L3", "L4"],
        ),
        _frame(
            "tech_risk_engine_alert_workflow",
            "technical_service_provider",
            "compliance_review",
            "风控系统实施/运营人员",
            "配置或解释交易监测、告警、规则引擎、人工复核或拦截流程",
            "判断交易应触发哪类告警、是否进入人工复核、怎样处理误报",
            ["规则命中条件", "告警级别", "交易状态", "人工复核结果"],
            ["风控系统", "交易监测", "告警", "人工复核", "误报"],
            "把材料中的风控流程转化为系统运营人员会处理的告警案例。",
            ["不要泛化为所有风控都应拦截", "不要让系统建议变成法律义务"],
            ["L3", "L4", "L5"],
        ),
    ],
    "payment_regulator": [
        _frame(
            "regulator_license_scope_aml_cft",
            "payment_regulator",
            "policy_interpretation",
            "支付机构合规/监管事务人员",
            "判断某业务是否落入牌照、AML/CFT、报告或持续监管要求",
            "判断是否适用某监管义务、是否需牌照/申报/增强尽调",
            ["机构类型", "业务活动", "客户或交易风险", "监管规则范围"],
            ["牌照", "AML/CFT", "监管义务", "报告", "持续监管"],
            "用一个具体业务活动检验监管规则范围和主体义务。",
            ["不要把监管建议写成硬性义务", "不要省略被监管主体"],
            ["L2", "L3", "L4", "L5"],
        ),
        _frame(
            "regulator_consumer_data_protection",
            "payment_regulator",
            "customer_dispute",
            "支付机构消费者保护/数据合规负责人",
            "处理支付数据、客户通知、投诉、诈骗风险或消费者保护要求",
            "判断应通知、披露、限制处理、保存记录或采取补救措施",
            ["客户事件", "数据类型", "通知/投诉状态", "责任主体"],
            ["消费者保护", "支付数据", "投诉", "授权支付诈骗"],
            "围绕客户投诉、数据使用或诈骗事件，考察监管要求的适用边界。",
            ["不要泛化成普通客服问题", "不要无依据加入隐私法规则"],
            ["L3", "L4", "L5"],
        ),
    ],
    "international_card_scheme": [
        _frame(
            "card_chargeback_dispute_lifecycle",
            "international_card_scheme",
            "customer_dispute",
            "卡组织争议/拒付处理人员",
            "处理交易争议、chargeback、presentment、举证期限或责任转移",
            "判断交易处于哪个争议阶段、谁承担责任、下一步需提交什么",
            ["交易类型", "争议原因", "阶段/期限", "商户或发卡行举证状态"],
            ["card network", "chargeback", "争议", "责任转移", "清算"],
            "用一笔卡交易争议流程考察卡网络规则和清算责任。",
            ["不要把所有争议都叫退款", "不要用普通消费者权益常识替代卡组织规则"],
            ["L2", "L3", "L4", "L5"],
        ),
        _frame(
            "card_tokenization_network_rule",
            "international_card_scheme",
            "product_design",
            "卡组织 tokenization 产品/合规人员",
            "判断 token、PAN、钱包绑定、设备或商户交易中的网络规则适用",
            "判断 token 是否可用、需哪类认证/字段、责任或限制如何适用",
            ["token 类型", "交易渠道", "设备/钱包状态", "认证或字段要求"],
            ["tokenization", "PAN", "卡网络", "钱包绑定", "认证"],
            "围绕一次 tokenized card payment，考察材料中的卡网络技术和责任规则。",
            ["不要把 tokenization 和虚拟币混淆", "不要只问术语全称"],
            ["L2", "L3", "L4", "L5"],
        ),
    ],
}


SCENARIO_BANK["third_party_payment_receiving"].extend([
    _frame(
        "tpp_receiving_qr_refund_notification_gap",
        "third_party_payment_receiving",
        "customer_dispute",
        "支付平台商户服务/争议处理人员",
        "处理二维码收款后客户声称重复付款、退款状态和商户通知不一致的争议",
        "判断应按退款、重复收款、通知失败还是商户结算调整处理",
        ["二维码/收款标识", "原交易与退款状态", "商户通知状态", "结算是否已完成"],
        ["二维码收款", "支付通知", "重复付款", "退款", "商户结算"],
        "用一笔二维码收款争议串联交易状态、通知状态和结算状态，考察责任边界。",
        ["不要把通知失败直接等同于交易失败", "不要把所有客户投诉都写成退款成立"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "tpp_receiving_split_settlement_reserve_release",
        "third_party_payment_receiving",
        "settlement_operations",
        "平台分账/清结算运营人员",
        "处理主商户、子商户或平台服务费分账后的结算保留和释放",
        "判断资金应分配到哪一方、是否进入保留账户、何时可释放",
        ["主/子商户关系", "分账比例或费用项", "交易完成/退款状态", "保留或释放条件"],
        ["分账", "商户结算", "保留资金", "平台服务费"],
        "把材料中的结算周期、保留资金或退款状态规则用于平台分账处理。",
        ["不要只做普通比例计算", "不要忽略退款或交易完成状态"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "tpp_receiving_merchant_risk_monitoring_rule_change",
        "third_party_payment_receiving",
        "compliance_review",
        "商户交易监控策略人员",
        "评估商户收款模式变化是否触发监控、资料复核或结算限制",
        "判断应继续自动结算、触发人工复核、要求补充资料还是限制入账",
        ["商户历史交易模式", "新交易金额/频率", "商品或服务类型", "监控规则命中项"],
        ["商户风险", "交易监控", "结算限制", "资料复核"],
        "用商户收款行为变化考察材料中的风控触发条件和后续处理动作。",
        ["不要把异常交易数量直接等同于违规", "不要用材料外行业黑名单推断"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["third_party_payment_acquiring"].extend([
    _frame(
        "tpp_acquiring_transaction_reversal_lifecycle",
        "third_party_payment_acquiring",
        "customer_dispute",
        "收单机构交易处理人员",
        "处理授权成功、撤销、退款、清算完成之间状态不一致的商户交易",
        "判断应发起撤销、退款、清算调整还是进入争议流程",
        ["授权状态", "清算状态", "撤销/退款请求时间", "商户提交信息"],
        ["授权", "撤销", "退款", "清算状态", "收单交易"],
        "用交易生命周期状态考察收单规则，而不是笼统问能否退款。",
        ["不要把撤销和退款混用", "不要忽略交易是否已经清算"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "tpp_acquiring_mcc_fee_settlement_exception",
        "third_party_payment_acquiring",
        "settlement_operations",
        "收单清结算/计费人员",
        "根据商户类别、交易类型和费率规则处理清算金额或费用例外",
        "判断应适用哪类费率、是否触发例外或是否需调整商户结算金额",
        ["商户类别/MCC", "交易类型", "费率或费用项", "例外适用条件"],
        ["MCC", "收单费率", "商户结算", "清算金额"],
        "把费率、交易类型和例外条件组合成真实计费/结算判断。",
        ["不要只做费用算术题", "不要把费率规则扩大到未覆盖交易"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "tpp_acquiring_merchant_terminal_credential_update",
        "third_party_payment_acquiring",
        "product_design",
        "收单接入实施人员",
        "处理商户终端、密钥、证书、接口参数或支付标识更新后的交易接入",
        "判断商户是否可继续受理交易、需重新认证还是需暂停接入",
        ["终端/接口类型", "密钥或证书状态", "商户接入状态", "交易渠道"],
        ["商户终端", "接口参数", "密钥/证书", "交易接入"],
        "用接入参数和认证状态考察收单技术规则与业务准入的联动。",
        ["不要把UI操作步骤当作规则", "不要只问按钮在哪里"],
        ["L2", "L3", "L4"],
    ),
])

SCENARIO_BANK["digital_wallet"].extend([
    _frame(
        "wallet_topup_source_restriction",
        "digital_wallet",
        "settlement_operations",
        "钱包资金运营人员",
        "处理用户用不同资金来源充值钱包后的入账、可用余额和限制状态",
        "判断充值是否可入账、是否需等待清算、是否受资金来源限制",
        ["充值来源", "钱包账户状态", "入账状态", "可用/冻结余额"],
        ["钱包充值", "资金来源", "可用余额", "入账"],
        "围绕一次钱包充值，考察资金来源和账户状态对入账结果的影响。",
        ["不要把所有充值都视为即时可用", "不要套用银行存款规则"],
        ["L3", "L4"],
    ),
    _frame(
        "wallet_withdrawal_bank_binding_exception",
        "digital_wallet",
        "compliance_review",
        "钱包提现审核人员",
        "处理用户提现到绑定或未绑定银行账户时的身份、账户和限额条件",
        "判断提现是否可执行、需重新绑定/核验还是应拒绝",
        ["绑定账户状态", "KYC等级", "提现金额", "账户实名匹配情况"],
        ["提现", "绑定银行账户", "实名匹配", "KYC"],
        "用提现场景考察钱包账户、银行账户和身份核验规则的交叉条件。",
        ["不要把提现失败都归因于余额不足", "不要省略实名匹配条件"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "wallet_qr_interop_acceptance_failure",
        "digital_wallet",
        "product_design",
        "钱包互通/二维码产品运营人员",
        "排查用户使用一个钱包扫描另一体系二维码时的受理、字段或标识不匹配问题",
        "判断失败原因是互通范围、二维码字段、账户状态还是商户接入限制",
        ["付款钱包", "收款二维码体系", "二维码字段/标识", "商户或账户状态"],
        ["钱包互通", "二维码字段", "收款标识", "商户接入"],
        "把二维码互通和字段要求放入实际支付失败排查任务。",
        ["不要只问二维码标准定义", "不要把所有扫码失败归为网络问题"],
        ["L3", "L4"],
    ),
])

SCENARIO_BANK["digital_bank"].extend([
    _frame(
        "digital_bank_payment_limit_exception",
        "digital_bank",
        "compliance_review",
        "数字银行支付风控运营人员",
        "判断线上账户发起大额或高频支付时是否触发限额、增强认证或人工复核",
        "判断支付可直接执行、需追加认证、拆分处理还是应拒绝",
        ["账户类型", "支付金额/频率", "认证状态", "限额或例外条件"],
        ["线上账户", "支付限额", "增强认证", "人工复核"],
        "用数字银行线上支付场景考察限额、认证和风控规则的联动。",
        ["不要把限额题做成简单大小比较", "不要忽略账户类型"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "digital_bank_open_api_consent_revocation",
        "digital_bank",
        "product_design",
        "开放银行/API 产品合规人员",
        "处理客户撤回授权后第三方仍调用账户信息或支付接口的场景",
        "判断接口是否应继续返回数据、拒绝调用或要求重新授权",
        ["授权范围", "授权有效状态", "API类型", "第三方身份"],
        ["开放银行", "API授权", "客户同意", "账户信息"],
        "用授权生命周期考察 API 调用边界和客户同意规则。",
        ["不要把一次授权视为永久授权", "不要把数据接口和支付接口混同"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "digital_bank_suspicious_login_payment_hold",
        "digital_bank",
        "customer_dispute",
        "数字银行安全/客服联动人员",
        "处理异常登录后客户否认的一笔线上转账或支付指令",
        "判断应冻结、延迟、通知客户、进入争议还是继续处理",
        ["登录风险信号", "支付指令状态", "客户否认时间", "认证记录"],
        ["异常登录", "线上支付", "客户否认", "安全控制"],
        "把账户安全信号和支付指令状态组合成真实争议处理题。",
        ["不要把客户否认自动判为银行责任", "不要省略认证记录"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["money_exchange"].extend([
    _frame(
        "fx_rate_validity_requote",
        "money_exchange",
        "treasury_operations",
        "汇兑交易运营人员",
        "处理客户在报价有效期前后确认换汇指令时的成交或重新报价问题",
        "判断适用原牌价、重新报价、取消还是补充确认",
        ["报价时间", "确认时间", "币种对", "有效期或成交条件"],
        ["牌价有效期", "换汇确认", "重新报价", "成交条件"],
        "用报价有效期和确认时间考察换汇业务规则，而不是实时汇率预测。",
        ["不要引入实时市场汇率", "不要把报价展示等同于成交"],
        ["L3", "L4"],
    ),
    _frame(
        "fx_cash_vs_remittance_channel_boundary",
        "money_exchange",
        "policy_interpretation",
        "汇兑机构渠道合规人员",
        "判断现金兑换、账户扣款换汇和跨境汇款是否适用同一规则范围",
        "判断应按哪类业务处理、是否需额外身份核验或用途资料",
        ["业务渠道", "资金来源", "客户身份", "用途或目的地"],
        ["现金兑换", "账户换汇", "跨境汇款", "规则范围"],
        "用不同汇兑渠道考察规则适用范围和身份核验边界。",
        ["不要把所有换汇渠道视为同一流程", "不要用外部外汇监管补规则"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "fx_pep_large_cash_edd",
        "money_exchange",
        "compliance_review",
        "汇兑机构 AML 复核人员",
        "复核政治人物或高风险客户的大额现金换汇与后续汇款安排",
        "判断是否需增强尽调、拒绝处理、持续监控或报告",
        ["客户风险身份", "现金/账户资金来源", "金额", "后续汇款目的地"],
        ["PEP", "现金换汇", "增强尽调", "汇款目的地"],
        "把客户风险身份、资金来源和金额条件组合成 AML/CFT 判断。",
        ["不要把PEP身份自动等同禁止交易", "不要把大额交易直接判为洗钱"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["commercial_bank"].extend([
    _frame(
        "bank_e_cny_redemption_data_transfer",
        "commercial_bank",
        "policy_interpretation",
        "商业银行数字人民币业务合规人员",
        "判断客户兑出数字人民币时交易资料应向哪些机构传送及适用限制",
        "判断资料传送对象、操作范围和客户授权/通知边界",
        ["操作类型", "运营机构/发行机构", "交易资料类型", "条款适用范围"],
        ["数字人民币", "兑出", "交易资料", "运营机构"],
        "用数字人民币兑出操作考察银行产品条款中的数据传送边界。",
        ["不要问“根据第几条”", "不要把资料传送扩大到所有银行业务"],
        ["L2", "L3", "L4", "L5"],
    ),
    _frame(
        "bank_fps_alias_payment_error",
        "commercial_bank",
        "customer_dispute",
        "商业银行 FPS 客服/运营人员",
        "处理客户使用手机号、邮箱或 FPS Identifier 发起付款后发现收款对象不符",
        "判断责任边界、是否可撤回、应如何通知或进入追款流程",
        ["识别码类型", "客户确认动作", "付款状态", "收款方状态"],
        ["FPS Identifier", "别名付款", "误付款", "追款"],
        "把别名、客户确认和付款状态组合成银行侧争议处理任务。",
        ["不要把所有误付款都判为银行可撤回", "不要省略客户确认动作"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "bank_trade_finance_document_condition",
        "commercial_bank",
        "product_design",
        "贸易融资业务审核人员",
        "审核信用证、单据或贸易融资申请中某项条件是否满足银行处理要求",
        "判断应接受、拒付、要求改单或补充单据",
        ["融资产品", "单据条件", "期限/提交状态", "不符点或例外"],
        ["贸易融资", "信用证", "单据审核", "不符点"],
        "用单据条件和产品规则考察商业银行贸易融资处理能力。",
        ["不要变成普通合同审查", "不要引入UCP规则除非材料出现"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["remittance_provider"].extend([
    _frame(
        "remittance_corridor_payout_agent_failure",
        "remittance_provider",
        "settlement_operations",
        "专业汇款机构 corridor 运营人员",
        "处理某汇款走指定国家/地区 corridor 时收款代理失败或状态回传异常",
        "判断应重试、改派代理、退汇、通知客户还是等待状态更新",
        ["收款 corridor", "payout agent 状态", "汇款状态", "客户通知要求"],
        ["corridor", "payout agent", "状态回传", "退汇"],
        "用收款代理状态和汇款生命周期考察 remittance flow 的真实操作。",
        ["不要把代理失败直接等同收款失败", "不要承诺材料未支持的到账时间"],
        ["L3", "L4"],
    ),
    _frame(
        "remittance_fee_fx_disclosure",
        "remittance_provider",
        "policy_interpretation",
        "汇款机构产品/合规人员",
        "判断客户汇款前应展示或适用哪些费用、汇率、到账时间或限制信息",
        "判断披露是否充分、哪项费用/汇率适用、是否需重新确认",
        ["费用项", "汇率或牌价", "到账时间", "客户确认状态"],
        ["汇款费用", "汇率披露", "到账时间", "客户确认"],
        "用费用和汇率披露规则考察汇款服务的客户告知边界。",
        ["不要把估算到账时间写成保证", "不要隐藏费用项"],
        ["L2", "L3", "L4"],
    ),
    _frame(
        "remittance_name_mismatch_return",
        "remittance_provider",
        "compliance_review",
        "汇款机构收款校验人员",
        "处理收款人姓名、账户或身份信息不匹配导致汇款不能入账的场景",
        "判断应补充资料、修改信息、退汇还是继续处理",
        ["收款人姓名", "账户/身份证明状态", "汇款状态", "修改或退款条件"],
        ["收款人校验", "姓名不匹配", "退汇", "补充资料"],
        "把身份/账户校验和汇款状态结合，考察资料不匹配处理规则。",
        ["不要把姓名轻微差异自动判为失败", "不要忽略汇款是否已支付给收款方"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["virtual_asset_institution"].extend([
    _frame(
        "va_travel_rule_counterparty_wallet",
        "virtual_asset_institution",
        "compliance_review",
        "虚拟资产转账合规人员",
        "判断客户向外部钱包或另一平台转出虚拟资产时是否满足资料传递要求",
        "判断是否可转出、需补充 counterparty 信息、延迟处理或拒绝",
        ["转出方向", "counterparty 类型", "钱包地址信息", "客户资料完整性"],
        ["Travel Rule", "外部钱包", "counterparty", "资料传递"],
        "用虚拟资产转账资料要求考察监管边界和合规动作。",
        ["不要把所有外部钱包转账都判为禁止", "不要混淆托管钱包与非托管钱包"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "va_stablecoin_redemption_reserve_boundary",
        "virtual_asset_institution",
        "policy_interpretation",
        "稳定币/虚拟资产产品合规人员",
        "判断客户赎回、储备资产或支付用途是否落入材料中的监管或产品边界",
        "判断是否可赎回、需披露储备信息、是否受支付或托管规则限制",
        ["资产类型", "赎回请求", "储备或托管安排", "支付用途"],
        ["稳定币", "赎回", "储备资产", "支付用途"],
        "用稳定币赎回或支付场景考察资产类型、托管和监管边界。",
        ["不要把稳定币等同银行存款", "不要用材料外监管政策补规则"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "va_sanction_screening_chain_transfer",
        "virtual_asset_institution",
        "compliance_review",
        "链上交易监控人员",
        "复核一笔虚拟资产转账因地址、制裁名单或交易路径命中规则的告警",
        "判断应放行、人工复核、拒绝、冻结或报告",
        ["链上地址风险", "交易路径", "客户身份", "告警规则"],
        ["链上转账", "制裁筛查", "地址风险", "交易监控"],
        "把链上地址风险和客户资料结合，考察虚拟资产合规处理能力。",
        ["不要把所有链上高风险都写成真实制裁命中", "不要省略客户身份"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["cross_border_payment_system"].extend([
    _frame(
        "system_chats_intraday_liquidity_shortfall",
        "cross_border_payment_system",
        "liquidity_management",
        "CHATS 资金/流动性运营人员",
        "处理参与者日间流动性不足导致大额支付排队、撤回或延迟结算",
        "判断应补足流动性、等待排队、取消指令还是触发系统规则",
        ["参与者身份", "账户余额/流动性", "支付金额", "系统排队或cut-off状态"],
        ["CHATS", "日间流动性", "大额支付", "排队", "结算账户"],
        "用流动性状态和支付队列规则考察大额支付系统结算能力。",
        ["不要只做余额比较", "不要忽略cut-off或排队状态"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "system_cips_participant_message_route",
        "cross_border_payment_system",
        "message_migration",
        "CIPS/跨境人民币支付运营人员",
        "判断参与者通过 CIPS 或代理行路径发送人民币跨境支付时的报文和路由要求",
        "判断应使用哪一路由、报文或参与者身份，字段缺失会怎样处理",
        ["参与者类型", "支付币种", "路由路径", "报文/字段状态"],
        ["CIPS", "人民币跨境支付", "参与者", "报文路由"],
        "把系统参与者身份、币种和报文要求组合成路由判断题。",
        ["不要把所有人民币跨境支付都默认走CIPS", "不要用SWIFT常识替代材料"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "system_interlinking_gateway_failure_responsibility",
        "cross_border_payment_system",
        "customer_dispute",
        "跨境支付互联运营/事故处理人员",
        "处理本地支付系统经 gateway 接入外地系统时的失败、状态不一致和责任分界",
        "判断问题属于本地参与者、gateway、外地系统还是客户资料条件",
        ["本地系统", "gateway实体", "外地系统状态", "支付指令状态"],
        ["payment system interlinking", "gateway", "跨境互联", "状态不一致"],
        "用多系统互联场景考察系统角色和责任边界。",
        ["不要把gateway写成普通代理行", "不要把互联模型泛化到所有跨境汇款"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["technical_service_provider"].extend([
    _frame(
        "tech_iso_field_mapping_exception",
        "technical_service_provider",
        "message_migration",
        "ISO 20022 迁移实施人员",
        "处理旧报文字段无法直接映射到 ISO 20022 新字段或结构化地址要求的场景",
        "判断字段应映射、补充、拒绝还是进入人工修复",
        ["旧报文字段", "ISO字段/组件", "结构化要求", "迁移阶段"],
        ["ISO 20022", "字段映射", "结构化地址", "人工修复"],
        "用字段迁移不一致考察报文标准和运营修复规则。",
        ["不要只问字段全称", "不要把兼容性建议写成强制规则"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "tech_qr_scheme_payload_validation",
        "technical_service_provider",
        "product_design",
        "支付二维码规范实施人员",
        "校验商户二维码 payload 中收款标识、机构代码、金额或附加字段是否符合规范",
        "判断二维码可受理、需拒绝、需补字段还是只能走人工处理",
        ["二维码类型", "payload字段", "商户/机构标识", "金额或附加信息"],
        ["二维码规范", "payload", "收款标识", "机构代码"],
        "用 payload 校验任务考察二维码规范和受理边界。",
        ["不要只问二维码是什么", "不要把所有字段缺失都写成交易失败"],
        ["L2", "L3", "L4"],
    ),
    _frame(
        "tech_gateway_idempotency_duplicate_payment",
        "technical_service_provider",
        "settlement_operations",
        "支付网关交易处理工程师",
        "处理商户重复提交同一支付请求导致幂等键、交易状态和清算结果不一致",
        "判断应返回原交易状态、新建交易、拒绝请求还是进入异常处理",
        ["商户请求ID/幂等键", "原交易状态", "重复请求时间", "清算状态"],
        ["支付网关", "幂等", "重复支付", "交易状态"],
        "用重复请求和交易状态考察接口处理与资金结果的一致性。",
        ["不要把重复请求自动判为重复扣款", "不要忽略原交易清算状态"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["payment_regulator"].extend([
    _frame(
        "regulator_authorized_payment_fraud_control",
        "payment_regulator",
        "compliance_review",
        "支付机构反诈骗/合规负责人",
        "评估授权支付诈骗场景下交易监控、客户警示、延迟处理或补救措施是否满足监管要求",
        "判断应采取哪类控制、是否通知客户、是否保留记录或升级处理",
        ["客户授权状态", "诈骗风险信号", "交易阶段", "机构控制措施"],
        ["授权支付诈骗", "交易监控", "客户警示", "补救措施"],
        "用授权支付诈骗事件考察监管要求和支付机构控制动作。",
        ["不要把客户已授权直接等同机构无责任", "不要写成普通诈骗科普"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "regulator_svf_float_safeguard",
        "payment_regulator",
        "policy_interpretation",
        "SVF/钱包机构监管事务人员",
        "判断储值支付工具客户备付资金、float 或保障安排是否符合监管边界",
        "判断资金应如何隔离、披露、保护或不得用于某类用途",
        ["SVF业务类型", "客户资金状态", "保障/隔离安排", "资金用途"],
        ["SVF", "客户备付资金", "float", "资金保障"],
        "用备付资金安排考察监管范围和客户资金保护要求。",
        ["不要把客户资金等同机构自有资金", "不要用材料外存款保险规则补答案"],
        ["L2", "L3", "L4", "L5"],
    ),
    _frame(
        "regulator_cross_border_data_reporting_boundary",
        "payment_regulator",
        "policy_interpretation",
        "跨境支付监管报送/数据合规人员",
        "判断支付机构跨境传输或报送交易数据时适用哪些范围、对象和限制",
        "判断数据可否传送、应传给谁、需哪些限制或客户保护措施",
        ["数据类型", "接收机构", "跨境/本地处理", "客户或交易场景"],
        ["支付数据", "监管报送", "跨境传输", "消费者保护"],
        "用具体数据流考察监管报送、消费者保护和业务必要性的边界。",
        ["不要把所有数据传输都写成禁止", "不要引入材料外隐私法原则"],
        ["L3", "L4", "L5"],
    ),
])

SCENARIO_BANK["international_card_scheme"].extend([
    _frame(
        "card_token_lifecycle_device_change",
        "international_card_scheme",
        "product_design",
        "卡网络 token 生命周期运营人员",
        "处理持卡人换设备、解绑钱包或重新绑定卡片后的 token 状态和交易可用性",
        "判断 token 应暂停、删除、重发、继续可用还是需重新认证",
        ["设备状态", "token状态", "钱包绑定状态", "认证/持卡人验证结果"],
        ["token lifecycle", "设备绑定", "钱包", "持卡人验证"],
        "用设备和 token 生命周期状态考察卡网络 tokenization 规则。",
        ["不要把token等同卡号", "不要把换设备直接等同重新发卡"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "card_cross_border_clearing_currency",
        "international_card_scheme",
        "settlement_operations",
        "卡组织清算/结算运营人员",
        "处理跨境卡交易的交易币种、清算币种、汇率或结算责任问题",
        "判断应按哪一币种清算、何时结算、费用或汇率规则如何适用",
        ["交易币种", "清算/结算币种", "发卡/收单地区", "清算日期或费率条件"],
        ["卡网络清算", "跨境交易", "清算币种", "结算责任"],
        "用跨境卡清算场景考察卡网络结算规则，而不是普通换汇题。",
        ["不要用实时汇率猜答案", "不要把发卡行和收单行责任混淆"],
        ["L3", "L4", "L5"],
    ),
    _frame(
        "card_3ds_authentication_liability_shift",
        "international_card_scheme",
        "compliance_review",
        "卡网络认证/争议规则人员",
        "判断一笔电商卡交易是否因 3DS 或认证结果影响欺诈争议责任分配",
        "判断责任是否转移、谁应举证、交易应如何进入争议流程",
        ["交易渠道", "3DS/认证结果", "争议类型", "商户/发卡行状态"],
        ["3DS", "认证", "liability shift", "欺诈争议"],
        "用认证结果和争议类型考察卡网络责任转移规则。",
        ["不要把认证成功等同没有欺诈", "不要用普通电商退款逻辑替代卡组织规则"],
        ["L3", "L4", "L5"],
    ),
])


_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "third_party_payment_receiving": (
        "商户收款", "收款码", "payment notification", "payment notice", "merchant receipt",
        "收款", "入账", "alipay", "wechat pay", "支付宝", "微信支付",
    ),
    "third_party_payment_acquiring": (
        "收单", "acquir", "merchant onboarding", "商户准入", "mcc", "退款", "拒付",
        "商户服务", "全渠道商户", "pos", "刷卡",
    ),
    "digital_wallet": (
        "wallet", "钱包", "電子錢包", "电子钱包", "stored value facility", "svf",
        "充值", "提现", "提現", "转账", "轉賬", "绑定", "綁定",
    ),
    "digital_bank": (
        "virtual bank", "digital bank", "数字银行", "數字銀行", "线上开户", "線上開戶",
        "网上银行", "網上銀行", "mobile banking", "open api", "开放银行",
    ),
    "money_exchange": (
        "foreign exchange", "fx", "currency exchange", "money exchange", "换汇", "換匯",
        "兑换", "兌換", "牌价", "牌價", "汇率", "匯率",
    ),
    "commercial_bank": (
        "bochk", "hsbc", "hang seng", "bank of china", "中银香港", "中銀香港",
        "滙豐", "汇丰", "恒生", "commercial bank", "银行账户", "銀行賬戶",
    ),
    "remittance_provider": (
        "remittance", "money transfer", "汇款", "匯款", "收款人", "payout",
        "到账", "到賬", "退汇", "退匯",
    ),
    "virtual_asset_institution": (
        "virtual asset", "虚拟资产", "虛擬資產", "crypto", "cryptocurrency",
        "stablecoin", "加密货币", "加密貨幣", "数字资产", "數字資產",
    ),
    "cross_border_payment_system": (
        "fps", "faster payment system", "轉數快", "转数快", "chats",
        "clearing house automated transfer system", "swift", "cips", "cnaps",
        "人民币跨境支付系统", "清算", "结算", "結算", "settlement", "clearing",
    ),
    "technical_service_provider": (
        "payment gateway", "gateway", "api", "sdk", "接口", "报文", "報文",
        "iso 20022", "iso20022", "message", "schema", "字段", "field",
        "风险系统", "風控系統", "交易监测系统",
    ),
    "payment_regulator": (
        "hkma", "hong kong monetary authority", "sfc", "监管", "監管", "牌照",
        "aml", "cft", "反洗钱", "反洗錢", "消费者保护", "消費者保護",
        "authorized payment fraud", "授权支付诈骗",
    ),
    "international_card_scheme": (
        "visa", "mastercard", "unionpay", "银联", "銀聯", "card scheme", "card network",
        "chargeback", "tokenization", "pan", "发卡行", "發卡行", "收单行",
    ),
}


_SOURCE_STRONG_CATEGORY: dict[str, str] = {
    "HKMA": "payment_regulator",
    "SFC": "payment_regulator",
    "UnionPay": "international_card_scheme",
    "Visa": "international_card_scheme",
    "Mastercard": "international_card_scheme",
    "BOCHK": "commercial_bank",
    "HSBC-HK": "commercial_bank",
    "HKICL": "cross_border_payment_system",
    "SWIFT": "cross_border_payment_system",
    "CIPS": "cross_border_payment_system",
}


def iter_scenario_frames() -> Iterable[dict[str, Any]]:
    for frames in SCENARIO_BANK.values():
        yield from frames


def _haystack(chunk: KnowledgeChunk) -> str:
    metadata = getattr(chunk, "metadata", {}) or {}
    pieces: list[str] = [
        chunk.section_path or "",
        chunk.domain or "",
        chunk.content[:5000] if chunk.content else "",
        " ".join(chunk.tags or []),
    ]
    for key in (
        "source_name",
        "category",
        "document_family",
        "document_title",
        "source_pdf",
        "md_filename",
        "recommended_use",
    ):
        value = metadata.get(key)
        if isinstance(value, str):
            pieces.append(value)
    for key in ("systems", "currencies"):
        value = metadata.get(key)
        if isinstance(value, list):
            pieces.extend(str(v) for v in value)
    return "\n".join(pieces).lower()


def detect_data_categories(chunk: KnowledgeChunk, max_items: int = 3) -> list[str]:
    """Return likely paper-facing data categories for a chunk."""
    metadata = getattr(chunk, "metadata", {}) or {}
    scores: dict[str, int] = {category: 0 for category in DATA_CATEGORY_LABELS}

    source_name = str(metadata.get("source_name") or "").strip()
    if source_name in _SOURCE_STRONG_CATEGORY:
        scores[_SOURCE_STRONG_CATEGORY[source_name]] += 5

    document_family = str(metadata.get("document_family") or "").upper()
    if document_family in {"FPS_RULES", "CHATS_RULES", "CHATS_DISCLOSURE", "SWIFT_ISO20022"}:
        scores["cross_border_payment_system"] += 4
    if document_family in {"ISO20022", "QR_SPEC"}:
        scores["technical_service_provider"] += 3
    if document_family == "HKMA_AML":
        scores["payment_regulator"] += 4
    if document_family == "ICC_TRADE_FINANCE":
        scores["commercial_bank"] += 2

    systems = {str(v).upper() for v in metadata.get("systems", []) or []}
    if systems & {"FPS", "CHATS", "SWIFT", "CIPS", "CNAPS"}:
        scores["cross_border_payment_system"] += 3
    if systems & {"ISO20022", "QR_CODE"}:
        scores["technical_service_provider"] += 2

    text = _haystack(chunk)
    for category, needles in _CATEGORY_KEYWORDS.items():
        for needle in needles:
            if needle.lower() in text:
                scores[category] += 1

    # Disambiguation: tokenization belongs to card networks unless virtual
    # asset wording is also present.
    if "tokenization" in text and not re.search(r"virtual asset|crypto|stablecoin|虚拟资产|虛擬資產", text):
        scores["international_card_scheme"] += 2
        scores["virtual_asset_institution"] = max(0, scores["virtual_asset_institution"] - 2)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [category for category, score in ranked if score > 0][:max_items]


def _semantic_business_scenarios(chunk: KnowledgeChunk) -> list[str]:
    metadata = getattr(chunk, "metadata", {}) or {}
    profile = metadata.get("semantic_profile", {})
    if not isinstance(profile, dict):
        return []
    values = profile.get("business_scenarios", [])
    if not isinstance(values, list):
        return []
    return [str(v).strip() for v in values if str(v).strip()]


def _blueprint_business_scenario(blueprint: dict[str, Any]) -> str:
    return str(blueprint.get("business_scenario") or "").strip()


def choose_scenario_frame(
    blueprint: dict[str, Any],
    chunk: KnowledgeChunk,
    level: str,
    rng: Optional[random.Random] = None,
    scenario_usage_counts: Optional[dict[str, int]] = None,
) -> Optional[dict[str, Any]]:
    """Choose a concrete scenario frame for this slot, if one is applicable."""
    if level == "L1":
        return None
    rng = rng or random.Random(0)
    data_categories = detect_data_categories(chunk, max_items=4)
    semantic_scenarios = set(_semantic_business_scenarios(chunk))
    blueprint_scenario = _blueprint_business_scenario(blueprint)

    candidates: list[tuple[int, dict[str, Any]]] = []
    for frame in iter_scenario_frames():
        if level not in frame.get("allowed_bloom_levels", []):
            continue
        score = 0
        if frame["data_category"] in data_categories:
            score += 5
        if blueprint_scenario and frame["business_scenario"] == blueprint_scenario:
            score += 5
        elif frame["business_scenario"] in semantic_scenarios:
            score += 3
        if not data_categories and not semantic_scenarios:
            score = 1
        if score > 0:
            candidates.append((score, frame))

    if not candidates:
        return None
    best_score = max(score for score, _ in candidates)
    top = sorted(
        [frame for score, frame in candidates if score == best_score],
        key=lambda f: f["scenario_id"],
    )
    if scenario_usage_counts is not None:
        min_usage = min(scenario_usage_counts.get(frame["scenario_id"], 0) for frame in top)
        top = [frame for frame in top if scenario_usage_counts.get(frame["scenario_id"], 0) == min_usage]
    return copy.deepcopy(rng.choice(top))


def attach_scenario_frame(
    blueprint: dict[str, Any],
    chunk: KnowledgeChunk,
    level: str,
    rng: Optional[random.Random] = None,
    scenario_usage_counts: Optional[dict[str, int]] = None,
) -> dict[str, Any]:
    """Attach a scenario frame without changing the source-grounded target."""
    out = dict(blueprint or {})
    if out.get("scenario_frame"):
        return out
    frame = choose_scenario_frame(
        out,
        chunk,
        level,
        rng=rng,
        scenario_usage_counts=scenario_usage_counts,
    )
    if frame:
        out["scenario_frame"] = frame
        if scenario_usage_counts is not None:
            scenario_id = str(frame.get("scenario_id") or "")
            if scenario_id:
                scenario_usage_counts[scenario_id] = scenario_usage_counts.get(scenario_id, 0) + 1
        out["data_categories"] = [
            {"id": cid, "label": DATA_CATEGORY_LABELS[cid]}
            for cid in detect_data_categories(chunk, max_items=3)
        ]
    return out
