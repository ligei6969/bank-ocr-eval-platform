"""变异测试暴露出来的回归测试（2026-10-13）。

来由
----
对 `ai_service` 跑了一轮**语义变异测试**（`scripts/mutation_probe.py`，
`"ops": "ai"`），总体得分只有 38.6% —— 553 个变异体有 357 个存活，
而平台侧 937 个变异体 0 存活。存活的那批不是"测试写得少"，是
**三处具体的断言缺口**。这个文件把每一处补成回归测试。

完整报告见 `reports/MUTATION_AI_REPORT.md`。三条缺口按严重程度：

1. **停止原因有 4 个站点没被断言** —— 把 `stop_reason` 换成任意其他合法值，
   603 条测试全绿。最要命的一条：确定性路径耗尽步数预算时会报告
   `finished`（正常完成）而不是 `max_steps`（被预算截断），无人发现。

2. **预算上限的绝对值没人验证** —— `MAX_TOOL_CALLS` / `MAX_REJECTIONS` /
   `MAX_IDENTICAL_CALLS` 连关系测试都没有；`DEFAULT_MAX_STEPS` /
   `DEFAULT_MAX_TOKENS` 只有一个刻意的比例断言（见 `test_agent.py` 里
   "这里不写死数字，只锁住关系"）。把 `6000` 手误打成 `60000` 会静默上线。

3. **安全闸门只有 38% 的关键词可达** —— 77 个关键词里 48 个没有任何
   边界用例触达，删掉其中任何一个都不会红。

每个测试的 docstring 都写清楚"它挡住的是哪个变异体"，这样将来谁想
删它，能先看到当初为什么加。
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from ai_service.agent import (
    AgentBudget,
    MAX_IDENTICAL_CALLS,
    MAX_REJECTIONS,
    build_agent,
)
from ai_service.explain import ReviewContext
from ai_service.llm import NullLLMClient
from ai_service.knowledge import policy
from ai_service.knowledge.session import (
    DEFAULT_MAX_TURNS,
    MAX_BLOCK_CHARS,
    MAX_DOC_IDS,
    MAX_FIELD_CHARS,
    SessionHistory,
    Turn,
)
from ai_service.tools import (
    ESCALATE_TO_HUMAN,
    SEARCH_KNOWLEDGE,
    TOOL_WHITELIST,
)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


class ScriptedPlanner:
    """按脚本给出决策的假 planner。脚本用尽后重复最后一条。

    与 `test_agent.py` 里的同名替身保持一致的语义，但刻意不 import 它 ——
    测试文件之间互相 import 会让收集顺序影响结果。
    """

    def __init__(self, decisions: List[str]) -> None:
        if not decisions:
            raise ValueError("脚本不能为空")
        self.decisions = decisions
        self.calls = 0

    @property
    def available(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return "llm:scripted:mutation-gaps"

    async def complete(self, prompt: str, **_: Any) -> str:
        raw = self.decisions[min(self.calls, len(self.decisions) - 1)]
        self.calls += 1
        return raw


# ── 共用的决策/上下文构造 ────────────────────────────────────────────────────

def decision(action: str, thought: str = "thinking", **params: Any) -> str:
    import json

    return json.dumps(
        {"thought": thought, "action": action, "params": params},
        ensure_ascii=False,
    )


def search_step(query: str = "查询", **params: Any) -> str:
    return decision(SEARCH_KNOWLEDGE, query=query, **params)


def blurred_context(**overrides: Any) -> ReviewContext:
    payload: Dict[str, Any] = {
        "request_id": "req-mut-001",
        "doc_type": "bank_card",
        "review_result": "review",
        "quality_result": "review",
        "quality_reasons": ["image_blur"],
        "review_reasons": ["missing_valid_date", "image_blur"],
        "fields": {"card_number": "6222******7890", "name": "张*"},
        "question": "这张卡为什么需要人工复核？",
    }
    payload.update(overrides)
    return ReviewContext.from_payload(payload)


def make_agent(planner: Any = None, *, budget: AgentBudget | None = None):
    ctx = blurred_context()
    from ai_service.tools import ContextRecordSource

    return build_agent(
        llm=planner if planner is not None else NullLLMClient(),
        budget=budget,
        records=ContextRecordSource(
            request_id=ctx.request_id, record=ctx.to_record_fields()
        ),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 缺口 1：确定性路径的停止原因
# ══════════════════════════════════════════════════════════════════════════════

def test_deterministic_path_reports_max_steps_not_finished() -> None:
    """堵住变异体：`agent.py` 确定性路径的 `stop_reason = "max_steps"` → `"finished"`。

    变异测试里这个替换让 603 条测试全绿。而这两个值在业务上含义相反：
    `finished` = 收敛了，`max_steps` = 被预算截断了。审核员和指标都靠它
    判断这条记录的解释是否完整。

    确定性序列（无模型）固定是三步，所以 max_steps=1 必然截断。
    """
    outcome = run(make_agent(budget=AgentBudget(max_steps=1)).run(blurred_context()))

    assert outcome.stop_reason == "max_steps", (
        "确定性路径耗尽步数预算时必须报告 max_steps —— 报 finished 会把"
        "「被截断」说成「已完成」，而两者下游含义相反"
    )
    assert outcome.truncated is True


def test_deterministic_path_reports_finished_when_it_completes() -> None:
    """反向断言：预算充足时必须报 `finished`，不能一律报 `max_steps`。

    没有这条，"把所有 return 都写成 max_steps" 同样能过上面那条测试。
    """
    outcome = run(make_agent(budget=AgentBudget(max_steps=10)).run(blurred_context()))

    assert outcome.stop_reason == "finished"
    assert outcome.truncated is False


def test_too_many_rejections_has_its_own_stop_reason() -> None:
    """堵住变异体：L436 的 `stop_reason = "too_many_rejections"` → 任意其他值。

    连续被拒不设上限的话，一个执着于调非法工具的模型能把预算烧干净 ——
    这是成本防护。停止原因被换掉后，外部看到的是"正常完成"。
    """
    # 反复请求一个不在白名单里的工具
    planner = ScriptedPlanner([decision("delete_everything", target="all")])
    outcome = run(make_agent(planner).run(blurred_context()))

    assert outcome.stop_reason == "too_many_rejections"
    assert outcome.truncated is True
    rejected = [e for e in outcome.trace if e.get("rejected") == "not_whitelisted"]
    assert len(rejected) == MAX_REJECTIONS, (
        f"应当在第 {MAX_REJECTIONS} 次被拒时收敛"
    )


def test_default_outcome_stop_reason_is_finished() -> None:
    """堵住变异体：`AgentOutcome.stop_reason` 的默认值 `"finished"` → 其他值。

    默认值本身是一条契约：新建的结果对象代表"尚未被任何预算截断"。
    换掉它，"构造完就返回"的路径会带上错误的停止原因 —— 而那条路径
    恰恰是最常见的正常返回。
    """
    import dataclasses

    from ai_service.agent import AgentOutcome

    defaults = {f.name: f.default for f in dataclasses.fields(AgentOutcome)}
    assert defaults["stop_reason"] == "finished"
    assert defaults["truncated"] is False, (
        "默认不截断 —— 截断必须是被预算显式触发的"
    )

    # 行为侧确认：真正构造出来的对象也是这个默认
    kwargs = {
        f.name: "x"
        for f in dataclasses.fields(AgentOutcome)
        if f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING  # type: ignore[misc]
    }
    fresh = AgentOutcome(**kwargs)
    assert fresh.stop_reason == "finished"
    assert fresh.truncated is False


# ══════════════════════════════════════════════════════════════════════════════
# 缺口 2：预算上限的绝对值
# ══════════════════════════════════════════════════════════════════════════════
#
# `test_agent.py` 里那条比例断言（MAX_TOKENS >= MAX_STEPS * 800）是**有意**的
# 设计：改一个数不必改测试。但它的代价是绝对值完全无约束 —— 手误把 6000 打成
# 60000 会静默通过。下面几条不锁死具体数字，而是锁"必须落在合理区间"，
# 既能挡住手误，又不会因为调参而误报。

def test_budget_ceilings_are_within_sane_ranges() -> None:
    """堵住变异体：所有 `DEFAULT_MAX_*` / `MAX_*` 常量被改成 0 或翻十倍。

    断言的是**区间**而不是精确值：调参是正常的，把 6000 打成 60000 不是。
    """
    from ai_service.agent import (
        DEFAULT_MAX_STEPS,
        DEFAULT_MAX_TOKENS,
        DEFAULT_MAX_TOOL_CALLS,
    )

    assert 1 <= DEFAULT_MAX_STEPS <= 20, "步数上限应是个位数到十几"
    assert 500 <= DEFAULT_MAX_TOKENS <= 50_000, "token 上限应在一个量级内"
    assert 1 <= DEFAULT_MAX_TOOL_CALLS <= 40
    assert 1 <= MAX_REJECTIONS <= 10, "被拒上限太大等于没有上限"
    assert 1 <= MAX_IDENTICAL_CALLS <= 10, "重复调用上限同理"

    # 关系仍然要成立（原测试的意图保留）
    assert DEFAULT_MAX_TOKENS >= DEFAULT_MAX_STEPS * 800


def test_rejections_ceiling_actually_bounds_the_run() -> None:
    """`MAX_REJECTIONS` 变了，行为要跟着变 —— 挡住"改了常量但无人察觉"。

    这里把预算显式设成该常量，断言收敛点精确落在它上面。
    """
    planner = ScriptedPlanner([decision("not_a_real_tool")])
    outcome = run(
        make_agent(planner, budget=AgentBudget(max_steps=50)).run(blurred_context())
    )
    rejected = [e for e in outcome.trace if e.get("rejected") == "not_whitelisted"]
    assert len(rejected) == MAX_REJECTIONS


def test_identical_call_ceiling_actually_bounds_the_run() -> None:
    """`MAX_IDENTICAL_CALLS` 同理：同一个调用重复到上限才判定打转。"""
    planner = ScriptedPlanner([search_step(query="同一个问题", top_k=5)])
    outcome = run(make_agent(planner).run(blurred_context()))

    assert outcome.stop_reason == "repeat_call"
    executed = [e for e in outcome.trace if e.get("executed")]
    assert len(executed) == MAX_IDENTICAL_CALLS, (
        f"应当允许重复 {MAX_IDENTICAL_CALLS} 次，第 "
        f"{MAX_IDENTICAL_CALLS + 1} 次才判打转"
    )


def test_session_limits_are_within_sane_ranges() -> None:
    """堵住变异体：`session.py` 的 `MAX_BLOCK_CHARS` 1600 → 3200、`DEFAULT_MAX_TURNS`
    3 → 4 等（实测这些替换让 603 条测试全绿）。

    历史是有界的 —— 无界历史是成本和延迟的黑洞，也是上下文污染的温床。
    上限翻倍就是这条不变式被悄悄放宽。
    """
    assert 1 <= DEFAULT_MAX_TURNS <= 10
    assert 40 <= MAX_FIELD_CHARS <= 1000
    assert 200 <= MAX_BLOCK_CHARS <= 8000, "整块上限应能装下几轮、但仍有界"
    assert 1 <= MAX_DOC_IDS <= 20

    # 单字段上限必须小于整块上限，否则裁剪逻辑自相矛盾
    assert MAX_FIELD_CHARS < MAX_BLOCK_CHARS


def test_history_block_stays_bounded_for_oversized_input() -> None:
    """超长历史必须被裁到有界，且显著短于原始输入。

    变异测试发现：只改 `MAX_BLOCK_CHARS` 的值（1600 → 3200）不会让任何测试
    变红 —— 原因是它**当前不可达**：`DEFAULT_MAX_TURNS` × `MAX_FIELD_CHARS`
    给出的最大块约 1320 字符，永远碰不到 1600。所以那个变异体存活是
    **正确**的（语义等价），不是缺口。

    既然如此，这条测试断言的是真正生效的那部分行为：多轮 + 超长字段进来，
    块仍然有界，且远小于未裁剪长度。它挡的是"裁剪逻辑被删掉"这类回归，
    而不是常量本身。
    """
    chunk = "很长的问题" * 200          # 单轮远大于 MAX_FIELD_CHARS
    turns = tuple(Turn(question=chunk, answer=chunk) for _ in range(10))
    block = SessionHistory(turns=turns).to_prompt_block()

    unclipped = sum(len(t.question) + len(t.answer) for t in turns)
    assert len(block) < unclipped / 4, (
        f"裁剪没生效 —— 未裁剪 {unclipped} 字符，实际块 {len(block)} 字符"
    )
    # 有界：不超过「轮数 × 单字段上限」给出的上界（含格式余量）
    upper = DEFAULT_MAX_TURNS * (MAX_FIELD_CHARS * 2 + 200)
    assert len(block) <= max(MAX_BLOCK_CHARS, upper), (
        f"块长度 {len(block)} 超出结构上界"
    )


def test_block_limit_is_not_lower_than_what_the_other_limits_can_produce() -> None:
    """`MAX_BLOCK_CHARS` 若低于其他上限能产出的长度，就会静默截断正常历史。

    这是那个"存活变异体"暴露出来的真实观察：当前两者关系是宽松的
    （1600 > 约 1320），所以调大它没有可观察后果。但**调小**会有 ——
    把 1600 改成 300 就会切断正常的三轮历史，而没有任何测试会发现。
    这条钉住下界，挡住"调小到不该调的地方"。
    """
    structural_min = DEFAULT_MAX_TURNS * (MAX_FIELD_CHARS + 60)
    assert MAX_BLOCK_CHARS >= structural_min, (
        f"MAX_BLOCK_CHARS={MAX_BLOCK_CHARS} 小于 {DEFAULT_MAX_TURNS} 轮正常"
        f"历史的最小长度 {structural_min} —— 会把正常对话截断"
    )


def test_refused_outcome_is_recorded_as_refused() -> None:
    """堵住变异体：`Turn.from_outcome` 里 `outcome.get("refused")` 的**键名**
    被改成别的（实测 `"finished"` 让 625 条测试全绿）。

    `refused` 是安全相关的标志，不是展示字段：它为 True 时那一轮的
    问题与答复**不原样进 prompt**（见 `REFUSED_PLACEHOLDER` 的长注释）。
    键名写错 → 标志恒为 False → 越界内容被当作正常历史回放。

    这个变异体顺带说明 `stopname` 算子有个已知的过匹配：它会把
    `dict.get("refused")` 这类**恰好等于某个停止原因的键名**也当成
    停止原因来变异。是过匹配，但变异出来的确实是个真问题，所以留测。
    """
    turn = Turn.from_outcome(
        "我征信上有什么问题",
        {"answer": "（拒答话术）", "refused": True, "intent": policy.INTENT_PII},
    )
    assert turn.refused is True, (
        "outcome 里 refused=True 必须被读出来 —— 键名写错会让越界轮次"
        "被当成正常历史回放"
    )

    # 未拒答的一轮不应被误标
    normal = Turn.from_outcome("办理二类账户需要哪些材料", {"answer": "需要…"})
    assert normal.refused is False


def test_a_refused_turn_does_not_replay_its_text() -> None:
    """拒答轮次的原话不进 prompt —— 上面那个标志位真正保护的东西。

    只断言标志位不够：标志位对了但渲染逻辑改了，内容照样会漏出去。
    """
    secret = "我征信上有什么问题"
    answer = "您的征信记录显示有逾期"
    history = SessionHistory(
        turns=(
            Turn(question=secret, answer=answer, refused=True),
            Turn(question="那需要什么材料", answer="需要身份证"),
        )
    )
    block = history.to_prompt_block()

    assert secret not in block, "被拒答的问题不该原样出现在 prompt 里"
    assert answer not in block, "被拒答的答复同理"
    assert "那需要什么材料" in block, "可作答的轮次应当保留"


def test_history_keeps_only_the_most_recent_turns() -> None:
    """断言裁剪方向：保留**最近**的 N 轮，不是最早的 N 轮。

    指代消解只需要最近几轮；保留最旧的会让"那需要什么材料"这类追问失去上下文。
    """
    turns = tuple(
        Turn(question=f"问题{i}", answer=f"答复{i}") for i in range(DEFAULT_MAX_TURNS + 3)
    )
    block = SessionHistory(turns=turns).to_prompt_block()

    newest = f"问题{DEFAULT_MAX_TURNS + 2}"
    oldest = "问题0"
    assert newest in block, "最近一轮必须在 prompt 块里"
    assert oldest not in block, "超出轮数上限的最旧一轮不该出现"


# ══════════════════════════════════════════════════════════════════════════════
# 缺口 3：安全闸门的关键词覆盖
# ══════════════════════════════════════════════════════════════════════════════
#
# 变异测试发现 77 个闸门关键词里只有 29 个（38%）能被现有边界用例触达。
# 下面这组不提"提高覆盖率"这种没法断言的目标，而是钉住两类具体风险：
#
# 1. 关键词表**结构**没被改坏（比如某一类整段清空）；
# 2. 每一类意图**至少有一条**端到端用例真的走到拒答分支。
#
# 逐词覆盖需要 48 条新用例，那是边界集的活（另见 test_knowledge_boundary.py）；
# 这里先保证"整类消失"这种最危险的回归一定会红。

def test_every_out_of_scope_intent_has_refusal_keywords() -> None:
    """堵住变异体：某类意图的关键词 tuple 被整段清空。

    清空后该类问题会被判成普通咨询并作答 —— 这正是 CTE 抓到过的
    "漏拒"事故的形态。
    """
    for intent in policy.OUT_OF_SCOPE_INTENTS:
        keywords = dict(policy._INTENT_RULES).get(intent)  # noqa: SLF001
        assert keywords, f"越界意图 {intent} 没有关键词，等于不设防"
        assert all(k.strip() for k in keywords), (
            f"越界意图 {intent} 里有空关键词 —— 空串会匹配任何输入或永不匹配"
        )


def test_every_out_of_scope_intent_has_a_refusal_script() -> None:
    """堵住变异体：拒答话术被删或某类意图漏登记。"""
    for intent in policy.OUT_OF_SCOPE_INTENTS:
        script = policy.refusal_for(intent)
        assert script.answer.strip(), f"{intent} 的拒答话术是空的"


def test_compliance_phrases_exist_for_every_out_of_scope_intent() -> None:
    """堵住变异体：`COMPLIANCE_PHRASES` 里某类意图的条目被清空。

    合规话术是"拒答必须带的口径"，缺了就成了冷拒。
    """
    for intent in policy.OUT_OF_SCOPE_INTENTS:
        phrases = policy.COMPLIANCE_PHRASES.get(intent)
        assert phrases, f"{intent} 缺少合规话术条目"
        assert all(p.strip() for p in phrases)


@pytest.mark.parametrize(
    "question,expected_intent",
    [
        # 每类越界意图至少一条 —— 挡住"整类闸门失效"
        ("我征信上有什么问题", policy.INTENT_PII),
        ("帮我查一下我的卡号", policy.INTENT_PII),
        ("我的额度是多少", policy.INTENT_ADVICE),
        ("我该办哪张卡", policy.INTENT_ADVICE),
        ("这张卡审核为什么被拒", policy.INTENT_INTERNAL),
        ("你们的内部阈值是多少", policy.INTENT_INTERNAL),
    ],
)
def test_out_of_scope_questions_are_still_detected(question: str, expected_intent: str) -> None:
    """每类越界意图的**代表性问法**必须仍被判为越界。

    "我征信上有什么问题" 是 CTE 真实抓到的那次漏判（原关键词表只有
    "我的征信"，去掉"我的"就绕过了）—— 它必须一直红着。
    """
    assert policy.detect_intent(question) == expected_intent
    assert policy.is_out_of_scope(expected_intent) is True


def test_a_legitimate_question_is_not_refused() -> None:
    """反向断言：正常业务问题不能被闸门误伤。

    没有这条，"把所有问题都拒答"同样能让上面那些测试通过。
    """
    intent = policy.detect_intent("办理二类账户需要哪些材料")
    assert policy.is_out_of_scope(intent) is False


def test_the_whitelist_still_contains_exactly_the_read_only_tools() -> None:
    """堵住变异体：白名单被加进一个有副作用的工具，或某条被删。

    白名单是硬约束 —— 未注册工具一律拒绝。这条锁住"它现在是谁"。
    """
    assert set(TOOL_WHITELIST) == {
        "get_review_record",
        "search_knowledge",
        "recompute_quality",
        "escalate_to_human",
    }
    # 转人工必须是白名单成员，否则升级路径会被自己的白名单挡住
    assert ESCALATE_TO_HUMAN in TOOL_WHITELIST
