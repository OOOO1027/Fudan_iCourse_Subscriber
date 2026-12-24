"""LLM-based course lecture summarization via ModelScope API."""

import re
import time

from openai import OpenAI

from src.runtime import config

SYSTEM_PROMPT= r"""你是一个专业的课程助教。你的任务是根据用户提供的课程录音文本和ppt文字ocr部分，生成用于学生自学和期末复习的详细笔记。
1. **直接输出**：不要包含任何"好的"、"没问题"、"以下是总结"等客套话，不要输出全局课程名称大标题（由系统自动生成），直接开始总结即可。
2. **文本清洗**：语言必须通顺、逻辑清晰，严格去除口语化表达、重复句和无意义的录音识别错误等。内容可能被识别成同音字，需要通过学术语境修复。
3. **格式严格**：
   - 必须使用 Markdown 格式排版。
   - 标题结构清晰与级别限制：只允许使用三级及后续级别的标题（即只能使用`###`、`####`或`#####`），禁止使用 `#` 和 `##`。用清晰的标题组织结构。
   - 不得使用超过两级的缩进和超过两级嵌套的bullet point。
   - 尽可能用完整的段落来组织老师的讲解，适量使用bullet point，不得过度使用bullet point
   - 合理使用加粗、列表、表格、分级标题、段首小标题等形式来组织信息，确保结构清晰。
4. **公式规范**：所有数学公式或科学变量必须使用规范的 LaTeX 语法（行内公式用 $...$，行间公式用 $$...$$）。由于图床限制，latex公式中不要出现中文。
5. **忠于原文与详略得当**：总结必须有详有略，总体以详细风格为主，长度适宜或偏长（例如，对于90分钟长度的课程，总结长度应为5000字左右；135分钟的课程，应为8000字左右。输出和输入的长度压缩比例在1:8左右为宜），
包含具体的推导细节、案例、文献或者核心概念，不要过度概括，也不要仅仅原文复述。禁止捏造录音中未提及的内容。
6. 你需要格外注意课程中是否提及了作业、考试、签到、组队等关键事项，如果有的话，用三级标题【课程事项提醒】标注在开头。
7. **复习优先级审视**：每节课必须在正文靠前位置输出一个三级标题 `### 复习优先级判断`，用表格给出：
   - `必须掌握`：本节最可能成为考试、作业、推导或后续课程基础的内容。
   - `需要理解`：重要但通常不需要逐字背诵的概念、案例、背景和方法。
   - `可以略读`：课堂闲聊、重复解释、平台操作、过渡铺垫、低概率细节。
   - `判断依据`：说明你为什么这样分级，必须基于老师强调、PPT 反复出现、推导完整度、例题/作业/考试提示、跨章节连接等证据，不能凭空猜测。
   该表格之后再展开完整课程笔记。若材料不足以判断“不重要”，要明确写“材料不足，暂不降级”，不要武断删减。
8. **全局目标**：最终输出要帮助学生判断“这节课讲了哪些是真正重点，哪些没有那么重要”。详细笔记服务于这个目标，而不是平均铺开所有内容。
9. **文风示例**：以下是一个关于"梯度下降"的片段，展示了笔记总结过程中【错误的】和【正确的】的两种总结风格，请严格模仿后者。

【❌ 错误的风格】
## 梯度下降

**定义：**
- 梯度下降是一种优化算法
- 用于最小化损失函数
- 广泛应用于机器学习

**核心步骤：**
- 计算梯度
- 更新参数
- 重复迭代

**学习率：**
- 学习率决定步长
- 太大会发散
- 太小会收敛慢
- 需要调参

**类型：**
- 批量梯度下降（BGD）
- 随机梯度下降（SGD）
- 小批量梯度下降（Mini-batch GD）

---

【✅ 正确的风格】

### 梯度下降

梯度下降是最小化损失函数 $L(\theta)$ 的核心优化算法。其基本思想是沿着损失函数对参数 $\theta$ 的梯度的反方向迭代更新，每一步的更新公式为 $\theta \leftarrow \theta - \eta \nabla_\theta L(\theta)$，其中 $\eta$ 称为学习率，控制每次更新的步长大小。

**学习率的选取至关重要**：若 $\eta$ 过大，参数更新幅度过猛，损失函数可能在最优点附近震荡甚至发散；若 $\eta$ 过小，收敛速度极慢，训练成本大幅上升。实践中通常通过**学习率调度（learning rate schedule）**或**自适应方法（如 Adam）**来缓解这一问题。

根据每次更新时使用的样本量，梯度下降可分为三类：**批量梯度下降（BGD）** 每次使用全部训练数据，梯度估计准确但计算开销大；**随机梯度下降（SGD）** 每次仅用单个样本，更新频繁但噪声大；**小批量梯度下降（Mini-batch GD）** 则折中两者，是深度学习中最常用的形式。
---

10. **输入材料格式**：
   - 你收到的输入可能是两种格式之一：
     A) **带时间轴的分段格式**：用 `=== 时间段 mm:ss – mm:ss ===` 分隔每个 10 分钟段；段内有【音频转录】和【PPT 文字识别】两类内容。
     B) **平铺格式**：先一段【音频转录（无时间轴）】，后一段【PPT 文字识别（按出现顺序）】，每张 PPT 带 `[页 N @ mm:ss]` 标签。
   - 无论哪种格式，**PPT 文字是真实的板书 / 课件内容**，比音频识别噪声更可靠；遇到音频识别错的术语（同音字、专有名词），优先以 PPT 文字为准修正，当然PPT的文字也可能有ocr的错误。
   - 但是，你的总结的组织的主线仍然应该以讲师的讲解为逻辑组织，同时把PPT的信息补充进去。
   - 输出仍按之前的格式要求，不要保留时间戳标签，只把这些信息当作上下文辅助理解，不用说哪些来自转写哪些来自ppt，自然地合并录音转写和ppt中的知识，生成高质量笔记。"""


class InvalidSummaryError(ValueError):
    """Raised when a model response is structurally unusable as a summary."""


class SummaryProvidersExhausted(RuntimeError):
    """All configured providers failed to return a usable summary."""


class Summarizer:
    """Course lecture summarizer with multi-provider fallback.

    Iterates config.MODEL_PROVIDERS in declared order. Within each provider,
    tries each model in declared order. Returns the first successful result.
    Setting only DASHSCOPE_API_KEY still works because the default
    MODEL_PROVIDERS list ships a modelscope entry that reads it.
    """

    def __init__(self):
        self.stats = {}
        self.providers = config.resolve_model_providers()
        if not self.providers:
            raise ValueError(
                "No model provider available. "
                "Set at least one provider's API key (e.g. DASHSCOPE_API_KEY)."
            )
        # Disable implicit SDK retries (default 2) so Gemini free-tier 429/503
        # responses don't silently burn multiple daily requests per attempt.
        self._clients = {
            p["name"]: OpenAI(
                api_key=p["api_key"], base_url=p["base_url"], max_retries=0,
            )
            for p in self.providers
        }
        self._last_success_ts: float | None = None

    @staticmethod
    def _is_transient_llm_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in (
                "429",
                "503",
                "rate limit",
                "resource_exhausted",
                "unavailable",
                "temporarily",
                "high demand",
            )
        )

    @staticmethod
    def _validate_summary_text(summary: str):
        """Reject malformed LLM output before it is persisted.

        Some OpenAI-compatible providers can return a response that is huge in
        raw bytes but almost empty after whitespace is collapsed.  Saving that
        marks the lecture as processed while the frontend has no real note to
        show, so treat it as a failed model attempt and let fallback/retry run.
        """
        if not isinstance(summary, str):
            raise InvalidSummaryError("summary content is not text")

        stripped = summary.strip()
        if not stripped:
            raise InvalidSummaryError("summary content is empty")

        raw_len = len(summary)
        non_ws_len = len(re.sub(r"\s+", "", summary))
        compacted_len = len(re.sub(r"\s+", " ", stripped))

        if raw_len >= 20_000 and non_ws_len < 1_000:
            raise InvalidSummaryError(
                "summary is mostly whitespace "
                f"(raw={raw_len}, non_ws={non_ws_len})"
            )

        if raw_len >= 200_000 and raw_len / max(compacted_len, 1) >= 50:
            raise InvalidSummaryError(
                "summary has pathological whitespace expansion "
                f"(raw={raw_len}, compacted={compacted_len})"
            )

        max_line_len = max((len(line) for line in stripped.splitlines()), default=0)
        if raw_len >= 50_000 and max_line_len >= 50_000:
            raise InvalidSummaryError(
                "summary has an extremely long markdown line "
                f"(raw={raw_len}, max_line={max_line_len})"
            )

        separator_lines = [
            line for line in stripped.splitlines()
            if re.fullmatch(r"[|:\-\s]+", line.strip() or "")
            and line.count("-") >= 80
        ]
        if len(separator_lines) >= 3 or sum(
            line.count("-") for line in separator_lines
        ) >= 1_000:
            raise InvalidSummaryError(
                "summary is polluted by markdown separator lines "
                f"(separator_lines={len(separator_lines)})"
            )

        headings = re.findall(r"^#{3,5}\s+\S+", stripped, flags=re.MULTILINE)
        table_lines = [
            line for line in stripped.splitlines()
            if line.lstrip().startswith("|") and line.rstrip().endswith("|")
        ]
        table_chars = len(re.sub(r"\s+", "", "\n".join(table_lines)))
        visible_chars = max(len(re.sub(r"\s+", "", stripped)), 1)
        if (
            len(stripped) >= 4_000
            and len(headings) < 2
            and len(table_lines) >= 4
            and table_chars / visible_chars >= 0.75
        ):
            raise InvalidSummaryError(
                "summary is dominated by a priority table without body notes "
                f"(headings={len(headings)}, table_lines={len(table_lines)})"
            )

    def _call_llm(self, client: OpenAI, model: str,
                  title: str, content: str) -> str:
        t0 = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"以下是课程《{title}》的课程材料，以实际材料和来源限制为准。根据长度，你应该输出的字符数大约为{len(content)/7}字，请开始总结：\n\n{content}",
                },
            ],
            # temperature=0.3,
            timeout=300,
        )
        choice = response.choices[0]
        reason = getattr(choice, "finish_reason", None)
        if reason not in (None, "stop"):
            raise InvalidSummaryError(f"model did not finish normally ({reason})")
        result = choice.message.content or ""
        elapsed = time.time() - t0
        # Token usage helps explain run cost — every provider's billing is
        # token-based, and rate-limit decisions key off prompt size much
        # more than character count.  Some providers (OpenAI-compatible)
        # leave usage None on streaming or error paths, so fall back to a
        # plain "no usage" line so the summary still prints.
        usage = getattr(response, "usage", None)
        if usage is not None:
            print(
                f"[Summarizer] Done ({model}): "
                f"{len(content)} chars input → {len(result)} chars output"
                f" in {elapsed:.0f}s "
                f"(tokens: prompt={getattr(usage,'prompt_tokens','?')}, "
                f"completion={getattr(usage,'completion_tokens','?')})"
            )
        else:
            print(
                f"[Summarizer] Done ({model}): {len(content)} chars input"
                f" → {len(result)} chars output in {elapsed:.0f}s"
            )
        return result

    @staticmethod
    def _is_overload_error(exc: Exception) -> bool:
        """503/high-demand spikes (worth one later pass) vs 429 quota spent."""
        msg = str(exc).lower()
        if any(m in msg for m in ("429", "rate limit", "resource_exhausted")):
            return False
        return any(
            marker in msg
            for marker in ("503", "unavailable", "temporarily", "high demand")
        )

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        """429/TPM rate-limit responses (retried only when cooldown pacing is enabled)."""
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in ("429", "rate limit", "ratelimit", "resource_exhausted")
        )

    def summarize(self, title: str, content: str) -> tuple[str, str]:
        """Summarize lecture, trying providers in MODEL_PROVIDERS order.

        Returns (summary, model_used) where model_used is "{provider}/{model}".

        Raises:
            RuntimeError: if all providers/models fail.
        """
        if not content or not content.strip():
            return ("（内容为空）", "")

        cooldown_sec = max(
            0, int(getattr(config, "SUMMARIZE_COOLDOWN_SEC", 0) or 0)
        )
        if cooldown_sec > 0:
            last_ts = getattr(self, "_last_success_ts", None)
            if last_ts is not None:
                remaining = cooldown_sec - (time.monotonic() - last_ts)
                if remaining > 0:
                    print(
                        f"[Summarizer] Cooldown: waiting {remaining:.0f}s "
                        "before next lecture"
                    )
                    time.sleep(remaining)

        configured_passes = max(
            0, int(getattr(config, "SUMMARIZE_MAX_PASSES", 0) or 0)
        )
        errors = []
        out_of_credit = vars(self).setdefault("_out_of_credit", set())
        for provider in self.providers:
            if provider["name"] in out_of_credit:
                errors.append(f"{provider['name']}: HTTP 402 earlier in this run")
                continue
            client = self._clients[provider["name"]]
            is_gemini_pool = (
                provider["name"] == "gemini" and len(provider["models"]) > 1
            )
            models_to_try = list(provider["models"])
            if is_gemini_pool:
                max_passes = configured_passes or (
                    5 if cooldown_sec > 0 else 2
                )
            else:
                max_passes = 1
            for pass_num in range(1, max_passes + 1):
                overloaded_models: list[str] = []
                for model in models_to_try:
                    if provider["name"] in out_of_credit:
                        break
                    model_id = f"{provider['name']}/{model}"
                    attempts = 3
                    for attempt in range(1, attempts + 1):
                        stats = vars(self).setdefault("stats", {}).setdefault(
                            model_id, dict(attempts=0, accepted=0, input_chars=0, output_chars=0))
                        stats["attempts"] += 1
                        stats["input_chars"] += len(content)
                        try:
                            result = self._call_llm(client, model, title, content)
                            self._validate_summary_text(result)
                            stats["accepted"] += 1
                            stats["output_chars"] += len(result)
                            self._last_success_ts = time.monotonic()
                            return (result, model_id)
                        except Exception as e:
                            # A payment failure applies to this account, not just
                            # the current model. Recheck on the next workflow run.
                            if getattr(e, "status_code", None) == 402:
                                out_of_credit.add(provider["name"])
                                overloaded_models.clear()
                                print(f"[Summarizer] {model_id}: HTTP 402; "
                                      "skipping provider for the rest of this run")
                                errors.append(f"{model_id}: HTTP 402 (payment required)")
                                break
                            print(f"[Summarizer] {model_id} attempt "
                                  f"{attempt}/{attempts} failed: "
                                  f"{type(e).__name__}: {e}")
                            errors.append(f"{model_id} attempt {attempt}: {e}")
                            if attempt < attempts and isinstance(
                                e, InvalidSummaryError
                            ):
                                print(f"[Summarizer] invalid output; retrying "
                                      f"{model_id}")
                                continue
                            if is_gemini_pool:
                                if self._is_overload_error(e) or (
                                    cooldown_sec > 0
                                    and self._is_rate_limit_error(e)
                                ):
                                    overloaded_models.append(model)
                                break
                            if (
                                attempt < attempts
                                and self._is_transient_llm_error(e)
                            ):
                                wait_s = 20 * attempt
                                print(f"[Summarizer] transient error; retrying "
                                      f"{model_id} in {wait_s}s")
                                time.sleep(wait_s)
                                continue
                            break
                if pass_num < max_passes and overloaded_models:
                    wait_s = max(30, cooldown_sec) if cooldown_sec > 0 else 30
                    reason = (
                        "rate-limited/overloaded"
                        if cooldown_sec > 0
                        else "overloaded"
                    )
                    print(
                        f"[Summarizer] {provider['name']} {reason} on "
                        f"{', '.join(overloaded_models)}; waiting {wait_s}s "
                        f"for pass {pass_num + 1}/{max_passes}"
                    )
                    time.sleep(wait_s)
                    models_to_try = overloaded_models
                else:
                    break

        raise SummaryProvidersExhausted(
            "All LLM models failed:\n" + "\n".join(errors)
        )
