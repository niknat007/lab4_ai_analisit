"""
AI-асистент аналітика.

Ідея: усі числа рахує pandas, а LLM (Google Gemini) лише інтерпретує вже пораховане:
пише висновки, гіпотези, код для запитів. Кожну відповідь моделі ми перевіряємо
програмно: чи існують колонки й сегменти, на які вона посилається, і чи збігаються
згадані нею числа з тими, що ми їй передали.

Функції:
    auto_eda(df, name)                      — автоматичний EDA + текстова інтерпретація
    suggest_hypotheses(df, dims, metrics)   — 5–10 гіпотез, обґрунтованих фактами з даних
    ask(dfs, question)                      — питання природною мовою → видимий pandas-код → результат
    explain_anomaly(df, ...)                — розклад зміни метрики по сегментах + гіпотеза причини
    executive_summary(metrics)              — короткий текст для стейкхолдера
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
from string import Template

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# 1. LLM-обгортка
# ─────────────────────────────────────────────────────────────────────────────


class ModelUnavailable(Exception):
    """Модель не існує, недоступна для цього ключа (404) або вичерпано її денний ліміт (429 PerDay)."""


class RateLimited(Exception):
    """Перевищено хвилинний ліміт запитів (429): треба коротко зачекати."""

    def __init__(self, delay: float):
        super().__init__(f"rate limited, retry in {delay}s")
        self.delay = delay


class GeminiLLM:
    """Мінімальна обгортка над Google Gemini API: текст промпту → текст відповіді (JSON)."""

    def __init__(self, api_key: str | None = None, model: str | None = None, temperature: float = 0.2):
        from google import genai  # pip install google-genai

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError(
                "Не знайдено GEMINI_API_KEY. Створіть ключ на https://aistudio.google.com/apikey "
                "і додайте його у файл .env (див. README)."
            )
        self.client = genai.Client(api_key=key)
        self.model = model or os.getenv("GEMINI_MODEL") or self.pick_model()
        self.temperature = temperature

    def available_models(self) -> list[str]:
        """Моделі, доступні для цього ключа, які вміють generateContent."""
        names = []
        for m in self.client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                names.append(m.name.replace("models/", ""))
        return names

    def pick_model(self) -> str:
        """Обирає найновішу текстову flash-модель (швидка і з безкоштовним лімітом)."""
        cands = self.fallback_models([])
        if not cands:
            raise RuntimeError(f"Не знайдено flash-моделі. Доступні: {self.available_models()}. "
                               "Вкажіть GEMINI_MODEL у .env")
        return cands[0]

    @staticmethod
    def _version(name: str) -> float:
        nums = re.findall(r"\d+(?:\.\d+)?", name)
        return float(nums[0]) if nums else 0.0

    def fallback_models(self, exclude: list[str]) -> list[str]:
        """Запасні текстові flash-моделі: від найновішої версії до старшої, повні перед lite."""
        bad = ("image", "tts", "audio", "live", "embedding", "banana", "omni", "preview")
        cands = [n for n in self.available_models() if "flash" in n and n not in exclude
                 and not any(w in n for w in bad)]
        return sorted(cands, key=lambda n: (-self._version(n), "lite" in n, len(n)))

    def __call__(self, prompt: str) -> str:
        """Запит із повторами: перевантаження (503) → пауза й повтор; модель недоступна (404)
        або так і не відповіла → перемикання на іншу flash-модель."""
        import time

        waits = [3, 10]
        tried = []
        while True:
            reason = None
            for attempt in range(len(waits) + 1):
                try:
                    return self._call_once(prompt)
                except ModelUnavailable as e:
                    reason = ("вичерпала денний безкоштовний ліміт" if "ліміт" in str(e)
                              else "недоступна для вашого ключа")
                    break
                except RateLimited as e:
                    reason = "перевищено хвилинний ліміт"
                    if attempt < len(waits):
                        print(f"[очікування] хвилинний ліміт {self.model}, чекаю {int(e.delay) + 1} с…")
                        time.sleep(e.delay + 1)
                    continue
                except Exception as e:
                    msg = str(e)
                    if not any(code in msg for code in ("503", "UNAVAILABLE", "overloaded", "high demand")):
                        raise
                    reason = "перевантажена"
                    if attempt < len(waits):
                        print(f"[очікування] {self.model} перевантажена, повтор через {waits[attempt]} с…")
                        time.sleep(waits[attempt])
            tried.append(self.model)
            others = self.fallback_models(tried)
            if not others:
                raise RuntimeError(f"Не вдалося отримати відповідь від жодної flash-моделі ({tried}): "
                                   f"остання причина — {reason}. Спробуйте пізніше (денні ліміти "
                                   "оновлюються раз на добу).")
            print(f"[зміна моделі] {self.model} {reason}; перемикаюся на {others[0]}")
            self.model = others[0]

    def _call_once(self, prompt: str) -> str:
        config = {"response_mime_type": "application/json", "temperature": self.temperature}
        try:
            resp = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
        except Exception as e:
            msg = str(e)
            if any(code in msg for code in ("503", "UNAVAILABLE", "high demand")):
                raise
            if "404" in msg or "NOT_FOUND" in msg:
                raise ModelUnavailable(msg) from e
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = re.search(r"retryDelay'?:\s*'?(\d+(?:\.\d+)?)s", msg)
                delay = float(m.group(1)) if m else 30.0
                if "PerDay" in msg or delay > 90:
                    raise ModelUnavailable("денний безкоштовний ліміт вичерпано") from e
                raise RateLimited(delay) from e
            if "400" not in msg and "INVALID_ARGUMENT" not in msg and not isinstance(e, (TypeError, ValueError)):
                raise
            # Деякі версії SDK/моделей не приймають такий config — пробуємо без нього.
            # JSON все одно вимагаємо в самому промпті й перевіряємо при розборі.
            resp = self.client.models.generate_content(model=self.model, contents=prompt)
        return resp.text or ""


def parse_json(text: str) -> dict:
    """Дістає JSON-об'єкт із відповіді моделі (прибирає ```json ... ``` та зайвий текст)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("У відповіді моделі немає JSON-об'єкта")
        return json.loads(text[start : end + 1])


def _dicts(items) -> list[dict]:
    """Лише елементи-словники зі списку (захист від неочікуваної структури відповіді)."""
    return [x for x in (items if isinstance(items, list) else []) if isinstance(x, dict)]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Перевірка чисел (захист від галюцинацій)
# ─────────────────────────────────────────────────────────────────────────────

_NUM_RE = re.compile(r"-?\d[\d\s  ,]*(?:[.,]\d+)?")


_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?:[ T]\d{2}:\d{2}(?::\d{2})?)?\b")
_DMY_RE = re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{4}\b")


def date_tokens(text: str) -> list[float]:
    """ISO-дати з тексту як числа 'день.місяць' (2024-04-19 → 19.04), щоб модель могла їх згадувати."""
    return [float(f"{int(d)}.{m}") for _, m, d in _ISO_DATE_RE.findall(str(text))]


def extract_numbers(text: str) -> list[float]:
    """Витягує числа з тексту: '62 589', '1,234.5', '12,5%', '×1.9' → [62589, 1234.5, 12.5, 1.9].
    Повні дати (2024-04-19, 19.04.2024) пропускаються — це не метрики."""
    out = []
    text = _DMY_RE.sub(" ", _ISO_DATE_RE.sub(" ", str(text)))
    for raw in _NUM_RE.findall(text):
        s = raw.replace(" ", " ").replace(" ", " ").strip()
        if re.fullmatch(r"-?\d{1,3}([ ,]\d{3})+([.]\d+)?", s):  # роздільники тисяч
            s = s.replace(" ", "").replace(",", "")
        else:
            s = s.replace(" ", "").replace(",", ".")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def collect_numbers(obj) -> list[float]:
    """Усі числа з будь-якої структури (dict / list / str), яку ми передавали моделі."""
    nums: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            nums += collect_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            nums += collect_numbers(v)
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
        if not (isinstance(obj, float) and math.isnan(obj)):
            nums.append(float(obj))
    elif isinstance(obj, str):
        nums += extract_numbers(obj) + date_tokens(obj)
    return nums


def unverified_numbers(text: str, allowed: list[float], rel_tol: float = 0.005) -> list[float]:
    """Числа з тексту моделі, яких немає серед переданих їй (з урахуванням округлень і відсотків)."""
    pool = set()
    for a in allowed:
        a = abs(a)  # «падіння на 11.4%» = зміна −11.4: знак не порівнюємо
        pool.update({a, a * 100, a / 100, a / 1000, a / 1e6})  # 0.061 ≈ 6.1%, 62589 ≈ 62.6K
    bad = []
    for n in map(abs, extract_numbers(text)):
        if abs(n) <= 10 and float(n).is_integer():  # дрібні цілі ("5 гіпотез", "2 рази") не перевіряємо
            continue
        if not any(math.isclose(n, p, rel_tol=rel_tol, abs_tol=0.051) for p in pool):
            bad.append(n)
    return bad


# ─────────────────────────────────────────────────────────────────────────────
# 3. Промпти (v2 — робочі; v1 — перші наївні версії, лишені для порівняння, див. prompts.md)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM = (
    "Ти — досвідчений продуктовий аналітик. Відповідай українською. "
    "Використовуй ЛИШЕ числа, наведені в даних нижче; не вигадуй і не перераховуй нових чисел. "
    "Якщо даних недостатньо для висновку — прямо так і напиши. "
    "Поверни ЛИШЕ валідний JSON без пояснень поза ним."
)

PROMPTS_V2 = {
    "eda": Template(
        "$system\n\n"
        "ЗАВДАННЯ: інтерпретуй профіль датасету \"$name\" (його пораховано pandas).\n"
        "Знайди проблеми якості даних і цікаві особливості розподілів. Для кожного висновку "
        "посилайся на конкретну колонку і число з профілю.\n\n"
        "ПРОФІЛЬ (JSON):\n$profile\n\n"
        "ФОРМАТ ВІДПОВІДІ (JSON):\n"
        '{"summary": "2-3 речення про датасет загалом",\n'
        ' "quality_issues": [{"column": "<назва колонки або __table__>", "issue": "що не так",\n'
        '                     "severity": "high|medium|low", "evidence": "число з профілю"}],\n'
        ' "distribution_notes": [{"column": "...", "note": "що видно в розподілі"}],\n'
        ' "next_steps": ["що перевірити або виправити далі"]}'
    ),
    "hypotheses": Template(
        "$system\n\n"
        "ЗАВДАННЯ: на основі ФАКТІВ (пораховано pandas) запропонуй від $n_min до $n_max гіпотез, "
        "які варто перевірити продуктовій команді. Кожна гіпотеза ОБОВ'ЯЗКОВО посилається на 1–3 факти "
        "за їхніми id і містить конкретні числа з цих фактів. Не пиши загальних фраз на кшталт "
        "\"варто покращити UX\". Гіпотеза = спостереження + можлива причина + як перевірити.\n\n"
        "Контекст даних: $context\n\n"
        "ФАКТИ:\n$facts\n\n"
        "ФОРМАТ ВІДПОВІДІ (JSON):\n"
        '{"hypotheses": [{"title": "коротко, з числом", "fact_ids": ["F1"],\n'
        '                 "reasoning": "чому це може бути так", "how_to_check": "який аналіз/тест зробити",\n'
        '                 "priority": "high|medium|low"}]}'
    ),
    "nl2pandas": Template(
        "Ти — помічник аналітика, який пише pandas-код. Відповідай українською.\n\n"
        "ДОСТУПНІ ДАТАФРЕЙМИ (уже завантажені як змінні; також доступні pd і np):\n$schema\n\n"
        "ПИТАННЯ КОРИСТУВАЧА: $question\n\n"
        "ПРАВИЛА:\n"
        "- Напиши код pandas, який відповідає на питання; останній рядок має присвоїти відповідь змінній result "
        "(DataFrame, Series або число).\n"
        "- Без import, без читання/запису файлів, без мережі, без print.\n"
        "- Використовуй лише наявні колонки. Якщо для відповіді треба поєднати таблиці — роби merge за спільним ключем.\n"
        "- Якщо питання не стосується даних або в даних немає потрібних колонок/періоду — "
        "поверни can_answer=false і поясни чому в explanation, code залиш порожнім.\n"
        "- Явно вкажи припущення (наприклад, як ти трактуєш \"виручку\" чи \"листопад\").\n\n"
        "ФОРМАТ ВІДПОВІДІ (JSON):\n"
        '{"can_answer": true, "code": "result = ...", "explanation": "що робить код", "assumptions": ["..."]}'
    ),
    "anomaly": Template(
        "$system\n\n"
        "ЗАВДАННЯ: метрика \"$metric\" змінилася з $before (середнє за день, $period_before) "
        "до $after ($period_after), зміна $delta_pct%.\n"
        "Нижче — розклад зміни по сегментах (пораховано pandas). contribution_pct — яку частку загальної "
        "зміни дав сегмент. Визнач головні драйвери і сформулюй гіпотези причин. Посилайся лише на "
        "сегменти з таблиці.\n\n"
        "РОЗКЛАД ПО СЕГМЕНТАХ:\n$table\n\n"
        "ФОРМАТ ВІДПОВІДІ (JSON):\n"
        '{"headline": "одне речення: що сталося",\n'
        ' "main_drivers": [{"dimension": "...", "segment": "...", "comment": "чому це важливо"}],\n'
        ' "hypotheses": [{"cause": "можлива причина", "why": "які дані на це вказують", "how_to_check": "як перевірити"}],\n'
        ' "caveats": ["обмеження аналізу"]}'
    ),
    "summary": Template(
        "$system\n\n"
        "ЗАВДАННЯ: напиши executive summary для $audience на основі метрик нижче. "
        "Структура: що сталося → чому це важливо → що робити далі. Коротко, бізнес-мовою, без жаргону.\n\n"
        "МЕТРИКИ (JSON):\n$metrics\n\n"
        "ФОРМАТ ВІДПОВІДІ (JSON):\n"
        '{"what_happened": ["2-4 пункти з числами"], "why_it_matters": "1-2 речення",\n'
        ' "next_steps": ["2-3 конкретні дії"]}'
    ),
}

# Перші, наївні версії промптів. Залишені, щоб можна було порівняти (Assistant(prompt_version="v1")).
PROMPTS_V1 = {
    "eda": Template("Проаналізуй датасет $name і напиши висновки. Ось профіль: $profile. Відповідь у JSON."),
    "hypotheses": Template("Запропонуй $n_max гіпотез про ці дані: $facts. Контекст: $context. Відповідь у JSON з ключем hypotheses."),
    "nl2pandas": Template("Напиши pandas-код для питання: $question. Таблиці: $schema. Відповідь у JSON з ключем code."),
    "anomaly": Template("Метрика $metric змінилась з $before до $after. Чому? Дані: $table. Відповідь у JSON."),
    "summary": Template("Напиши executive summary для $audience: $metrics. Відповідь у JSON."),
}


# ─────────────────────────────────────────────────────────────────────────────
# 4. Розрахункова частина (тільки pandas, без LLM)
# ─────────────────────────────────────────────────────────────────────────────


def _clean(v):
    """Перетворює numpy/pandas-значення на прості типи для JSON."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else round(float(v), 4)
    if isinstance(v, (pd.Timestamp,)):
        return str(v)
    return v


def profile_dataframe(df: pd.DataFrame, max_categories: int = 5) -> dict:
    """Профіль датасету: розміри, типи, пропуски, статистики, викиди, правила-прапорці."""
    prof = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()) if len(df) else 0,
        "columns_profile": {},
        "rule_flags": [],
    }
    if df.empty:
        prof["rule_flags"].append("Датасет порожній — аналізувати нічого.")
        return prof

    for col in df.columns:
        s = df[col]
        c = {
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_pct": round(100 * s.isna().mean(), 2),
            "unique": int(s.nunique(dropna=True)),
        }
        # дати: або вже datetime, або колонка з назвою *_dt / *date*, що парситься
        is_dt = pd.api.types.is_datetime64_any_dtype(s)
        if not is_dt and (s.dtype == object or pd.api.types.is_string_dtype(s)) and re.search(r"(_dt$|date|time)", col, re.I):
            parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().mean() > 0.9:
                s, is_dt = parsed, True
                c["dtype"] = "datetime (parsed from text)"
        if is_dt:
            c.update(min=str(s.min()), max=str(s.max()), median=str(s.median()))
            med = s.median()
            c["pct_older_than_median_minus_90d"] = round(100 * (s < med - pd.Timedelta(days=90)).mean(), 2)
            c["pct_newer_than_median_plus_90d"] = round(100 * (s > med + pd.Timedelta(days=90)).mean(), 2)
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            d = s.describe()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            c.update(
                min=_clean(d["min"]), p25=_clean(q1), median=_clean(s.median()), p75=_clean(q3),
                max=_clean(d["max"]), mean=_clean(d["mean"]), std=_clean(d["std"]),
                outliers_iqr=int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
                negative=int((s < 0).sum()), zeros=int((s == 0).sum()),
            )
            if re.search(r"(^id$|_id$)", col, re.I):
                c["duplicated_ids"] = int(s.duplicated().sum())
        else:
            vc = s.value_counts(normalize=True, dropna=True).head(max_categories)
            c["top_values_pct"] = {str(k): round(100 * v, 2) for k, v in vc.items()}
        prof["columns_profile"][col] = c

        # прості правила — те, що варто показати, навіть якщо LLM недоступна
        if c["missing_pct"] > 0:
            prof["rule_flags"].append(f"{col}: {c['missing']} пропусків ({c['missing_pct']}%)")
        if c["unique"] <= 1:
            prof["rule_flags"].append(f"{col}: константна колонка")
        top = c.get("top_values_pct")
        if top and max(top.values()) > 95:
            prof["rule_flags"].append(f"{col}: одне значення займає {max(top.values())}% рядків")
        if c.get("pct_older_than_median_minus_90d", 0) > 1:
            prof["rule_flags"].append(f"{col}: {c['pct_older_than_median_minus_90d']}% дат раніші за медіану більш ніж на 90 днів")
        if c.get("duplicated_ids"):
            prof["rule_flags"].append(f"{col}: {c['duplicated_ids']} повторів ідентифікатора")
    if prof["duplicate_rows"]:
        prof["rule_flags"].append(f"{prof['duplicate_rows']} повних дублікатів рядків")
    return prof


def segment_facts(df: pd.DataFrame, dims: list[str], metrics: dict, min_size: int = 300, top_k: int = 25) -> list[dict]:
    """
    Порівнює кожен сегмент із загальним рівнем і повертає найбільші відхилення як «факти».
    metrics: {"назва": ("колонка", "mean"|"sum"|"median")}, наприклад {"payer_rate": ("is_payer", "mean")}.
    """
    facts = []
    for mname, (col, agg) in metrics.items():
        overall = df[col].agg(agg)
        if not overall:
            continue
        for dim in dims:
            g = df.groupby(dim, dropna=False)[col].agg([agg, "size"])
            g = g[g["size"] >= min_size]
            for seg, row in g.iterrows():
                val = row[agg]
                ratio = val / overall if overall else np.nan
                if not np.isfinite(ratio) or ratio <= 0:
                    continue
                facts.append({
                    "dimension": dim, "segment": str(seg), "metric": mname,
                    "value": round(float(val), 4), "overall": round(float(overall), 4),
                    "ratio": round(float(ratio), 2), "n": int(row["size"]),
                    "score": abs(math.log(ratio)) * math.sqrt(row["size"]),
                })
    facts.sort(key=lambda f: f["score"], reverse=True)
    out = []
    for i, f in enumerate(facts[:top_k], 1):
        f.pop("score")
        f["id"] = f"F{i}"
        f["text"] = (f"{f['dimension']}={f['segment']}: {f['metric']} = {f['value']} проти {f['overall']} "
                     f"загалом (×{f['ratio']}), n={f['n']}")
        out.append(f)
    return out


def time_facts(df: pd.DataFrame, date_col: str, start_id: int = 1, z: float = 3.0) -> list[dict]:
    """Факти про час: аномальні дні (z-score кількості подій) і розподіл по днях тижня."""
    d = pd.to_datetime(df[date_col])
    daily = d.dt.floor("D").value_counts().sort_index()
    facts, i = [], start_id
    if len(daily) >= 7:
        zs = (daily - daily.rolling(7, min_periods=3, center=True).median()) / (daily.std() or 1)
        for day, val in zs[abs(zs) > z].items():
            facts.append({"id": f"T{i}", "text": f"{day.date()}: {int(daily[day])} подій ({date_col}), "
                          f"z-score відхилення від ковзної медіани = {round(float(val), 1)}"})
            i += 1
        wd = d.dt.day_name().value_counts(normalize=True).round(3) * 100
        facts.append({"id": f"T{i}", "text": "Частка подій за днями тижня, %: "
                      + ", ".join(f"{k} {round(v, 1)}" for k, v in wd.items())})
        i += 1
        first, last = daily.iloc[:7].mean(), daily.iloc[-8:-1].mean()
        facts.append({"id": f"T{i}", "text": f"Середньо за день: перший тиждень {round(first, 1)}, "
                      f"останній повний тиждень {round(last, 1)} (×{round(last / first, 2) if first else 'n/a'})"})
    return facts


def decompose_change(df, date_col, value_col, agg, before, after, dims):
    """Розклад зміни метрики (середнє за день) між двома періодами по сегментах."""
    d = df.copy()
    d["_date"] = pd.to_datetime(d[date_col]).dt.floor("D")

    def period(p):
        lo, hi = pd.Timestamp(p[0]), pd.Timestamp(p[1])
        part = d[(d["_date"] >= lo) & (d["_date"] <= hi)]
        return part, (hi - lo).days + 1

    a, days_a = period(before)
    b, days_b = period(after)

    def metric(part, days):
        if agg == "count":
            return len(part) / days
        if agg == "sum":
            return part[value_col].sum() / days
        if agg == "nunique":
            return part[value_col].nunique() / days
        raise ValueError("agg має бути count, sum або nunique")

    total_a, total_b = metric(a, days_a), metric(b, days_b)
    delta = total_b - total_a
    rows = []
    for dim in dims:
        segs = pd.Index(a[dim].dropna().unique()).union(b[dim].dropna().unique())
        for seg in segs:
            va = metric(a[a[dim] == seg], days_a)
            vb = metric(b[b[dim] == seg], days_b)
            rows.append({
                "dimension": dim, "segment": str(seg), "before": round(va, 2), "after": round(vb, 2),
                "delta": round(vb - va, 2),
                "delta_pct": round(100 * (vb - va) / va, 1) if va else None,
                "contribution_pct": round(100 * (vb - va) / delta, 1) if delta else None,
                "share_before_pct": round(100 * va / total_a, 1) if total_a else None,
            })
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.reindex(table["delta"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return {
        "before": round(total_a, 2), "after": round(total_b, 2), "delta": round(delta, 2),
        "delta_pct": round(100 * delta / total_a, 1) if total_a else None,
        "days_before": days_a, "days_after": days_b, "table": table,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. Безпечне виконання згенерованого коду
# ─────────────────────────────────────────────────────────────────────────────

FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input",
                   "getattr", "setattr", "delattr", "exit", "quit", "os", "sys", "subprocess", "shutil",
                   "pathlib", "requests", "breakpoint", "help"}
FORBIDDEN_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "to_json", "to_feather",
                   "to_hdf", "read_csv", "read_excel", "read_sql", "read_json", "read_pickle", "read_parquet",
                   "system", "popen", "remove", "unlink", "rmtree", "eval", "query_eval"}


def check_code(code: str) -> list[str]:
    """Статична перевірка коду від LLM. Повертає список проблем (порожній = можна виконувати)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    problems = []
    assigns_result = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            problems.append("import заборонено")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"заборонене ім'я: {node.id}")
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS):
            problems.append(f"заборонений атрибут: .{node.attr}")
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "result" for t in targets):
                assigns_result = True
    if not assigns_result:
        problems.append("код не присвоює змінну result")
    return sorted(set(problems))


def run_code(code: str, dfs: dict[str, pd.DataFrame]):
    """Виконує перевірений код в окремому просторі імен; таблиці передаються копіями."""
    safe_builtins = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                     for k in ("len", "range", "min", "max", "sum", "abs", "round", "sorted", "list", "dict",
                               "set", "tuple", "zip", "enumerate", "int", "float", "str", "bool", "any", "all",
                               "map", "filter", "isinstance", "ValueError", "KeyError")}
    namespace = {"__builtins__": safe_builtins, "pd": pd, "np": np}
    namespace.update({k: v.copy(deep=False) for k, v in dfs.items()})
    exec(compile(code, "<llm_code>", "exec"), namespace)  # noqa: S102 — код пройшов check_code
    return namespace["result"]


# ─────────────────────────────────────────────────────────────────────────────
# 6. Асистент
# ─────────────────────────────────────────────────────────────────────────────


def _show(md: str):
    """Показує Markdown у Jupyter або друкує текст у консолі."""
    try:
        from IPython.display import Markdown, display
        display(Markdown(md))
    except ImportError:
        print(md)


class Assistant:
    """
    llm — будь-яка функція prompt -> str (за замовчуванням GeminiLLM()).
    prompt_version — "v2" (робочі промпти) або "v1" (наївні, для порівняння).
    """

    def __init__(self, llm=None, prompt_version: str = "v2", verbose: bool = True):
        self.llm = llm or GeminiLLM()
        self.prompts = PROMPTS_V2 if prompt_version == "v2" else PROMPTS_V1
        self.verbose = verbose
        self.log: list[dict] = []  # усі промпти й відповіді — для прозорості та prompts.md

    # ── службове ──────────────────────────────────────────────────────────
    def _ask_json(self, task: str, validate=None, retries: int = 1, **kwargs) -> dict:
        """Надсилає промпт, розбирає JSON, перевіряє його; при помилці — одна повторна спроба з поясненням."""
        prompt = self.prompts[task].safe_substitute(system=SYSTEM, **kwargs)
        errors: list[str] = []
        for attempt in range(retries + 1):
            full = prompt if not errors else (
                prompt + "\n\nТвоя попередня відповідь мала помилки:\n- " + "\n- ".join(errors)
                + "\nВиправ їх і поверни повний JSON знову."
            )
            raw = self.llm(full)
            self.log.append({"task": task, "attempt": attempt + 1, "prompt": full, "response": raw})
            try:
                data = parse_json(raw)
            except (ValueError, json.JSONDecodeError) as e:
                errors = [f"невалідний JSON ({e})"]
                continue
            if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
                data = data[0]  # модель загорнула об'єкт у список — розгортаємо
            if not isinstance(data, dict):
                errors = ["відповідь має бути JSON-об'єктом {...} з ключами з ФОРМАТУ ВІДПОВІДІ, а не списком"]
                data = {}
                continue
            try:
                errors = validate(data) if validate else []
            except (AttributeError, TypeError) as e:
                errors = [f"структура JSON не відповідає формату ({e})"]
            if not errors:
                data["_attempts"] = attempt + 1
                return data
        data = data if "data" in locals() and isinstance(data, dict) else {}
        data["_attempts"] = retries + 1
        data["_validation_errors"] = errors
        return data

    # ── 1. Автоматичний EDA ──────────────────────────────────────────────
    def auto_eda(self, df: pd.DataFrame, name: str = "dataset", show: bool = True) -> dict:
        profile = profile_dataframe(df)
        if df.empty:
            report = {"profile": profile, "summary": "Датасет порожній.", "quality_issues": [],
                      "distribution_notes": [], "next_steps": ["Перевірити джерело даних"]}
            if show:
                _show("**Датасет порожній** — LLM не викликалась.")
            return report
        cols = set(df.columns) | {"__table__"}

        def validate(d):
            errs = []
            for key in ("summary", "quality_issues", "next_steps"):
                if key not in d:
                    errs.append(f"немає ключа {key}")
            for it in _dicts(d.get("quality_issues")):
                if it.get("column") not in cols:
                    errs.append(f"колонки '{it.get('column')}' немає в датасеті")
                if it.get("severity") not in {"high", "medium", "low"}:
                    errs.append(f"severity має бути high/medium/low, а не {it.get('severity')}")
            return errs

        ans = self._ask_json("eda", validate, name=name, profile=json.dumps(profile, ensure_ascii=False, default=str))
        allowed = collect_numbers(profile)
        for it in _dicts(ans.get("quality_issues")):
            it["unverified_numbers"] = unverified_numbers(f"{it.get('issue', '')} {it.get('evidence', '')}", allowed)
        ans["summary_unverified_numbers"] = unverified_numbers(ans.get("summary", ""), allowed)
        ans["profile"] = profile
        if show:
            self.show_eda(ans, name)
        return ans

    @staticmethod
    def show_eda(rep: dict, name: str = "dataset"):
        p = rep["profile"]
        rows = []
        for col, c in p["columns_profile"].items():
            extra = c.get("top_values_pct") or {k: c[k] for k in ("min", "median", "max") if k in c}
            rows.append(f"| {col} | {c['dtype']} | {c['missing']} ({c['missing_pct']}%) | {c['unique']} | {extra} |")
        md = [f"## EDA: {name}", f"**{p['rows']:,} рядків × {p['columns']} колонок**, дублікатів: {p['duplicate_rows']}",
              "", "| Колонка | Тип | Пропуски | Унікальних | Статистики / топ-значення |", "|---|---|---|---|---|", *rows,
              "", "**Правила (pandas):** " + ("; ".join(p["rule_flags"]) or "немає"), "",
              f"### Інтерпретація LLM\n{rep.get('summary', '')}"]
        if rep.get("summary_unverified_numbers"):
            md.append(f"[увага] числа без підтвердження в профілі: {rep['summary_unverified_numbers']}")
        md.append("\n**Проблеми якості даних:**")
        for it in _dicts(rep.get("quality_issues")):
            mark = "[підтверджено]" if not it.get("unverified_numbers") else f"[увага: неперевірені числа {it['unverified_numbers']}]"
            md.append(f"- **[{it.get('severity')}] {it.get('column')}** — {it.get('issue')} "
                      f"(доказ: {it.get('evidence')}) {mark}")
        for it in _dicts(rep.get("distribution_notes")):
            md.append(f"- **{it.get('column')}**: {it.get('note')}")
        md.append("\n**Наступні кроки:**\n" + "\n".join(f"- {s}" for s in rep.get("next_steps", [])))
        if rep.get("_validation_errors"):
            md.append(f"\n**Відповідь моделі не пройшла перевірку:** {rep['_validation_errors']}")
        _show("\n".join(md))

    # ── 2. Генерація гіпотез ─────────────────────────────────────────────
    def suggest_hypotheses(self, df: pd.DataFrame, dims: list[str], metrics: dict, date_col: str | None = None,
                           context: str = "", n_min: int = 5, n_max: int = 8, min_size: int = 300,
                           show: bool = True) -> dict:
        facts = segment_facts(df, dims, metrics, min_size=min_size)
        if date_col:
            facts += time_facts(df, date_col)
        if not facts:
            if show:
                _show("Недостатньо даних для фактів (замало рядків у сегментах).")
            return {"facts": [], "hypotheses": []}
        by_id = {f["id"]: f for f in facts}

        def validate(d):
            hs = d.get("hypotheses")
            if not isinstance(hs, list):
                return ["немає списку hypotheses"]
            errs = []
            if not (n_min <= len(hs) <= n_max + 2):
                errs.append(f"потрібно {n_min}–{n_max} гіпотез, а не {len(hs)}")
            for h in hs:
                ids = h.get("fact_ids") or []
                if not ids:
                    errs.append(f"гіпотеза '{h.get('title')}' не посилається на факти")
                bad = [i for i in ids if i not in by_id]
                if bad:
                    errs.append(f"неіснуючі fact_ids {bad} у '{h.get('title')}'")
            return errs

        ans = self._ask_json("hypotheses", validate, n_min=n_min, n_max=n_max, context=context or "—",
                             facts="\n".join(f"{f['id']}: {f['text']}" for f in facts))
        for h in _dicts(ans.get("hypotheses")):
            cited = [by_id[i] for i in h.get("fact_ids", []) if i in by_id]
            h["facts"] = [f["text"] for f in cited]
            h["unverified_numbers"] = unverified_numbers(f"{h.get('title', '')} {h.get('reasoning', '')}",
                                                         collect_numbers(cited))
            h["grounded"] = bool(cited)
        ans["facts"] = facts
        if show:
            self.show_hypotheses(ans)
        return ans

    @staticmethod
    def show_hypotheses(ans: dict):
        md = ["## Гіпотези"]
        for i, h in enumerate(_dicts(ans.get("hypotheses")), 1):
            check = "числа підтверджено" if not h.get("unverified_numbers") else \
                f"увага, неперевірені числа: {h['unverified_numbers']}"
            if not h.get("grounded"):
                check = "немає підтверджених фактів"
            md += [f"**{i}. {h.get('title')}** · пріоритет: {h.get('priority')} · {check}",
                   f"- Факти: {'; '.join(h.get('facts', []))}",
                   f"- Чому: {h.get('reasoning')}",
                   f"- Як перевірити: {h.get('how_to_check')}", ""]
        raw = [h for h in (ans.get("hypotheses") or []) if not isinstance(h, dict)]
        if raw:
            md.append("**Сирі гіпотези без структури (неможливо перевірити факти й числа):**")
            md += [f"- {h}" for h in raw]
        if ans.get("_validation_errors"):
            md.append(f"\n**Відповідь не пройшла перевірку:** {ans['_validation_errors']}")
        _show("\n".join(md))

    # ── 3. Natural Language → Pandas ─────────────────────────────────────
    @staticmethod
    def describe_dfs(dfs: dict[str, pd.DataFrame], sample_rows: int = 3) -> str:
        parts = []
        for name, df in dfs.items():
            cols = ", ".join(f"{c} ({t})" for c, t in df.dtypes.astype(str).items())
            parts.append(f"• {name}: {len(df):,} рядків; колонки: {cols}\n  приклад:\n"
                         + df.head(sample_rows).to_string(max_colwidth=30))
        return "\n".join(parts)

    def ask(self, dfs: dict[str, pd.DataFrame], question: str, show: bool = True, retries: int = 1) -> dict:
        schema = self.describe_dfs(dfs)
        out = {"question": question, "code": "", "result": None, "error": None, "failed_attempts": []}
        feedback = ""
        for attempt in range(retries + 1):
            ans = self._ask_json("nl2pandas", None, retries=0, schema=schema, question=question + feedback)
            out.update(explanation=ans.get("explanation", ""), assumptions=ans.get("assumptions", []),
                       can_answer=ans.get("can_answer", True), code=ans.get("code", "") or "", attempts=attempt + 1)
            if not out["can_answer"] or not out["code"].strip():
                out["can_answer"] = False
                break
            problems = check_code(out["code"])
            if problems:
                out["error"] = "Код відхилено перевіркою безпеки: " + "; ".join(problems)
            else:
                try:
                    out["result"] = run_code(out["code"], dfs)
                    out["error"] = None
                    break
                except Exception as e:  # помилка виконання → даємо моделі шанс виправити
                    out["error"] = f"{type(e).__name__}: {e}"
            out["failed_attempts"].append({"code": out["code"], "error": out["error"]})
            feedback = f"\n\n(Попередній код:\n{out['code']}\nдав помилку: {out['error']}. Виправ код.)"
        if show:
            self.show_answer(out)
        return out

    @staticmethod
    def show_answer(out: dict):
        md = [f"### Питання: {out['question']}"]
        if not out.get("can_answer", True):
            md.append(f"**Неможливо відповісти:** {out.get('explanation')}")
            _show("\n".join(md))
            return
        for fa in out.get("failed_attempts", []):
            md.append(f"Спроба відхилена ({fa['error']}), модель виправила код.")
        md += ["**Згенерований код (перевірте логіку):**", f"```python\n{out['code']}\n```",
               f"**Пояснення:** {out.get('explanation')}"]
        if out.get("assumptions"):
            md.append("**Припущення:** " + "; ".join(out["assumptions"]))
        if out.get("error"):
            md.append(f"**Помилка:** {out['error']}")
        _show("\n".join(md))
        if out.get("result") is not None:
            try:
                from IPython.display import display
                display(out["result"])
            except ImportError:
                print(out["result"])

    # ── 4. Пояснення аномалій ────────────────────────────────────────────
    def explain_anomaly(self, df: pd.DataFrame, date_col: str, metric_name: str, before: tuple, after: tuple,
                        dims: list[str], value_col: str | None = None, agg: str = "count", top_n: int = 12,
                        show: bool = True) -> dict:
        dec = decompose_change(df, date_col, value_col, agg, before, after, dims)
        table = dec["table"]
        if table.empty or dec["delta"] == 0:
            if show:
                _show("Зміни між періодами немає або дані порожні — пояснювати нічого.")
            return {"decomposition": dec}
        top = table.head(top_n)
        known = set(zip(top["dimension"], top["segment"]))

        def validate(d):
            errs = []
            for key in ("headline", "main_drivers", "hypotheses"):
                if key not in d:
                    errs.append(f"немає ключа {key}")
            for m in _dicts(d.get("main_drivers")):
                if (m.get("dimension"), str(m.get("segment"))) not in known:
                    errs.append(f"сегмента {m.get('dimension')}={m.get('segment')} немає в таблиці")
            return errs

        ans = self._ask_json("anomaly", validate, metric=metric_name, before=dec["before"], after=dec["after"],
                             delta_pct=dec["delta_pct"], period_before=f"{before[0]}…{before[1]}",
                             period_after=f"{after[0]}…{after[1]}", table=top.to_string(index=False))
        # числа драйверів беремо з нашої таблиці, а не з тексту моделі
        for m in _dicts(ans.get("main_drivers")):
            row = top[(top["dimension"] == m.get("dimension")) & (top["segment"] == str(m.get("segment")))]
            if len(row):
                m.update({k: _clean(row.iloc[0][k]) for k in ("before", "after", "delta", "contribution_pct")})
        allowed = collect_numbers(top.to_dict("records")) + collect_numbers(
            {k: v for k, v in dec.items() if k != "table"})
        ans["headline_unverified_numbers"] = unverified_numbers(ans.get("headline", ""), allowed)
        ans["decomposition"] = dec
        if show:
            self.show_anomaly(ans, metric_name)
        return ans

    @staticmethod
    def show_anomaly(ans: dict, metric_name: str):
        dec = ans["decomposition"]
        md = [f"## Аномалія: {metric_name}",
              f"Середнє за день: **{dec['before']} → {dec['after']}** ({dec['delta_pct']}%)", "",
              f"**{ans.get('headline', '')}**"]
        if ans.get("headline_unverified_numbers"):
            md.append(f"[увага] неперевірені числа в заголовку: {ans['headline_unverified_numbers']}")
        md.append("\n**Головні драйвери (числа — з розрахунку pandas):**")
        for m in _dicts(ans.get("main_drivers")):
            md.append(f"- {m.get('dimension')} = **{m.get('segment')}**: {m.get('before')} → {m.get('after')} "
                      f"(внесок {m.get('contribution_pct')}% зміни) — {m.get('comment')}")
        md.append("\n**Гіпотези причин:**")
        for h in _dicts(ans.get("hypotheses")):
            md.append(f"- **{h.get('cause')}** — {h.get('why')} *Перевірка:* {h.get('how_to_check')}")
        if ans.get("caveats"):
            md.append("\n**Обмеження:** " + "; ".join(ans["caveats"]))
        if ans.get("_validation_errors"):
            md.append(f"\n**Відповідь не пройшла перевірку:** {ans['_validation_errors']}")
        _show("\n".join(md))
        try:
            from IPython.display import display
            display(dec["table"].head(12))
        except ImportError:
            print(dec["table"].head(12).to_string())

    # ── 5. Executive summary ─────────────────────────────────────────────
    def executive_summary(self, metrics: dict, audience: str = "CEO", show: bool = True) -> dict:
        allowed = collect_numbers(metrics)

        def validate(d):
            return [f"немає ключа {k}" for k in ("what_happened", "why_it_matters", "next_steps") if k not in d]

        ans = self._ask_json("summary", validate, audience=audience,
                             metrics=json.dumps(metrics, ensure_ascii=False, default=str))
        ans["unverified_numbers"] = unverified_numbers(" ".join(map(str, ans.get("what_happened") or [])), allowed)
        if show:
            md = [f"## Executive summary для {audience}", "**Що сталося:**",
                  *[f"- {x}" for x in ans.get("what_happened", [])],
                  f"\n**Чому це важливо:** {ans.get('why_it_matters', '')}", "\n**Що робити далі:**",
                  *[f"- {x}" for x in ans.get("next_steps", [])]]
            md.append("\nПеревірка: усі числа є у вхідних метриках" if not ans["unverified_numbers"]
                      else f"\n[увага] Числа, яких немає у вхідних метриках: {ans['unverified_numbers']}")
            _show("\n".join(md))
        return ans


# ─────────────────────────────────────────────────────────────────────────────
# 7. Підготовка даних мобільного застосунку (датасет із лабораторної №3)
# ─────────────────────────────────────────────────────────────────────────────


def load_app_data(data_dir: str = "data") -> dict[str, pd.DataFrame]:
    """Читає CSV. country_code читаємо без перетворення 'NA' на пропуск (NA = Намібія)."""
    p = lambda f: os.path.join(data_dir, f)  # noqa: E731
    reg = pd.read_csv(p("registrations.csv"), parse_dates=["reg_dt"], keep_default_na=False,
                      na_values={"age": [""], "country_code": [""]})
    pay = pd.read_csv(p("payments.csv"), parse_dates=["pay_dt"])
    ses = pd.read_csv(p("sessions.csv"), parse_dates=["session_start_dt"])
    countries = pd.read_csv(p("country_info_dict.csv"), keep_default_na=False)
    features = pd.read_csv(p("feature_type_dict.csv"))
    return {"registrations": reg, "payments": pay, "sessions": ses, "countries": countries, "features": features}


def build_users(data: dict, min_reg_date: str = "2024-04-05") -> pd.DataFrame:
    """Одна строка = один користувач: атрибути + виручка + активність."""
    reg = data["registrations"].merge(data["countries"], on="country_code", how="left")
    reg = reg[reg["reg_dt"] >= min_reg_date].copy()
    reg["age_group"] = pd.cut(reg["age"], [17, 24, 34, 44, 54, 120], labels=["18-24", "25-34", "35-44", "45-54", "55+"])
    reg["reg_date"] = reg["reg_dt"].dt.floor("D")
    pay = data["payments"].groupby("user_id").agg(revenue=("amount_usd", "sum"), n_payments=("amount_usd", "size"))
    ses = data["sessions"].groupby("user_id").agg(n_sessions=("duration", "size"), total_minutes=("duration", "sum"))
    ses["total_minutes"] = (ses["total_minutes"] / 60).round(1)
    users = reg.merge(pay, on="user_id", how="left").merge(ses, on="user_id", how="left")
    users[["revenue", "n_payments", "n_sessions", "total_minutes"]] = users[
        ["revenue", "n_payments", "n_sessions", "total_minutes"]].fillna(0)
    users["is_payer"] = (users["n_payments"] > 0).astype(int)
    # топ-10 країн, решта → Other (щоб сегменти не були дрібними)
    top = users["country_name"].value_counts().head(10).index
    users["country_group"] = users["country_name"].where(users["country_name"].isin(top), "Other")
    return users


def build_payments_enriched(data: dict) -> pd.DataFrame:
    """Платежі + атрибути користувача + назва типу підписки (для пояснення аномалій виручки)."""
    reg = data["registrations"].merge(data["countries"], on="country_code", how="left")
    top = reg["country_name"].value_counts().head(10).index
    reg["country_group"] = reg["country_name"].where(reg["country_name"].isin(top), "Other")
    pay = data["payments"].merge(reg[["user_id", "app", "country_group", "gender"]], on="user_id", how="left")
    pay = pay.merge(data["features"], on="feature_type_id", how="left")
    return pay
