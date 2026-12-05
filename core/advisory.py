"""Non-binding XGBoost probability and RSS headline sentiment."""

from dataclasses import dataclass
from urllib.parse import quote_plus

import feedparser
import numpy as np
import pandas as pd
import pandas_ta_classic as ta
import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from core.gates import normalize_ohlcv


CAUTION_TERMS = ("earnings", "resign", "fda", "sebi", "block deal")


@dataclass(frozen=True)
class AdvisoryResult:
    pullback_probability: float
    probability_source: str
    sentiment_polarity: float | None
    headlines: tuple[str, ...]
    caution_flags: tuple[str, ...]
    news_warning: str | None = None


def _features(history: pd.DataFrame) -> pd.DataFrame:
    close = history["close"]
    sma50 = ta.sma(close, length=50)
    atr14 = ta.atr(history["high"], history["low"], close, length=14)
    rsi14 = ta.rsi(close, length=14)
    volume_average = history["volume"].rolling(20).mean()
    day_range = (history["high"] - history["low"]).replace(0, np.nan)
    return pd.DataFrame(
        {
            "close_to_sma50": close / sma50 - 1,
            "return_20": close.pct_change(20),
            "volume_ratio": history["volume"] / volume_average,
            "close_location": (close - history["low"]) / day_range,
            "atr_percent": atr14 / close,
            "rsi14": rsi14,
        },
        index=history.index,
    )


def pullback_probability(history: pd.DataFrame) -> tuple[float, str]:
    """Train a small deterministic classifier on matured forward outcomes."""
    data = normalize_ohlcv(history)
    features = _features(data).replace([np.inf, -np.inf], np.nan)
    future_return = data["close"].shift(-5) / data["close"] - 1
    future_low = pd.concat([data["low"].shift(-offset) for offset in range(1, 6)], axis=1).min(axis=1)
    adverse_move = future_low / data["close"] - 1
    labels = ((future_return >= 0.03) & (adverse_move >= -0.04)).astype("int8")

    training = features.iloc[:-5].join(labels.rename("label")).dropna()
    current = features.iloc[[-1]].dropna()
    if current.empty:
        raise ValueError("Not enough recent history to score the current pullback.")
    if len(training) < 100 or training["label"].nunique() < 2:
        baseline = float(training["label"].mean()) if not training.empty else 0.5
        return round(baseline * 100, 1), "historical base rate (insufficient ML sample)"

    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )
    model.fit(training.drop(columns="label"), training["label"])
    positive_class = list(model.classes_).index(1)
    probability = float(model.predict_proba(current)[0, positive_class])
    return round(probability * 100, 1), "XGBoost"


def news_advisory(symbol: str, *, timeout: float = 10.0) -> tuple[float | None, tuple[str, ...], tuple[str, ...], str | None]:
    query = quote_plus(f"{symbol} NSE stock")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        response = requests.get(url, timeout=timeout, headers={"User-Agent": "SwingEngine/1.0"})
        response.raise_for_status()
    except requests.RequestException as exc:
        return None, (), (), f"News feed unavailable: {exc}"

    parsed = feedparser.parse(response.content)
    if parsed.bozo and not parsed.entries:
        return None, (), (), f"News feed could not be parsed: {parsed.bozo_exception}"

    headlines = tuple(str(entry.get("title", "")).strip() for entry in parsed.entries[:10] if entry.get("title"))
    if not headlines:
        return None, (), (), None
    analyzer = SentimentIntensityAnalyzer()
    polarity = sum(analyzer.polarity_scores(title)["compound"] for title in headlines) / len(headlines)
    normalized = "\n".join(headlines).casefold()
    cautions = tuple(term for term in CAUTION_TERMS if term in normalized)
    return round(polarity, 3), headlines, cautions, None


def build_advisory(history: pd.DataFrame, symbol: str, *, include_news: bool = True) -> AdvisoryResult:
    probability, source = pullback_probability(history)
    if not include_news:
        return AdvisoryResult(probability, source, None, (), ())
    polarity, headlines, flags, warning = news_advisory(symbol)
    return AdvisoryResult(probability, source, polarity, headlines, flags, warning)
