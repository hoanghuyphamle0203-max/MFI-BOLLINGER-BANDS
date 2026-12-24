import io
import itertools
import os
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf
import streamlit as st

# =============================================================================
# PAGE CONFIGURATION & STYLING
# =============================================================================
st.set_page_config(
    page_title="Tối ưu Danh mục BB + MFI | Minimum Variance",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-box {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(59, 130, 246, 0.10));
        border: 1px solid rgba(16, 185, 129, 0.25);
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        opacity: 0.85;
        margin-bottom: 0;
    }
    .badge-ok {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .badge-warn {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        font-weight: 600;
        font-size: 0.82rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.16);
        padding: 0.85rem 1rem;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# DATA STRUCTURES & DEFAULT CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class BB_MFI_Config:
    mfi_period: int = 14
    bb_period: int = 20
    bb_std: float = 2.0
    mfi_min: float = 20.0
    mfi_max: float = 80.0
    bb_pct_b_min: float = 0.20
    weight_mfi: float = 0.50
    top_n: int = 5
    max_weight: float = 0.30
    lookback: int = 63


DEFAULT_CSV_CANDIDATES = [
    "HOSE_2020_2023.csv",
    os.path.join("data", "HOSE_2020_2023.csv"),
]


# =============================================================================
# DATA LOADING & VALIDATION
# =============================================================================
def find_local_default_csv() -> Optional[str]:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for rel_path in DEFAULT_CSV_CANDIDATES:
        full_path = os.path.join(base_dir, rel_path)
        if os.path.exists(full_path):
            return full_path
        if os.path.exists(rel_path):
            return rel_path
    return None


def make_demo_data() -> pd.DataFrame:
    """Tạo dữ liệu giả lập (có Volume) dùng cho kiểm thử kỹ thuật."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2017-01-02", "2023-12-29")
    tickers = [f"DEMO{i:02d}" for i in range(1, 16)]
    market = rng.normal(0.00025, 0.009, len(dates))
    frames = []
    for j, ticker in enumerate(tickers):
        phase = np.sin(np.arange(len(dates)) / 65 + j) * 0.0012
        r = market + phase + rng.normal(0.0002, 0.009 + j * 0.0004, len(dates))
        close = (15 + j) * np.exp(np.cumsum(r))
        op = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, len(dates)))
        vol = rng.integers(100_000, 2_500_000, size=len(dates))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "Open": op,
                    "Close": close,
                    "Volume": vol,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def prepare_data(
    raw: pd.DataFrame, date_format: str = "%m/%d/%Y", adjusted: bool = True
) -> pd.DataFrame:
    """Chuẩn hóa và kiểm tra nghiêm ngặt dữ liệu CSV đầu vào."""
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower()

    op_col, cl_col = ("adj_open", "adj_close") if adjusted else ("open", "close")
    required = ["date", "ticker", op_col, cl_col]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"Thiếu cột bắt buộc trong CSV: {sorted(missing)}. "
            f"Các cột hiện có: {sorted([c for c in df.columns if not c.startswith('unnamed')])}"
        )

    selected_cols = list(required)
    if "volume" in df.columns:
        selected_cols.append("volume")

    df = df[selected_cols].rename(
        columns={op_col: "Open", cl_col: "Close", "volume": "Volume"}
    )

    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="raise")
        if (~np.isfinite(df["Volume"]) | (df["Volume"] < 0)).any():
            raise ValueError("Cột Volume có giá trị thiếu, vô cực hoặc âm.")

    if date_format == "auto":
        df["date"] = pd.to_datetime(df["date"], errors="raise")
    else:
        df["date"] = pd.to_datetime(df["date"], format=date_format, errors="raise")

    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_localize(None)

    if df["date"].isna().any() or df["ticker"].isna().any():
        raise ValueError("Có dòng bị thiếu ngày (date) hoặc mã cổ phiếu (ticker).")

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    if df["ticker"].eq("").any():
        raise ValueError("Có mã cổ phiếu (ticker) rỗng.")

    for col in ["Open", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (~np.isfinite(df[col]) | (df[col] <= 0)).any():
            raise ValueError(f"Giá {col} có giá trị thiếu, âm hoặc bằng 0.")

    if df.duplicated(["date", "ticker"]).any():
        raise ValueError("Phát hiện bản ghi trùng lặp (date, ticker); cần kiểm tra dữ liệu nguồn.")

    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def parse_membership_csv(raw_bytes: bytes) -> Dict[pd.Timestamp, set]:
    raw_members = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
    raw_members.columns = raw_members.columns.str.strip().str.lower()
    if not {"date", "ticker"}.issubset(raw_members.columns):
        raise ValueError("File lịch sử thành viên cần có 2 cột: date và ticker.")
    raw_members["date"] = pd.to_datetime(raw_members["date"], errors="raise")
    raw_members["ticker"] = raw_members["ticker"].astype(str).str.strip().str.upper()
    return {day: set(g["ticker"]) for day, g in raw_members.groupby("date")}


@st.cache_data(show_spinner=False)
def load_and_pivot_data(
    source_mode: str,
    file_bytes: Optional[bytes],
    local_path: Optional[str],
    date_format: str,
    use_adjusted: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    """Đọc dữ liệu và chuyển đổi sang bảng ma trận (dates x tickers)."""
    if source_mode == "demo":
        data = make_demo_data()
    elif source_mode == "upload":
        if file_bytes is None:
            raise ValueError("Chưa có file CSV được tải lên.")
        raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", low_memory=False)
        data = prepare_data(raw, date_format=date_format, adjusted=use_adjusted)
    elif source_mode == "local":
        if not local_path or not os.path.exists(local_path):
            raise ValueError("Không tìm thấy file CSV mặc định trong thư mục dự án.")
        raw = pd.read_csv(local_path, encoding="utf-8-sig", low_memory=False)
        data = prepare_data(raw, date_format=date_format, adjusted=use_adjusted)
    else:
        raise ValueError(f"Chế độ nguồn dữ liệu không hợp lệ: {source_mode}")

    closes = data.pivot(index="date", columns="ticker", values="Close").sort_index()
    opens = data.pivot(index="date", columns="ticker", values="Open").reindex_like(closes)
    volumes = (
        data.pivot(index="date", columns="ticker", values="Volume").reindex_like(closes)
        if "Volume" in data.columns
        else None
    )
    returns = closes.pct_change(fill_method=None)
    return data, closes, opens, volumes, returns


# =============================================================================
# TECHNICAL INDICATORS: BOLLINGER BANDS (%B) & MFI
# =============================================================================
def calculate_mfi(
    df_closes: pd.DataFrame, df_volumes: Optional[pd.DataFrame], period: int = 14
) -> pd.DataFrame:
    """
    Tính chỉ báo Money Flow Index (MFI) theo đúng quy ước của notebook:
    - Dùng Close làm Typical Price đại diện.
    - Nếu dữ liệu không có Volume, sử dụng Volume = 1.0 để tránh lỗi.
    """
    tp = df_closes
    vol = (
        df_volumes
        if df_volumes is not None
        else pd.DataFrame(1.0, index=df_closes.index, columns=df_closes.columns)
    )
    raw_money_flow = tp * vol

    delta_tp = tp.diff()
    pos_flow = raw_money_flow.where(delta_tp > 0, 0.0)
    neg_flow = raw_money_flow.where(delta_tp < 0, 0.0)

    pos_mf = pos_flow.rolling(window=period, min_periods=period).sum()
    neg_mf = neg_flow.rolling(window=period, min_periods=period).sum()

    mfr = pos_mf / neg_mf.replace(0, np.nan)
    mfi = 100.0 - (100.0 / (1.0 + mfr))
    return mfi.fillna(50.0)


def calculate_bb_pct_b(
    df_closes: pd.DataFrame, period: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """Tính Bollinger Bands %B = (Close - Lower) / (Upper - Lower)."""
    ma = df_closes.rolling(window=period, min_periods=period).mean()
    std = df_closes.rolling(window=period, min_periods=period).std()
    upper_band = ma + num_std * std
    lower_band = ma - num_std * std
    pct_b = (df_closes - lower_band) / (upper_band - lower_band).replace(0, np.nan)
    return pct_b.fillna(0.5)


# =============================================================================
# STOCK SELECTION & MINIMUM VARIANCE OPTIMIZATION
# =============================================================================
def allowed_at(
    day: pd.Timestamp,
    all_tickers: pd.Index,
    membership: Optional[Dict[pd.Timestamp, set]],
) -> set:
    if membership is None:
        return set(all_tickers)
    known = [d for d in membership if d <= day]
    return membership[max(known)] if known else set()


def select_stocks_bb_mfi(
    day: pd.Timestamp,
    cfg: BB_MFI_Config,
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    mfi_panel: pd.DataFrame,
    pct_b_panel: pd.DataFrame,
    membership: Optional[Dict[pd.Timestamp, set]] = None,
) -> pd.DataFrame:
    """
    Sàng lọc và chấm điểm cổ phiếu tại ngày tín hiệu (day):
    1. MFI nằm trong [mfi_min, mfi_max]
    2. Bollinger Bands %B > bb_pct_b_min (mặc định 0.2)
    3. Có đủ lịch sử lợi suất (lookback phiên) cho ma trận hiệp phương sai
    4. Xếp hạng percentile rank tương đối & chọn tối đa top_n mã
    """
    mfi_val = mfi_panel.loc[day]
    pct_b_val = pct_b_panel.loc[day]
    frame = pd.DataFrame(
        {"mfi": mfi_val, "pct_b": pct_b_val, "close": closes.loc[day]}
    )

    allowed = allowed_at(day, closes.columns, membership)
    frame = frame.loc[frame.index.isin(allowed)]

    past = returns.loc[:day].tail(cfg.lookback)
    enough = (
        past.notna().all()
        if len(past) == cfg.lookback
        else pd.Series(False, index=closes.columns)
    )

    frame = frame.loc[
        frame["mfi"].between(cfg.mfi_min, cfg.mfi_max)
        & frame["pct_b"].gt(cfg.bb_pct_b_min)
        & frame["close"].notna()
        & enough.reindex(frame.index, fill_value=False)
    ].copy()

    if frame.empty:
        return pd.DataFrame(
            columns=["ticker", "close", "mfi", "pct_b", "rank_mfi", "rank_bb", "score"]
        )

    frame["rank_mfi"] = frame["mfi"].rank(pct=True)
    frame["rank_bb"] = frame["pct_b"].rank(pct=True)
    frame["score"] = (
        cfg.weight_mfi * frame["rank_mfi"] + (1.0 - cfg.weight_mfi) * frame["rank_bb"]
    )

    frame = frame.rename_axis("ticker").reset_index()
    return frame.sort_values(["score", "ticker"], ascending=[False, True]).head(cfg.top_n)


def optimize_weights(
    day: pd.Timestamp,
    selected: pd.DataFrame,
    cfg: BB_MFI_Config,
    returns: pd.DataFrame,
    method: str = "min_variance",
) -> pd.Series:
    """
    Tối ưu tỷ trọng danh mục:
    - min_variance: tối thiểu hóa w^T Σ w bằng SLSQP với Σ ước lượng Ledoit-Wolf shrinkage.
    - equal: phân bổ đều với cùng ràng buộc trần tỷ trọng max_weight.
    """
    names = selected["ticker"].tolist()
    if not 0 < cfg.max_weight <= 1:
        raise ValueError("max_weight phải nằm trong khoảng (0, 1].")
    if not names:
        return pd.Series(dtype=float)

    n = len(names)
    invested = min(1.0, n * cfg.max_weight)
    initial = np.full(n, invested / n, dtype=float)

    if method == "equal" or n == 1:
        return pd.Series(initial, index=names)
    if method != "min_variance":
        raise ValueError(f"Phương pháp phân bổ không được hỗ trợ: {method}")

    r = returns.loc[:day, names].tail(cfg.lookback)
    if len(r) != cfg.lookback or r.isna().any().any():
        raise ValueError("Thiếu dữ liệu lợi suất để ước lượng ma trận hiệp phương sai.")

    cov = LedoitWolf().fit(r.to_numpy()).covariance_
    scale = max(float(np.trace(cov) / n), 1e-12)
    cov_scaled = cov / scale

    if np.isclose(invested, n * cfg.max_weight):
        return pd.Series(initial, index=names)

    sol = minimize(
        lambda w: float(w @ cov_scaled @ w),
        initial,
        jac=lambda w: 2.0 * (cov_scaled @ w),
        method="SLSQP",
        bounds=[(0.0, float(cfg.max_weight))] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: float(w.sum() - invested),
                "jac": lambda w: np.ones(n),
            }
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )

    if not sol.success or not np.isfinite(sol.x).all():
        raise RuntimeError(f"Tối ưu Minimum Variance thất bại tại {day.date()}: {sol.message}")

    w = sol.x
    if (
        abs(w.sum() - invested) > 1e-7
        or (w < -1e-8).any()
        or (w > cfg.max_weight + 1e-7).any()
    ):
        raise RuntimeError(f"Nghiệm tỷ trọng tại {day.date()} vi phạm ràng buộc.")

    w = np.clip(w, 0.0, float(cfg.max_weight))
    if w.sum() > 0:
        w = w * (invested / w.sum())
    return pd.Series(w, index=names)


# =============================================================================
# BACKTEST ENGINE & PERFORMANCE METRICS
# =============================================================================
def build_rebalance_schedule(dates: pd.DatetimeIndex) -> Dict[pd.Timestamp, pd.Timestamp]:
    """Lịch tái cân bằng: T = phiên cuối tháng, T+1 = phiên đầu tháng kế tiếp."""
    month_end = dates.to_series().groupby(dates.to_period("M")).last()
    schedule: Dict[pd.Timestamp, pd.Timestamp] = {}
    for t in month_end:
        loc = dates.get_loc(t)
        if loc + 1 < len(dates):
            schedule[dates[loc + 1]] = t
    return schedule


def run_backtest(
    cfg: BB_MFI_Config,
    start: pd.Timestamp,
    end: pd.Timestamp,
    closes: pd.DataFrame,
    opens: pd.DataFrame,
    volumes: Optional[pd.DataFrame],
    returns: pd.DataFrame,
    mfi_panel: pd.DataFrame,
    pct_b_panel: pd.DataFrame,
    schedule: Dict[pd.Timestamp, pd.Timestamp],
    initial_cash: float,
    cost_rate: float,
    method: str = "min_variance",
    membership: Optional[Dict[pd.Timestamp, set]] = None,
    keep_details: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Backtest danh mục tái cân bằng hằng tháng:
    - Tín hiệu tại T (Close), khớp lệnh tại T+1 (Open).
    - Nếu mã đang nắm giữ có volume = 0 tại T+1, hoãn kỳ tái cân bằng.
    - Nếu mã mới thiếu Open hoặc volume = 0 tại T+1, giữ phần vốn đó bằng tiền mặt.
    - Tính tài khoản ròng sau phí bằng phương pháp brentq để đảm bảo tiền mặt >= 0.
    """
    if not 0.0 <= cost_rate < 1.0:
        raise ValueError("Phí giao dịch (cost_rate) phải nằm trong [0, 1).")

    dates = closes.index
    period = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    if not len(period):
        raise ValueError("Giai đoạn backtest rỗng.")

    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    daily: List[dict] = []
    rebals: List[dict] = []
    trades: List[dict] = []

    for day in period:
        day_cost = 0.0
        blocked = (
            day in schedule
            and volumes is not None
            and len(holdings) > 0
            and volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any()
        )

        if day in schedule and not blocked:
            signal_day = schedule[day]
            selected = select_stocks_bb_mfi(
                signal_day, cfg, closes, returns, mfi_panel, pct_b_panel, membership
            )
            weights = optimize_weights(signal_day, selected, cfg, returns, method=method)

            op = opens.loc[day]
            if op.reindex(holdings.index).isna().any():
                raise ValueError(
                    f"Thiếu giá Open của mã đang nắm giữ vào ngày {day.date()}; vui lòng kiểm tra dữ liệu."
                )

            unavailable = op.reindex(weights.index).isna()
            if volumes is not None:
                unavailable |= volumes.loc[day].reindex(weights.index).fillna(0).le(0)

            missing_buy = weights.index[unavailable]
            if len(missing_buy):
                weights.loc[missing_buy] = 0.0

            all_names = holdings.index.union(weights.index)
            old_value = holdings.reindex(all_names, fill_value=0.0) * op.reindex(all_names).fillna(0.0)
            w = weights.reindex(all_names, fill_value=0.0)
            before = cash + float(old_value.sum())
            if before <= 0:
                raise RuntimeError(f"Tổng tài sản (Equity) không dương tại ngày {day.date()}.")

            if cost_rate > 0:
                def balance(net: float) -> float:
                    return net + cost_rate * float((net * w - old_value).abs().sum()) - before

                if abs(balance(before)) < 1e-12:
                    net = before
                else:
                    net = float(brentq(balance, 0.0, before))
            else:
                net = before

            target = net * w
            trade_values = target - old_value
            day_cost = cost_rate * float(trade_values.abs().sum())
            cash = before - day_cost - float(target.sum())
            if cash < -1e-5:
                raise RuntimeError(f"Phát hiện tiền mặt âm tại ngày {day.date()}: {cash:.6f}")
            cash = max(float(cash), 0.0)

            active = target[target > 1e-9]
            holdings = active / op.reindex(active.index)
            turnover = float(trade_values.abs().sum()) / before

            if keep_details:
                scores = (
                    selected.set_index("ticker")["score"]
                    if not selected.empty
                    else pd.Series(dtype=float)
                )
                cash_w = cash / net if net > 0 else 1.0
                for ticker in all_names:
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": ticker,
                            "score": float(scores.get(ticker, np.nan)),
                            "prior_weight": float(old_value[ticker] / before),
                            "target_weight": float(w[ticker]),
                            "method": method,
                            "cash_weight": float(cash_w),
                            "unfilled_buy": bool(ticker in missing_buy),
                        }
                    )
                    tv = float(trade_values[ticker])
                    if abs(tv) > 1e-9:
                        price_open = float(op[ticker])
                        trades.append(
                            {
                                "date": day,
                                "signal_date": signal_day,
                                "ticker": ticker,
                                "side": "BUY" if tv > 0 else "SELL",
                                "open_price": price_open,
                                "quantity": abs(tv) / price_open,
                                "value": abs(tv),
                                "cost": abs(tv) * cost_rate,
                                "method": method,
                            }
                        )
                if not len(all_names):
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": "CASH",
                            "score": np.nan,
                            "prior_weight": 0.0,
                            "target_weight": 1.0,
                            "method": method,
                            "cash_weight": 1.0,
                            "unfilled_buy": False,
                        }
                    )
        else:
            turnover = 0.0
            if blocked and keep_details:
                rebals.append(
                    {
                        "signal_date": schedule[day],
                        "execution_date": day,
                        "ticker": "BLOCKED",
                        "score": np.nan,
                        "prior_weight": np.nan,
                        "target_weight": np.nan,
                        "method": method,
                        "cash_weight": np.nan,
                        "unfilled_buy": False,
                    }
                )

        marks = closes.loc[day].reindex(holdings.index)
        if marks.isna().any():
            raise ValueError(
                f"Thiếu giá Close của mã đang nắm giữ vào ngày {day.date()}; vui lòng kiểm tra dữ liệu."
            )

        equity = cash + float((holdings * marks).sum())
        daily.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "cost": day_cost,
                "turnover": turnover,
                "holdings": int(len(holdings)),
                "blocked_rebalance": bool(blocked),
            }
        )

    curve = pd.DataFrame(daily).set_index("date")
    curve["return"] = curve["equity"].pct_change().fillna(0.0)
    curve.iloc[0, curve.columns.get_loc("return")] = curve["equity"].iloc[0] / initial_cash - 1.0
    peak = curve["equity"].cummax().clip(lower=initial_cash)
    curve["drawdown"] = curve["equity"] / peak - 1.0

    return curve, pd.DataFrame(rebals), pd.DataFrame(trades), holdings


def compute_metrics(
    curve: pd.DataFrame, initial_cash: float, risk_free_annual: float = 0.0
) -> dict:
    """Bộ chỉ số hiệu năng tiêu chuẩn (Cell 24 của notebook)."""
    r = curve["return"]
    excess = r - ((1.0 + risk_free_annual) ** (1.0 / 252.0) - 1.0)
    sigma = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(np.sqrt(252.0) * excess.mean() / sigma) if sigma > 0 else np.nan
    total = float(curve["equity"].iloc[-1] / initial_cash - 1.0)
    cagr = (
        float((1.0 + total) ** (252.0 / len(curve)) - 1.0)
        if (1.0 + total) > 0 and len(curve) > 0
        else np.nan
    )
    return {
        "Return": total,
        "CAGR": cagr,
        "Volatility": sigma * np.sqrt(252.0),
        "Sharpe": sharpe,
        "MaxDrawdown": float(curve["drawdown"].min()),
        "TotalCost": float(curve["cost"].sum()),
        "TotalTurnover": float(curve["turnover"].sum()),
        "AvgHoldings": float(curve["holdings"].mean()),
        "InvestedDays": int(curve["holdings"].gt(0).sum()),
        "BlockedRebalances": int(curve["blocked_rebalance"].sum()),
    }


def compute_advanced_metrics(
    curve: pd.DataFrame, initial_cash: float, risk_free_annual: float = 0.0
) -> dict:
    """Bộ chỉ số hiệu năng nâng cao (Cell 34 của notebook)."""
    r = curve["return"]
    excess_daily = r - ((1.0 + risk_free_annual) ** (1.0 / 252.0) - 1.0)

    sigma = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(np.sqrt(252.0) * excess_daily.mean() / sigma) if sigma > 0 else np.nan

    downside_r = r.clip(upper=0.0)
    downside_sigma = float(downside_r.std(ddof=1)) if len(r) > 1 else 0.0
    sortino = (
        float(np.sqrt(252.0) * excess_daily.mean() / downside_sigma)
        if downside_sigma > 0
        else np.nan
    )

    dd = curve["drawdown"]
    max_dd = float(dd.min())
    avg_dd = float(dd[dd < 0].mean()) if (dd < 0).any() else 0.0

    total_return = float(curve["equity"].iloc[-1] / initial_cash - 1.0)
    cagr = (
        float((1.0 + total_return) ** (252.0 / len(curve)) - 1.0)
        if (1.0 + total_return) > 0 and len(curve) > 0
        else np.nan
    )
    calmar = float(cagr / abs(max_dd)) if max_dd != 0 and np.isfinite(cagr) else np.nan

    is_underwater = curve["equity"] < curve["equity"].cummax()
    underwater_groups = (~is_underwater).cumsum()
    dd_durations = is_underwater.groupby(underwater_groups).sum()
    max_dd_duration = int(dd_durations.max()) if len(dd_durations) > 0 else 0

    return {
        "Return": total_return,
        "CAGR": cagr,
        "Volatility": sigma * np.sqrt(252.0),
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Calmar": calmar,
        "MaxDrawdown": max_dd,
        "AvgDrawdown": avg_dd,
        "MaxDrawdownDuration (Days)": max_dd_duration,
    }


# =============================================================================
# FULL PIPELINE (CACHED FOR RESPONSIVE UX)
# =============================================================================
@st.cache_data(show_spinner=False)
def run_full_pipeline(
    source_mode: str,
    file_bytes: Optional[bytes],
    local_path: Optional[str],
    date_format: str,
    use_adjusted: bool,
    membership_bytes: Optional[bytes],
    base_cfg_dict: dict,
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
    train_ratio: float,
    run_grid_search: bool,
    grid_dict: dict,
) -> dict:
    data, closes, opens, volumes, returns = load_and_pivot_data(
        source_mode, file_bytes, local_path, date_format, use_adjusted
    )
    membership = parse_membership_csv(membership_bytes) if membership_bytes else None

    base_cfg = BB_MFI_Config(**base_cfg_dict)
    dates = closes.index
    schedule = build_rebalance_schedule(dates)

    # Tính warmup & chia Training / Test theo ranh giới tháng (Cell 26)
    max_grid_lookback = (
        max(grid_dict["lookback"])
        if run_grid_search and grid_dict.get("lookback")
        else base_cfg.lookback
    )
    warmup = max(252, base_cfg.lookback + 1, max_grid_lookback + 1)
    if len(dates) < warmup + 126:
        raise ValueError(
            f"Dữ liệu quá ngắn ({len(dates)} phiên). Cần tối thiểu {warmup + 126} phiên "
            f"để đảm bảo warm-up ({warmup} phiên) và kiểm định Training/Test."
        )

    evaluation_dates = dates[warmup:]
    months = evaluation_dates.to_period("M").unique()
    split = int(len(months) * train_ratio)
    if not 2 <= split <= len(months) - 2:
        raise ValueError(
            f"Không đủ tháng để chia Training/Test (tổng {len(months)} tháng sau warm-up, tỷ lệ {train_ratio:.0%})."
        )

    train_start = evaluation_dates[0]
    train_end = evaluation_dates[evaluation_dates.to_period("M") == months[split - 1]][-1]
    test_start = evaluation_dates[evaluation_dates.to_period("M") == months[split]][0]
    test_end = evaluation_dates[-1]

    # Cache chỉ báo theo (mfi_period, bb_period, bb_std) để Grid Search chính xác & nhanh
    mfi_cache: Dict[int, pd.DataFrame] = {}
    bb_cache: Dict[Tuple[int, float], pd.DataFrame] = {}

    def get_panels(cfg: BB_MFI_Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if cfg.mfi_period not in mfi_cache:
            mfi_cache[cfg.mfi_period] = calculate_mfi(closes, volumes, cfg.mfi_period)
        bb_key = (cfg.bb_period, cfg.bb_std)
        if bb_key not in bb_cache:
            bb_cache[bb_key] = calculate_bb_pct_b(closes, cfg.bb_period, cfg.bb_std)
        return mfi_cache[cfg.mfi_period], bb_cache[bb_key]

    # Sinh danh sách cấu hình Grid Search
    configs: List[BB_MFI_Config] = [base_cfg]
    if run_grid_search:
        valid_grid = {k: v for k, v in grid_dict.items() if v}
        if valid_grid:
            keys = list(valid_grid.keys())
            for values in itertools.product(*(valid_grid[k] for k in keys)):
                candidate = replace(base_cfg, **dict(zip(keys, values)))
                if candidate.mfi_min >= candidate.mfi_max:
                    continue
                if candidate != base_cfg and candidate not in configs:
                    configs.append(candidate)

    # Chạy Grid Search trên tập Training (Cell 28)
    search_rows = []
    best_cfg: Optional[BB_MFI_Config] = None
    best_score = -np.inf

    for cfg in configs:
        mfi_p, pct_b_p = get_panels(cfg)
        curve_tr, _, _, _ = run_backtest(
            cfg=cfg,
            start=train_start,
            end=train_end,
            closes=closes,
            opens=opens,
            volumes=volumes,
            returns=returns,
            mfi_panel=mfi_p,
            pct_b_panel=pct_b_p,
            schedule=schedule,
            initial_cash=initial_cash,
            cost_rate=cost_rate,
            method="min_variance",
            membership=membership,
            keep_details=False,
        )
        m = compute_metrics(curve_tr, initial_cash, risk_free_annual)
        score = m["Sharpe"] if m["InvestedDays"] > 0 and np.isfinite(m["Sharpe"]) else -np.inf
        search_rows.append({**asdict(cfg), **m, "objective": score})
        if score > best_score:
            best_cfg, best_score = cfg, score

    if best_cfg is None:
        best_cfg = base_cfg

    grid_results = pd.DataFrame(search_rows).sort_values("objective", ascending=False).reset_index(drop=True)

    # Đánh giá Training, Out-of-Sample Test (Min Variance) & Đối chứng (Equal Weight)
    best_mfi, best_pct_b = get_panels(best_cfg)

    train_curve, train_rebals, train_trades, train_holdings = run_backtest(
        cfg=best_cfg,
        start=train_start,
        end=train_end,
        closes=closes,
        opens=opens,
        volumes=volumes,
        returns=returns,
        mfi_panel=best_mfi,
        pct_b_panel=best_pct_b,
        schedule=schedule,
        initial_cash=initial_cash,
        cost_rate=cost_rate,
        method="min_variance",
        membership=membership,
        keep_details=True,
    )

    test_curve, test_rebals, test_trades, test_holdings = run_backtest(
        cfg=best_cfg,
        start=test_start,
        end=test_end,
        closes=closes,
        opens=opens,
        volumes=volumes,
        returns=returns,
        mfi_panel=best_mfi,
        pct_b_panel=best_pct_b,
        schedule=schedule,
        initial_cash=initial_cash,
        cost_rate=cost_rate,
        method="min_variance",
        membership=membership,
        keep_details=True,
    )

    equal_curve, equal_rebals, equal_trades, equal_holdings = run_backtest(
        cfg=best_cfg,
        start=test_start,
        end=test_end,
        closes=closes,
        opens=opens,
        volumes=volumes,
        returns=returns,
        mfi_panel=best_mfi,
        pct_b_panel=best_pct_b,
        schedule=schedule,
        initial_cash=initial_cash,
        cost_rate=cost_rate,
        method="equal",
        membership=membership,
        keep_details=True,
    )

    summary = pd.DataFrame(
        {
            "Training Min Variance (BB+MFI)": compute_metrics(train_curve, initial_cash, risk_free_annual),
            "Test Min Variance (BB+MFI)": compute_metrics(test_curve, initial_cash, risk_free_annual),
            "Test Equal Weight (BB+MFI)": compute_metrics(equal_curve, initial_cash, risk_free_annual),
        }
    ).T

    adv_test = compute_advanced_metrics(test_curve, initial_cash, risk_free_annual)
    adv_equal = compute_advanced_metrics(equal_curve, initial_cash, risk_free_annual)
    adv_train = compute_advanced_metrics(train_curve, initial_cash, risk_free_annual)

    # Danh mục tại các ngày tín hiệu trong kỳ đánh giá (mặc định kỳ cuối cùng)
    valid_signal_dates = sorted(
        {sig for exec_d, sig in schedule.items() if exec_d >= train_start}
    )
    last_signal_date = schedule[max(schedule.keys())] if schedule else dates[-1]
    selected_last = select_stocks_bb_mfi(
        last_signal_date, best_cfg, closes, returns, best_mfi, best_pct_b, membership
    )
    weights_last = optimize_weights(
        last_signal_date, selected_last, best_cfg, returns, method="min_variance"
    )

    # Chạy các kiểm định tự động (Cell 37)
    audit_checks = []
    audit_checks.append(
        (
            "Không rò rỉ tương lai (Test Start)",
            bool(test_curve.index.min() >= test_start),
            f"Ngày bắt đầu Test: {test_curve.index.min().date()} ≥ {test_start.date()}",
        )
    )
    audit_checks.append(
        (
            "Tài sản ròng & Tiền mặt không âm",
            bool((test_curve["equity"] >= -1e-6).all() and (test_curve["cash"] >= -1e-6).all()),
            f"Min Equity: {test_curve['equity'].min():,.2f} | Min Cash: {test_curve['cash'].min():,.2f}",
        )
    )
    audit_checks.append(
        (
            f"Số mã nắm giữ ≤ Top {best_cfg.top_n}",
            bool((test_curve["holdings"] <= best_cfg.top_n).all()),
            f"Tối đa: {int(test_curve['holdings'].max())} mã | Trung bình: {test_curve['holdings'].mean():.2f} mã",
        )
    )

    if not test_rebals.empty:
        valid_sig_exec = bool((test_rebals["signal_date"] < test_rebals["execution_date"]).all())
        audit_checks.append(
            (
                "Tín hiệu trước ngày khớp lệnh (T < T+1)",
                valid_sig_exec,
                f"Đã kiểm tra {len(test_rebals)} dòng tái cân bằng trên tập Test",
            )
        )
        noncash = test_rebals[~test_rebals["ticker"].isin(["CASH", "BLOCKED"])]
        if not noncash.empty:
            cap_ok = bool((noncash["target_weight"] <= best_cfg.max_weight + 1e-6).all())
            sum_ok = all(
                abs(g["target_weight"].sum() + g["cash_weight"].iloc[0] - 1.0) < 1e-6
                for _, g in noncash.groupby("execution_date")
            )
            audit_checks.append(
                (
                    f"Không vượt trần tỷ trọng ({best_cfg.max_weight:.0%})",
                    cap_ok,
                    f"Tỷ trọng tối đa ghi nhận: {noncash['target_weight'].max():.2%}",
                )
            )
            audit_checks.append(
                (
                    "Tổng tỷ trọng cổ phiếu + tiền mặt = 100%",
                    sum_ok,
                    "Kiểm tra khớp tổng 100% tại mọi kỳ tái cân bằng",
                )
            )

    if volumes is not None:
        all_trade_logs = [
            df_t for df_t in [train_trades, test_trades, equal_trades] if not df_t.empty
        ]
        if all_trade_logs:
            vol_ok = all(
                all(volumes.at[row.date, row.ticker] > 0 for row in log_df.itertuples())
                for log_df in all_trade_logs
            )
            total_trades_checked = sum(len(df_t) for df_t in all_trade_logs)
            audit_checks.append(
                (
                    "Không khớp lệnh phiên Volume = 0",
                    vol_ok,
                    f"Đã kiểm tra {total_trades_checked} lệnh (Train + Test + Equal Weight)",
                )
            )

    zero_vol_count = int(volumes.eq(0).sum().sum()) if volumes is not None else 0

    return {
        "data_preview": data.head(20),
        "n_sessions": len(dates),
        "n_tickers": closes.shape[1],
        "date_min": dates.min(),
        "date_max": dates.max(),
        "zero_vol_count": zero_vol_count,
        "has_volume": volumes is not None,
        "has_membership": membership is not None,
        "closes": closes,
        "returns": returns,
        "best_mfi": best_mfi,
        "best_pct_b": best_pct_b,
        "membership": membership,
        "schedule": schedule,
        "valid_signal_dates": valid_signal_dates,
        "train_start": train_start,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "best_cfg": best_cfg,
        "base_cfg": base_cfg,
        "grid_results": grid_results,
        "summary": summary,
        "adv_train": adv_train,
        "adv_test": adv_test,
        "adv_equal": adv_equal,
        "train_curve": train_curve,
        "test_curve": test_curve,
        "equal_curve": equal_curve,
        "train_rebals": train_rebals,
        "test_rebals": test_rebals,
        "equal_rebals": equal_rebals,
        "train_trades": train_trades,
        "test_trades": test_trades,
        "equal_trades": equal_trades,
        "last_signal_date": last_signal_date,
        "selected_last": selected_last,
        "weights_last": weights_last,
        "audit_checks": audit_checks,
    }


def build_excel_report(
    res: dict,
    demo_mode: bool,
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
) -> bytes:
    """Xuất toàn bộ kết quả ra file Excel (.xlsx) trong bộ nhớ (tương thích Streamlit Cloud)."""
    output = io.BytesIO()
    config_table = pd.DataFrame(
        [
            {
                **asdict(res["best_cfg"]),
                "demo": demo_mode,
                "initial_cash": initial_cash,
                "cost_rate": cost_rate,
                "risk_free": risk_free_annual,
                "train_start": res["train_start"],
                "train_end": res["train_end"],
                "test_start": res["test_start"],
                "test_end": res["test_end"],
                "membership_history": res["has_membership"],
            }
        ]
    )

    adv_df = pd.DataFrame(
        {
            "Training Min Variance": res["adv_train"],
            "Test Min Variance": res["adv_test"],
            "Test Equal Weight": res["adv_equal"],
        }
    ).T

    latest_df = res["selected_last"].copy()
    if not latest_df.empty and not res["weights_last"].empty:
        latest_df["optimal_weight"] = latest_df["ticker"].map(res["weights_last"]).fillna(0.0)
        latest_df = latest_df.sort_values("optimal_weight", ascending=False)

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        res["summary"].to_excel(writer, sheet_name="Summary")
        adv_df.to_excel(writer, sheet_name="Advanced_Metrics")
        config_table.to_excel(writer, sheet_name="Config", index=False)
        res["grid_results"].replace([np.inf, -np.inf], np.nan).to_excel(
            writer, sheet_name="Training_Grid", index=False
        )
        res["train_curve"].to_excel(writer, sheet_name="Train_Equity")
        res["test_curve"].to_excel(writer, sheet_name="Test_Equity")
        res["equal_curve"].to_excel(writer, sheet_name="Equal_Equity")
        if not res["test_rebals"].empty:
            res["test_rebals"].to_excel(writer, sheet_name="Test_Rebalances", index=False)
        if not res["test_trades"].empty:
            res["test_trades"].to_excel(writer, sheet_name="Test_Trades", index=False)
        if not latest_df.empty:
            latest_df.to_excel(writer, sheet_name="Latest_Portfolio", index=False)

    output.seek(0)
    return output.getvalue()


# =============================================================================
# SIDEBAR CONTROLS
# =============================================================================
local_csv_path = find_local_default_csv()

with st.sidebar:
    st.header("⚙️ Cấu hình Chiến lược")

    st.subheader("1. Nguồn dữ liệu")
    source_options = []
    if local_csv_path:
        source_options.append("File mặc định trong repo (HOSE_2020_2023.csv)")
    source_options.extend(["Tải file CSV lên (Upload)", "Chế độ Demo (Dữ liệu giả lập)"])

    selected_source_label = st.radio("Chọn nguồn dữ liệu:", source_options, index=0)

    uploaded_csv = None
    if selected_source_label == "Tải file CSV lên (Upload)":
        source_mode = "upload"
        uploaded_csv = st.file_uploader(
            "Tải file CSV giá cổ phiếu (VD: HOSE_2020_2023.csv)",
            type=["csv"],
            help="Cần có các cột: date, ticker, adj_open/open, adj_close/close (và volume nếu có).",
        )
    elif selected_source_label.startswith("File mặc định"):
        source_mode = "local"
        st.caption(f"Đang dùng: `{os.path.basename(local_csv_path)}`")
    else:
        source_mode = "demo"
        st.warning("Chế độ Demo sử dụng dữ liệu sinh ngẫu nhiên để kiểm thử kỹ thuật.")

    date_format_map = {
        "%m/%d/%Y (HOSE CSV mặc định)": "%m/%d/%Y",
        "Tự động nhận diện (Auto)": "auto",
        "%Y-%m-%d (ISO)": "%Y-%m-%d",
        "%d/%m/%Y (VN/EU)": "%d/%m/%Y",
    }
    date_format_label = st.selectbox(
        "Định dạng cột ngày (date)",
        list(date_format_map.keys()),
        index=0,
        disabled=(source_mode == "demo"),
    )
    date_format = date_format_map[date_format_label]

    use_adjusted = st.checkbox(
        "Sử dụng giá điều chỉnh (adj_open / adj_close)",
        value=True,
        disabled=(source_mode == "demo"),
    )

    uploaded_membership = st.file_uploader(
        "Lịch sử thành viên Universe (tùy chọn)",
        type=["csv"],
        help="File CSV gồm 2 cột date, ticker để tránh survivorship bias.",
    )

    st.divider()
    st.subheader("2. Chỉ báo Bollinger Bands & MFI")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        mfi_period = st.number_input("Chu kỳ MFI", min_value=5, max_value=60, value=14, step=1)
        bb_period = st.number_input("Chu kỳ BB", min_value=5, max_value=100, value=20, step=1)
    with col_s2:
        bb_std = st.number_input("Độ lệch chuẩn BB", min_value=1.0, max_value=3.5, value=2.0, step=0.1)
        bb_pct_b_min = st.number_input("Ngưỡng %B tối thiểu", min_value=-0.5, max_value=1.0, value=0.20, step=0.05)

    mfi_min, mfi_max = st.slider(
        "Vùng an toàn MFI (min - max)",
        min_value=0,
        max_value=100,
        value=(20, 80),
        step=5,
    )
    weight_mfi = st.slider(
        "Trọng số chấm điểm MFI (BB = 1 - w)",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.05,
    )

    st.divider()
    st.subheader("3. Danh mục & Minimum Variance")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        top_n = st.number_input("Số mã tối đa (Top N)", min_value=2, max_value=15, value=5, step=1)
        lookback = st.number_input("Lookback Cov (phiên)", min_value=21, max_value=252, value=63, step=21)
    with col_p2:
        max_weight_pct = st.number_input(
            "Trần tỷ trọng/mã (%)", min_value=10, max_value=100, value=30, step=5
        )
        max_weight = max_weight_pct / 100.0

    st.divider()
    st.subheader("4. Tham số Backtest & Chia tập")
    initial_cash = st.number_input(
        "Vốn đầu tư ban đầu",
        min_value=10_000,
        max_value=1_000_000_000,
        value=1_000_000,
        step=100_000,
        format="%d",
    )
    cost_rate_pct = st.number_input(
        "Phí giao dịch mỗi chiều (%)",
        min_value=0.0,
        max_value=2.0,
        value=0.15,
        step=0.05,
        format="%.2f",
    )
    risk_free_pct = st.number_input(
        "Lãi suất phi rủi ro năm (%)",
        min_value=0.0,
        max_value=15.0,
        value=0.0,
        step=0.5,
        format="%.2f",
    )
    train_ratio = st.slider(
        "Tỷ lệ tập Training", min_value=0.50, max_value=0.85, value=0.70, step=0.05
    )

    st.divider()
    st.subheader("5. Grid Search (Tối ưu trên Training)")
    run_grid_search = st.checkbox(
        "Bật Grid Search tìm bộ tham số tối ưu",
        value=True,
        help="Tối ưu Sharpe Ratio sau phí trên tập Training và khóa tham số trước khi đánh giá Out-of-Sample Test.",
    )
    with st.expander("Tùy chỉnh lưới tham số Grid Search", expanded=False):
        grid_mfi_period = st.multiselect("mfi_period", [7, 10, 14, 20], default=[10, 14])
        grid_bb_period = st.multiselect("bb_period", [10, 15, 20, 30], default=[15, 20])
        grid_mfi_min = st.multiselect("mfi_min", [15, 20, 25, 30, 40], default=[20, 30])
        grid_max_weight = st.multiselect("max_weight", [0.20, 0.25, 0.30, 0.35, 0.40], default=[0.20, 0.30])
        grid_lookback = st.multiselect("lookback", [42, 63, 126, 189], default=[63, 126])


# =============================================================================
# HEADER & EMPTY STATE CHECK
# =============================================================================
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">📈 Tối ưu hóa Danh mục Đầu tư: Bollinger Bands + MFI → Top N → Minimum Variance</div>
        <p class="hero-subtitle">
            Quy trình định lượng tái cân bằng hàng tháng: Lọc tín hiệu kỹ thuật (MFI & %B) → Chấm điểm Percentile Rank
            → Tối ưu tỷ trọng Minimum Variance (Ledoit–Wolf shrinkage, SLSQP) → Backtest ngoài mẫu & Đối chứng Equal Weight.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if source_mode == "upload" and uploaded_csv is None:
    st.info(
        "👈 Vui lòng **tải file CSV dữ liệu giá** (ví dụ `HOSE_2020_2023.csv`) ở thanh bên trái, "
        "hoặc chuyển sang **Chế độ Demo** để trải nghiệm ứng dụng ngay lập tức."
    )
    with st.expander("📋 Định dạng file CSV yêu cầu", expanded=True):
        st.markdown(
            """
            File CSV cần chứa tối thiểu các cột sau (không phân biệt chữ hoa/thường):
            - `date`: Ngày giao dịch (mặc định `%m/%d/%Y`, ví dụ `1/2/2020`).
            - `ticker`: Mã cổ phiếu (ví dụ `AAA`, `FPT`, `VCB`...).
            - `adj_open`, `adj_close` (khi bật **Giá điều chỉnh**) hoặc `open`, `close`.
            - `volume` *(khuyến nghị)*: Khối lượng giao dịch dùng để tính **MFI** và chặn khớp lệnh tại phiên thanh khoản bằng 0.
            """
        )
    st.stop()

# =============================================================================
# RUN PIPELINE
# =============================================================================
base_cfg_dict = {
    "mfi_period": int(mfi_period),
    "bb_period": int(bb_period),
    "bb_std": float(bb_std),
    "mfi_min": float(mfi_min),
    "mfi_max": float(mfi_max),
    "bb_pct_b_min": float(bb_pct_b_min),
    "weight_mfi": float(weight_mfi),
    "top_n": int(top_n),
    "max_weight": float(max_weight),
    "lookback": int(lookback),
}

grid_dict = {
    "mfi_period": grid_mfi_period,
    "bb_period": grid_bb_period,
    "mfi_min": [float(x) for x in grid_mfi_min],
    "max_weight": [float(x) for x in grid_max_weight],
    "lookback": grid_lookback,
}

file_bytes = uploaded_csv.getvalue() if uploaded_csv is not None else None
membership_bytes = uploaded_membership.getvalue() if uploaded_membership is not None else None

try:
    with st.spinner("Đang tính toán chỉ báo, tối ưu Minimum Variance và chạy backtest..."):
        res = run_full_pipeline(
            source_mode=source_mode,
            file_bytes=file_bytes,
            local_path=local_csv_path if source_mode == "local" else None,
            date_format=date_format,
            use_adjusted=use_adjusted,
            membership_bytes=membership_bytes,
            base_cfg_dict=base_cfg_dict,
            initial_cash=float(initial_cash),
            cost_rate=float(cost_rate_pct) / 100.0,
            risk_free_annual=float(risk_free_pct) / 100.0,
            train_ratio=float(train_ratio),
            run_grid_search=run_grid_search,
            grid_dict=grid_dict,
        )
except Exception as exc:
    st.error(f"Không thể chạy mô hình với cấu hình/dữ liệu hiện tại: {exc}")
    st.stop()

# Banner cảnh báo Demo hoặc Survivorship bias
info_cols = st.columns([1.2, 1.8, 1.8])
with info_cols[0]:
    st.caption(
        f"📊 **{res['n_tickers']} mã** × **{res['n_sessions']:,} phiên** "
        f"({res['date_min'].date()} → {res['date_max'].date()})"
    )
with info_cols[1]:
    st.caption(
        f"🧪 **Training:** {res['train_start'].date()} → {res['train_end'].date()}  |  "
        f"**Test (OOS):** {res['test_start'].date()} → {res['test_end'].date()}"
    )
with info_cols[2]:
    if source_mode == "demo":
        st.caption("⚠️ **DEMO MODE**: Dữ liệu giả định — không phải dữ liệu thị trường thật.")
    elif not res["has_membership"]:
        st.caption("⚠️ Universe lấy từ CSV (chưa có file thành viên lịch sử — lưu ý survivorship bias).")
    else:
        st.caption("✅ Đã áp dụng lịch sử thành viên Universe tại từng ngày tín hiệu.")

# =============================================================================
# MAIN DASHBOARD TABS
# =============================================================================
tab_overview, tab_portfolio, tab_grid, tab_logs, tab_data, tab_export = st.tabs(
    [
        "📊 Tổng quan & Hiệu năng",
        "🎯 Danh mục Tối ưu",
        "🔍 Grid Search (Training)",
        "🧾 Tái cân bằng & Giao dịch",
        "🔎 Khám phá Dữ liệu & Kiểm định",
        "📥 Xuất Báo cáo Excel",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: OVERVIEW & OUT-OF-SAMPLE PERFORMANCE
# -----------------------------------------------------------------------------
with tab_overview:
    adv_test = res["adv_test"]
    adv_eq = res["adv_equal"]

    st.subheader("Hiệu năng Ngoài mẫu (Out-of-Sample Test) — Min Variance vs Equal Weight")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Tổng lợi suất (Test)",
        f"{adv_test['Return']:.2%}",
        delta=f"{(adv_test['Return'] - adv_eq['Return']):+.2%} vs Equal",
    )
    k2.metric(
        "CAGR (Năm hóa)",
        f"{adv_test['CAGR']:.2%}" if np.isfinite(adv_test["CAGR"]) else "N/A",
        delta=(
            f"{(adv_test['CAGR'] - adv_eq['CAGR']):+.2%} vs Equal"
            if np.isfinite(adv_test["CAGR"]) and np.isfinite(adv_eq["CAGR"])
            else None
        ),
    )
    k3.metric(
        "Sharpe Ratio",
        f"{adv_test['Sharpe']:.3f}" if np.isfinite(adv_test["Sharpe"]) else "N/A",
        delta=(
            f"{(adv_test['Sharpe'] - adv_eq['Sharpe']):+.3f} vs Equal"
            if np.isfinite(adv_test["Sharpe"]) and np.isfinite(adv_eq["Sharpe"])
            else None
        ),
    )
    k4.metric(
        "Max Drawdown",
        f"{adv_test['MaxDrawdown']:.2%}",
        delta=f"{(adv_test['MaxDrawdown'] - adv_eq['MaxDrawdown']):+.2%} vs Equal",
    )
    k5.metric(
        "Sortino / Calmar",
        f"{adv_test['Sortino']:.2f} / {adv_test['Calmar']:.2f}"
        if np.isfinite(adv_test["Sortino"]) and np.isfinite(adv_test["Calmar"])
        else "N/A",
        delta=f"Max DD: {adv_test['MaxDrawdownDuration (Days)']} phiên",
        delta_color="off",
    )

    chart_scope = st.radio(
        "Giai đoạn hiển thị biểu đồ:",
        ["Out-of-Sample Test (Min Variance vs Equal Weight)", "Training (In-Sample Min Variance)"],
        horizontal=True,
    )

    label_prefix = "[DEMO] " if source_mode == "demo" else ""
    fig_perf = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"{label_prefix}Đường cong Tài sản (Equity Base 100)",
            "Sụt giảm từ đỉnh — Drawdown (%)",
        ),
    )

    if chart_scope.startswith("Out-of-Sample"):
        tc = res["test_curve"]
        ec = res["equal_curve"]
        fig_perf.add_trace(
            go.Scatter(
                x=tc.index,
                y=tc["equity"] / initial_cash * 100.0,
                name="BB + MFI (Min Variance)",
                line=dict(color="#10b981", width=2.5),
            ),
            row=1,
            col=1,
        )
        fig_perf.add_trace(
            go.Scatter(
                x=ec.index,
                y=ec["equity"] / initial_cash * 100.0,
                name="Equal Weight (Đối chứng)",
                line=dict(color="#f59e0b", width=2.0, dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig_perf.add_trace(
            go.Scatter(
                x=tc.index,
                y=tc["drawdown"] * 100.0,
                name="Drawdown Min Variance (%)",
                line=dict(color="#ef4444", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(239, 68, 68, 0.12)",
            ),
            row=2,
            col=1,
        )
        fig_perf.add_trace(
            go.Scatter(
                x=ec.index,
                y=ec["drawdown"] * 100.0,
                name="Drawdown Equal Weight (%)",
                line=dict(color="#f59e0b", width=1.6, dash="dash"),
            ),
            row=2,
            col=1,
        )
    else:
        trc = res["train_curve"]
        fig_perf.add_trace(
            go.Scatter(
                x=trc.index,
                y=trc["equity"] / initial_cash * 100.0,
                name="Training BB + MFI (Min Variance)",
                line=dict(color="#3b82f6", width=2.5),
            ),
            row=1,
            col=1,
        )
        fig_perf.add_trace(
            go.Scatter(
                x=trc.index,
                y=trc["drawdown"] * 100.0,
                name="Drawdown Training (%)",
                line=dict(color="#ef4444", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(239, 68, 68, 0.12)",
            ),
            row=2,
            col=1,
        )

    fig_perf.update_yaxes(title_text="Chỉ số (Base = 100)", row=1, col=1)
    fig_perf.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig_perf.update_layout(
        height=580,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    st.plotly_chart(fig_perf, use_container_width=True)

    st.subheader("Bảng tổng hợp chỉ tiêu đánh giá")
    summary_fmt = res["summary"].copy()
    st.dataframe(
        summary_fmt.style.format(
            {
                "Return": "{:.2%}",
                "CAGR": "{:.2%}",
                "Volatility": "{:.2%}",
                "Sharpe": "{:.4f}",
                "MaxDrawdown": "{:.2%}",
                "TotalCost": "{:,.2f}",
                "TotalTurnover": "{:.2f}",
                "AvgHoldings": "{:.2f}",
                "InvestedDays": "{:,.0f}",
                "BlockedRebalances": "{:,.0f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
    )

    with st.expander("📐 Bộ chỉ số rủi ro nâng cao (Sortino, Calmar, Avg Drawdown, Duration)", expanded=True):
        adv_table = pd.DataFrame(
            {
                "Training Min Variance": res["adv_train"],
                "Test Min Variance": res["adv_test"],
                "Test Equal Weight": res["adv_equal"],
            }
        ).T
        st.dataframe(
            adv_table.style.format(
                {
                    "Return": "{:.2%}",
                    "CAGR": "{:.2%}",
                    "Volatility": "{:.2%}",
                    "Sharpe": "{:.4f}",
                    "Sortino": "{:.4f}",
                    "Calmar": "{:.4f}",
                    "MaxDrawdown": "{:.2%}",
                    "AvgDrawdown": "{:.2%}",
                    "MaxDrawdownDuration (Days)": "{:,.0f}",
                },
                na_rep="—",
            ),
            use_container_width=True,
        )


# -----------------------------------------------------------------------------
# TAB 2: OPTIMAL PORTFOLIO ALLOCATION (LATEST OR ANY REBALANCE DATE)
# -----------------------------------------------------------------------------
with tab_portfolio:
    st.subheader("🎯 Phân bổ Danh mục Tối ưu (Minimum Variance)")

    signal_dates = res["valid_signal_dates"]
    default_idx = len(signal_dates) - 1 if signal_dates else 0
    col_sel1, col_sel2 = st.columns([1.2, 1.0])
    with col_sel1:
        chosen_signal_date = st.selectbox(
            "Chọn ngày chốt tín hiệu tái cân bằng (mặc định là kỳ cuối cùng):",
            options=signal_dates,
            index=default_idx,
            format_func=lambda d: d.strftime("%Y-%m-%d"),
        )
    with col_sel2:
        alloc_capital = st.number_input(
            "Vốn mô phỏng phân bổ (để tính số tiền dự kiến từng mã):",
            min_value=10_000,
            max_value=100_000_000_000,
            value=int(initial_cash),
            step=100_000,
            format="%d",
        )

    best_cfg = res["best_cfg"]
    selected_at_date = select_stocks_bb_mfi(
        chosen_signal_date,
        best_cfg,
        res["closes"],
        res["returns"],
        res["best_mfi"],
        res["best_pct_b"],
        res["membership"],
    )
    weights_at_date = optimize_weights(
        chosen_signal_date, selected_at_date, best_cfg, res["returns"], method="min_variance"
    )

    if weights_at_date.empty:
        st.warning(
            f"Tại ngày tín hiệu **{chosen_signal_date.date()}**, không có cổ phiếu nào vượt qua bộ lọc "
            f"BB + MFI → Danh mục khuyến nghị nắm giữ **100% TIỀN MẶT**."
        )
    else:
        alloc_df = selected_at_date.copy()
        alloc_df["Tỷ trọng tối ưu"] = alloc_df["ticker"].map(weights_at_date).fillna(0.0)
        alloc_df["Giá trị phân bổ"] = alloc_df["Tỷ trọng tối ưu"] * alloc_capital
        alloc_df["Số lượng ước tính"] = alloc_df["Giá trị phân bổ"] / alloc_df["close"]
        alloc_df = alloc_df.sort_values("Tỷ trọng tối ưu", ascending=False).reset_index(drop=True)

        cash_rem = max(1.0 - float(weights_at_date.sum()), 0.0)
        chart_weights = weights_at_date.copy()
        if cash_rem > 1e-5:
            chart_weights["CASH"] = cash_rem
        chart_weights = chart_weights.sort_values(ascending=False)

        c_left, c_right = st.columns([1.15, 1.0])
        with c_left:
            fig_bar = px.bar(
                x=chart_weights.index,
                y=chart_weights.values * 100.0,
                text=[f"{v:.2%}" for v in chart_weights.values],
                labels={"x": "Mã cổ phiếu", "y": "Tỷ trọng (%)"},
                title=f"Tỷ trọng tối ưu tại ngày tín hiệu {chosen_signal_date.date()}",
                color=chart_weights.index,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(
                showlegend=False,
                yaxis_range=[0, max(chart_weights.max() * 118.0, best_cfg.max_weight * 110.0)],
                height=390,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with c_right:
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=chart_weights.index,
                        values=chart_weights.values,
                        hole=0.48,
                        textinfo="label+percent",
                    )
                ]
            )
            fig_pie.update_layout(
                title="Cơ cấu phân bổ vốn (%)",
                height=390,
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("#### Chi tiết điểm số kỹ thuật & phân bổ vốn")
        display_alloc = alloc_df.rename(
            columns={
                "ticker": "Mã CP",
                "close": "Giá Close",
                "mfi": "MFI",
                "pct_b": "BB %B",
                "rank_mfi": "Rank MFI",
                "rank_bb": "Rank BB",
                "score": "Điểm tổng hợp",
            }
        )
        st.dataframe(
            display_alloc.style.format(
                {
                    "Giá Close": "{:,.2f}",
                    "MFI": "{:.2f}",
                    "BB %B": "{:.3f}",
                    "Rank MFI": "{:.3f}",
                    "Rank BB": "{:.3f}",
                    "Điểm tổng hợp": "{:.4f}",
                    "Tỷ trọng tối ưu": "{:.2%}",
                    "Giá trị phân bổ": "{:,.0f}",
                    "Số lượng ước tính": "{:,.2f}",
                },
                na_rep="—",
            ),
            use_container_width=True,
        )

        # Ma trận tương quan lợi suất của các mã được chọn trong cửa sổ lookback
        sel_tickers = alloc_df["ticker"].tolist()
        if len(sel_tickers) >= 2:
            r_win = res["returns"].loc[:chosen_signal_date, sel_tickers].tail(best_cfg.lookback)
            corr = r_win.corr()
            ann_vol = r_win.std(ddof=1) * np.sqrt(252.0)

            st.markdown(
                f"#### Ma trận tương quan & Biến động ({best_cfg.lookback} phiên gần nhất) — cơ sở của Minimum Variance"
            )
            col_corr, col_vol = st.columns([1.3, 1.0])
            with col_corr:
                fig_corr = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    aspect="auto",
                    title="Tương quan lợi suất ngày",
                )
                fig_corr.update_layout(height=360)
                st.plotly_chart(fig_corr, use_container_width=True)
            with col_vol:
                vol_df = pd.DataFrame(
                    {
                        "Mã CP": ann_vol.index,
                        "Độ biến động năm (%)": ann_vol.values * 100.0,
                        "Tỷ trọng (%)": [weights_at_date.get(t, 0.0) * 100.0 for t in ann_vol.index],
                    }
                )
                fig_vol = px.bar(
                    vol_df,
                    x="Mã CP",
                    y=["Độ biến động năm (%)", "Tỷ trọng (%)"],
                    barmode="group",
                    title="So sánh Biến động riêng lẻ vs Tỷ trọng Min Variance",
                )
                fig_vol.update_layout(height=360)
                st.plotly_chart(fig_vol, use_container_width=True)


# -----------------------------------------------------------------------------
# TAB 3: GRID SEARCH ON TRAINING
# -----------------------------------------------------------------------------
with tab_grid:
    st.subheader("🔍 Tối ưu hóa Tham số trên Tập Training (Grid Search)")
    st.markdown(
        """
        - **Vòng trong (hàng tháng):** Tối thiểu hóa phương sai danh mục (**Minimum Variance**).
        - **Vòng ngoài (Training):** Chọn bộ tham số đạt **Sharpe Ratio sau phí cao nhất** trên tập Training,
          sau đó **khóa cứng** tham số này khi đánh giá ngoài mẫu (Out-of-Sample Test) để tránh overfitting.
        """
    )

    best_cfg = res["best_cfg"]
    st.success(
        f"**Bộ tham số tối ưu được khóa trước Test:** "
        f"MFI={best_cfg.mfi_period} [{best_cfg.mfi_min:.0f}–{best_cfg.mfi_max:.0f}], "
        f"BB={best_cfg.bb_period} (±{best_cfg.bb_std}σ, %B > {best_cfg.bb_pct_b_min}), "
        f"w_MFI={best_cfg.weight_mfi:.2f}, Top {best_cfg.top_n}, "
        f"Max Weight={best_cfg.max_weight:.0%}, Lookback={best_cfg.lookback} phiên."
    )

    grid_df = res["grid_results"].copy()
    if len(grid_df) > 1:
        plot_df = grid_df[
            np.isfinite(grid_df["Sharpe"])
            & np.isfinite(grid_df["CAGR"])
            & np.isfinite(grid_df["Volatility"])
        ].copy()
        if not plot_df.empty:
            plot_df["Volatility_pct"] = plot_df["Volatility"] * 100.0
            plot_df["CAGR_pct"] = plot_df["CAGR"] * 100.0
            plot_df["MarkerSize"] = plot_df["Sharpe"].clip(lower=0.1)
            plot_df["label"] = (
                "MFI:"
                + plot_df["mfi_period"].astype(str)
                + " | BB:"
                + plot_df["bb_period"].astype(str)
                + " | min:"
                + plot_df["mfi_min"].astype(int).astype(str)
                + " | cap:"
                + (plot_df["max_weight"] * 100).astype(int).astype(str)
                + "% | lb:"
                + plot_df["lookback"].astype(str)
            )
            fig_grid = px.scatter(
                plot_df,
                x="Volatility_pct",
                y="CAGR_pct",
                size="MarkerSize",
                color="Sharpe",
                hover_name="label",
                hover_data={
                    "MaxDrawdown": ":.2%",
                    "Return": ":.2%",
                    "Sharpe": ":.4f",
                    "MarkerSize": False,
                },
                color_continuous_scale="Viridis",
                labels={"Volatility_pct": "Volatility năm (%)", "CAGR_pct": "CAGR (%)"},
                title=f"Không gian Risk–Return của {len(plot_df)} cấu hình Grid Search (Training)",
            )
            fig_grid.update_layout(height=420)
            st.plotly_chart(fig_grid, use_container_width=True)
    else:
        st.info("Grid Search đang tắt hoặc chỉ có 1 cấu hình cơ sở được đánh giá.")

    st.markdown(f"#### Bảng kết quả toàn bộ {len(grid_df)} cấu hình Training")
    st.dataframe(
        grid_df.style.format(
            {
                "Return": "{:.2%}",
                "CAGR": "{:.2%}",
                "Volatility": "{:.2%}",
                "Sharpe": "{:.4f}",
                "MaxDrawdown": "{:.2%}",
                "TotalCost": "{:,.0f}",
                "TotalTurnover": "{:.2f}",
                "AvgHoldings": "{:.2f}",
                "max_weight": "{:.0%}",
                "objective": "{:.4f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
    )


# -----------------------------------------------------------------------------
# TAB 4: REBALANCE HISTORY & TRADE LOGS
# -----------------------------------------------------------------------------
with tab_logs:
    st.subheader("🧾 Lịch sử Tái cân bằng & Nhật ký Giao dịch")

    log_period = st.radio(
        "Chọn tập dữ liệu nhật ký:",
        ["Test Min Variance (OOS)", "Training Min Variance", "Test Equal Weight"],
        horizontal=True,
    )
    if log_period == "Test Min Variance (OOS)":
        cur_rebals, cur_trades = res["test_rebals"], res["test_trades"]
    elif log_period == "Training Min Variance":
        cur_rebals, cur_trades = res["train_rebals"], res["train_trades"]
    else:
        cur_rebals, cur_trades = res["equal_rebals"], res["equal_trades"]

    if not cur_rebals.empty:
        # Biểu đồ tỷ trọng theo từng kỳ tái cân bằng
        valid_r = cur_rebals[~cur_rebals["ticker"].isin(["BLOCKED"])].copy()
        active_r = valid_r[valid_r["target_weight"] > 1e-6].copy()
        if not active_r.empty:
            active_r["exec_str"] = pd.to_datetime(active_r["execution_date"]).dt.strftime("%Y-%m-%d")
            fig_alloc_time = px.bar(
                active_r,
                x="exec_str",
                y="target_weight",
                color="ticker",
                title=f"Diễn biến tỷ trọng mục tiêu theo từng kỳ tái cân bằng ({log_period})",
                labels={"exec_str": "Ngày khớp lệnh (T+1)", "target_weight": "Tỷ trọng mục tiêu"},
            )
            fig_alloc_time.update_yaxes(tickformat=".0%", range=[0, 1.05])
            fig_alloc_time.update_layout(height=400, barmode="stack")
            st.plotly_chart(fig_alloc_time, use_container_width=True)

        st.markdown("#### Bảng chi tiết các kỳ tái cân bằng")
        st.dataframe(
            cur_rebals.style.format(
                {
                    "score": "{:.4f}",
                    "prior_weight": "{:.2%}",
                    "target_weight": "{:.2%}",
                    "cash_weight": "{:.2%}",
                },
                na_rep="—",
            ),
            use_container_width=True,
        )
    else:
        st.info("Không có bản ghi tái cân bằng trong giai đoạn này.")

    st.markdown("#### Nhật ký giao dịch chi tiết (Trades)")
    if not cur_trades.empty:
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            side_filter = st.multiselect("Lọc chiều giao dịch:", ["BUY", "SELL"], default=["BUY", "SELL"])
        with col_f2:
            tickers_in_trades = sorted(cur_trades["ticker"].unique().tolist())
            ticker_filter = st.multiselect("Lọc theo mã cổ phiếu:", tickers_in_trades, default=[])

        filtered_trades = cur_trades[cur_trades["side"].isin(side_filter)]
        if ticker_filter:
            filtered_trades = filtered_trades[filtered_trades["ticker"].isin(ticker_filter)]

        st.dataframe(
            filtered_trades.style.format(
                {
                    "open_price": "{:,.2f}",
                    "quantity": "{:,.2f}",
                    "value": "{:,.2f}",
                    "cost": "{:,.2f}",
                },
                na_rep="—",
            ),
            use_container_width=True,
        )
    else:
        st.info("Không có giao dịch phát sinh trong giai đoạn này.")


# -----------------------------------------------------------------------------
# TAB 5: DATA EXPLORER & AUDIT CHECKS
# -----------------------------------------------------------------------------
with tab_data:
    st.subheader("🔎 Khám phá Chỉ báo Kỹ thuật theo từng Mã Cổ phiếu")
    all_tickers = sorted(res["closes"].columns.tolist())
    default_ticker = (
        res["weights_last"].index[0]
        if not res["weights_last"].empty and res["weights_last"].index[0] in all_tickers
        else all_tickers[0]
    )
    selected_ticker = st.selectbox(
        "Chọn mã cổ phiếu để xem biểu đồ Bollinger Bands & MFI:",
        options=all_tickers,
        index=all_tickers.index(default_ticker),
    )

    best_cfg = res["best_cfg"]
    price_s = res["closes"][selected_ticker].dropna()
    ma_s = price_s.rolling(best_cfg.bb_period, min_periods=best_cfg.bb_period).mean()
    std_s = price_s.rolling(best_cfg.bb_period, min_periods=best_cfg.bb_period).std()
    upper_s = ma_s + best_cfg.bb_std * std_s
    lower_s = ma_s - best_cfg.bb_std * std_s
    mfi_s = res["best_mfi"][selected_ticker].reindex(price_s.index)
    pct_b_s = res["best_pct_b"][selected_ticker].reindex(price_s.index)

    fig_ind = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.50, 0.25, 0.25],
        subplot_titles=(
            f"{selected_ticker} — Giá Close & Bollinger Bands ({best_cfg.bb_period}, ±{best_cfg.bb_std}σ)",
            f"Money Flow Index — MFI ({best_cfg.mfi_period}) [Vùng an toàn {best_cfg.mfi_min:.0f}–{best_cfg.mfi_max:.0f}]",
            f"Bollinger Bands %B [Ngưỡng lọc > {best_cfg.bb_pct_b_min}]",
        ),
    )

    fig_ind.add_trace(
        go.Scatter(x=price_s.index, y=upper_s, name="Upper Band", line=dict(color="rgba(148,163,184,0.6)", width=1)),
        row=1,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(
            x=price_s.index,
            y=lower_s,
            name="Lower Band",
            line=dict(color="rgba(148,163,184,0.6)", width=1),
            fill="tonexty",
            fillcolor="rgba(148,163,184,0.12)",
        ),
        row=1,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(x=price_s.index, y=ma_s, name="MA", line=dict(color="#f59e0b", width=1.2, dash="dot")),
        row=1,
        col=1,
    )
    fig_ind.add_trace(
        go.Scatter(x=price_s.index, y=price_s, name="Close", line=dict(color="#10b981", width=2)),
        row=1,
        col=1,
    )

    fig_ind.add_trace(
        go.Scatter(x=mfi_s.index, y=mfi_s, name="MFI", line=dict(color="#3b82f6", width=1.8)),
        row=2,
        col=1,
    )
    fig_ind.add_hline(y=best_cfg.mfi_max, line_dash="dash", line_color="#ef4444", row=2, col=1)
    fig_ind.add_hline(y=best_cfg.mfi_min, line_dash="dash", line_color="#10b981", row=2, col=1)

    fig_ind.add_trace(
        go.Scatter(x=pct_b_s.index, y=pct_b_s, name="%B", line=dict(color="#8b5cf6", width=1.8)),
        row=3,
        col=1,
    )
    fig_ind.add_hline(y=best_cfg.bb_pct_b_min, line_dash="dash", line_color="#10b981", row=3, col=1)

    fig_ind.update_layout(height=680, hovermode="x unified", margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig_ind, use_container_width=True)

    st.divider()
    col_a1, col_a2 = st.columns([1.2, 1.0])
    with col_a1:
        st.subheader("✅ Kiểm định tính toàn vẹn mô hình (Audit Checks)")
        for check_name, passed, detail in res["audit_checks"]:
            badge = '<span class="badge-ok">PASS</span>' if passed else '<span class="badge-warn">FAIL</span>'
            st.markdown(f"{badge} **{check_name}** — {detail}", unsafe_allow_html=True)

        st.caption(
            f"Thông tin khối lượng: Có **{res['zero_vol_count']:,}** bản ghi `volume = 0` trong dữ liệu đầu vào "
            f"(đã áp dụng quy tắc không khớp lệnh tại phiên không có giao dịch)."
            if res["has_volume"]
            else "Dữ liệu không có cột Volume — bỏ qua bước kiểm tra phiên không phát sinh giao dịch."
        )

    with col_a2:
        st.subheader("📄 Xem trước dữ liệu chuẩn hóa (20 dòng đầu)")
        st.dataframe(res["data_preview"], use_container_width=True, height=320)


# -----------------------------------------------------------------------------
# TAB 6: EXPORT EXCEL REPORT
# -----------------------------------------------------------------------------
with tab_export:
    st.subheader("📥 Xuất Báo cáo Kết quả (.xlsx & .csv)")
    st.markdown(
        """
        File Excel xuất ra bao gồm đầy đủ các sheet phục vụ báo cáo nghiên cứu:
        `Summary`, `Advanced_Metrics`, `Config`, `Training_Grid`, `Train_Equity`,
        `Test_Equity`, `Equal_Equity`, `Test_Rebalances`, `Test_Trades`, và `Latest_Portfolio`.
        """
    )

    excel_bytes = build_excel_report(
        res=res,
        demo_mode=(source_mode == "demo"),
        initial_cash=float(initial_cash),
        cost_rate=float(cost_rate_pct) / 100.0,
        risk_free_annual=float(risk_free_pct) / 100.0,
    )

    st.download_button(
        label="⬇️ Tải toàn bộ báo cáo Excel (BB_MFI_Portfolio_Results.xlsx)",
        data=excel_bytes,
        file_name="BB_MFI_Portfolio_Results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

    st.markdown("#### Tải nhanh từng bảng dữ liệu (CSV)")
    c_dl1, c_dl2, c_dl3 = st.columns(3)
    with c_dl1:
        st.download_button(
            "📄 Summary.csv",
            data=res["summary"].to_csv().encode("utf-8-sig"),
            file_name="summary_metrics.csv",
            mime="text/csv",
        )
    with c_dl2:
        st.download_button(
            "📄 Test_Equity.csv",
            data=res["test_curve"].to_csv().encode("utf-8-sig"),
            file_name="test_equity_curve.csv",
            mime="text/csv",
        )
    with c_dl3:
        st.download_button(
            "📄 Grid_Search_Training.csv",
            data=res["grid_results"].to_csv(index=False).encode("utf-8-sig"),
            file_name="grid_search_training.csv",
            mime="text/csv",
        )

st.divider()
st.caption(
    "⚠️ **Lưu ý miễn trừ trách nhiệm:** Ứng dụng mô phỏng số lượng phân số và giá điều chỉnh, "
    "chưa mô phỏng đầy đủ lô chẵn, thanh khoản sổ lệnh, biên độ trần/sàn, thuế riêng và chu kỳ thanh toán T+2.5. "
    "Kết quả chỉ phục vụ mục đích nghiên cứu định lượng, không phải khuyến nghị đầu tư."
)
