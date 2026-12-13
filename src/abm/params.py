"""Model parameters. Baseline values; calibrated values are loaded from results/calibration.json."""
import json
from dataclasses import dataclass, field, replace, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_FILE = ROOT / "results" / "calibration.json"


@dataclass(frozen=True)
class Params:
    n_fund: int = 60
    n_chart: int = 60
    n_noise: int = 50
    n_dealer: int = 30

    T: int = 1500
    burn_in: int = 250
    dt: float = 1.0 / 252.0

    # fundamental value: Heston (estimated from S&P 500 / VIX)
    mu: float = 0.08
    kappa: float = 5.0
    theta: float = 0.03
    xi: float = 0.5
    rho: float = -0.7

    # fundamentalists: order = a_i (f - p), a_i = a * U(0.5, 1.5)
    fund_strength: float = 1.0
    # noise traders: order = sigma_n * N(0, 1)
    noise_sd: float = 0.15
    # chartists: order = c_i tanh(beta * mean return over L_i days / daily sigma), c_i = c * U(0.5, 1.5)
    chart_strength: float = 0.01
    chart_beta: float = 1.0
    chart_window_min: int = 5
    chart_window_max: int = 60

    # dealers
    book: str = "neutral"  # "short", "neutral" or "long"
    open_interest: float = 0.003  # straddles held by all dealers together, per agent
    strikes: tuple = (0.95, 1.00, 1.05)  # moneyness at issue
    maturity_days: int = 21
    tc: float = 0.0  # Leland proportional transaction cost k
    ewma_lambda: float = 0.94  # RiskMetrics
    sigma_floor: float = 0.05

    @property
    def n_agents(self) -> int:
        return self.n_fund + self.n_chart + self.n_noise + self.n_dealer

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)


def load_baseline() -> Params:
    """Baseline with the calibrated values, if calibration has been run."""
    p = Params()
    if CALIBRATION_FILE.exists():
        cal = json.loads(CALIBRATION_FILE.read_text())
        p = p.with_(**cal["params"])
    return p
