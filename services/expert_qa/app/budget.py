"""Persistent daily API-cost budget accounting.

This module is intentionally independent from the model client.  It uses one
short-lived SQLite connection per operation and ``BEGIN IMMEDIATE`` for every
state transition, so reservations are atomic across threads, processes, and
service restarts on a single host.

Money is stored as integer micro-CNY (1 CNY = 1,000,000 micro-CNY). Prices are
configured in CNY per million tokens, which means ``tokens * price`` is already
the exact Decimal amount in micro-CNY before conservative ceiling rounding.
"""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, time as datetime_time, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Mapping
import uuid
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


MICRO_CNY_PER_CNY = Decimal("1000000")
DEFAULT_DAILY_BUDGET_CNY = Decimal("50")
DEFAULT_TIMEZONE_NAME = "Asia/Shanghai"
DEFAULT_INPUT_OVERHEAD_TOKENS = 256
SCHEMA_VERSION = "1"


class BudgetError(Exception):
    """Base class for budget failures."""


class BudgetConfigurationError(BudgetError):
    """Budget settings are invalid or unsafe."""


class MissingPriceError(BudgetConfigurationError):
    """No positive input/output price is configured for a model."""


class BudgetUnavailableError(BudgetError):
    """The persistent budget ledger could not be read or updated safely."""


class BudgetExceededError(BudgetError):
    """An atomic reservation would exceed the configured daily limit."""

    def __init__(
        self,
        *,
        requested_micros: int,
        remaining_micros: int,
        budget_day: str,
        next_reset_at: datetime,
    ):
        super().__init__(
            "Daily API budget is exhausted for "
            f"{budget_day}; requested {requested_micros} micro-CNY with "
            f"{remaining_micros} micro-CNY remaining"
        )
        self.requested_micros = requested_micros
        self.remaining_micros = remaining_micros
        self.budget_day = budget_day
        self.next_reset_at = next_reset_at


class ReservationStateError(BudgetError):
    """A finalized reservation received a conflicting state transition."""


class ReservationNotFoundError(BudgetError):
    """The requested reservation does not exist."""


@dataclass(frozen=True)
class ModelPrice:
    input_cny_per_million_tokens: Decimal
    output_cny_per_million_tokens: Decimal

    def __post_init__(self):
        input_price = _positive_decimal(
            "input token price", self.input_cny_per_million_tokens
        )
        output_price = _positive_decimal(
            "output token price", self.output_cny_per_million_tokens
        )
        object.__setattr__(self, "input_cny_per_million_tokens", input_price)
        object.__setattr__(self, "output_cny_per_million_tokens", output_price)


@dataclass(frozen=True)
class BudgetConfig:
    enabled: bool
    daily_budget_micros: int
    timezone_name: str
    database_path: Path
    default_price: ModelPrice | None = None
    model_prices: Mapping[str, ModelPrice] | None = None
    sqlite_timeout_seconds: float = 30.0

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None):
        env = os.environ if environment is None else environment
        enabled = _parse_boolean(
            "ATNP_API_BUDGET_ENABLED",
            env.get("ATNP_API_BUDGET_ENABLED", "false"),
        )
        daily_budget = _positive_decimal(
            "ATNP_API_DAILY_BUDGET_CNY",
            env.get(
                "ATNP_API_DAILY_BUDGET_CNY",
                str(DEFAULT_DAILY_BUDGET_CNY),
            ),
        )
        daily_budget_micros = _cny_to_micros(daily_budget)
        timezone_name = env.get(
            "ATNP_API_BUDGET_TIMEZONE", DEFAULT_TIMEZONE_NAME
        ).strip()
        if not timezone_name:
            raise BudgetConfigurationError(
                "ATNP_API_BUDGET_TIMEZONE cannot be empty"
            )
        default_path = Path(__file__).resolve().parent.parent / "data" / "api_budget.sqlite3"
        database_path = Path(
            env.get("ATNP_API_BUDGET_DB", str(default_path))
        ).expanduser()

        input_value = env.get(
            "ATNP_API_INPUT_PRICE_CNY_PER_MILLION_TOKENS", ""
        ).strip()
        output_value = env.get(
            "ATNP_API_OUTPUT_PRICE_CNY_PER_MILLION_TOKENS", ""
        ).strip()
        default_price = None
        if input_value or output_value:
            if not input_value or not output_value:
                raise BudgetConfigurationError(
                    "Both default input and output token prices are required"
                )
            default_price = ModelPrice(input_value, output_value)

        model_prices = _parse_model_prices(
            env.get("ATNP_API_MODEL_PRICES_JSON", "")
        )
        return cls(
            enabled=enabled,
            daily_budget_micros=daily_budget_micros,
            timezone_name=timezone_name,
            database_path=database_path,
            default_price=default_price,
            model_prices=model_prices,
        )


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    budget_day: str
    model: str
    status: str
    reserved_input_tokens: int
    reserved_output_tokens: int
    reserved_micros: int
    charged_micros: int
    actual_input_tokens: int | None
    actual_output_tokens: int | None
    outcome: str | None
    created_at: str
    updated_at: str

    @property
    def reserved_cny(self):
        return _micros_to_cny(self.reserved_micros)

    @property
    def charged_cny(self):
        return _micros_to_cny(self.charged_micros)


@dataclass(frozen=True)
class BudgetStatus:
    enabled: bool
    budget_day: str
    daily_budget_micros: int
    consumed_micros: int
    reserved_micros: int
    remaining_micros: int
    overspent_micros: int
    next_reset_at: datetime

    @property
    def daily_budget_cny(self):
        return _micros_to_cny(self.daily_budget_micros)

    @property
    def consumed_cny(self):
        return _micros_to_cny(self.consumed_micros)

    @property
    def reserved_cny(self):
        return _micros_to_cny(self.reserved_micros)

    @property
    def remaining_cny(self):
        return _micros_to_cny(self.remaining_micros)


def _positive_decimal(name: str, value: Any) -> Decimal:
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise BudgetConfigurationError(f"{name} must be a positive number") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise BudgetConfigurationError(f"{name} must be a positive number")
    return parsed


def _parse_boolean(name: str, value: Any) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise BudgetConfigurationError(f"{name} must be true or false")


def _cny_to_micros(value: Decimal) -> int:
    micros = (value * MICRO_CNY_PER_CNY).to_integral_value(
        rounding=ROUND_FLOOR
    )
    if micros < 1:
        raise BudgetConfigurationError(
            "Daily budget must be at least one micro-CNY"
        )
    return int(micros)


def _micros_to_cny(value: int) -> Decimal:
    return Decimal(value) / MICRO_CNY_PER_CNY


def _token_count(name: str, value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def calculate_cost_micros(
    input_tokens: int,
    output_tokens: int,
    price: ModelPrice,
) -> int:
    """Calculate a conservative integer micro-CNY cost."""
    input_tokens = _token_count("input_tokens", input_tokens)
    output_tokens = _token_count("output_tokens", output_tokens)
    cost = (
        Decimal(input_tokens) * price.input_cny_per_million_tokens
        + Decimal(output_tokens) * price.output_cny_per_million_tokens
    )
    return int(cost.to_integral_value(rounding=ROUND_CEILING))


def conservative_input_token_estimate(
    text: str,
    overhead_tokens: int = DEFAULT_INPUT_OVERHEAD_TOKENS,
) -> int:
    """Return a tokenizer-independent upper estimate for one text prompt.

    A byte-level tokenizer cannot emit more content tokens than UTF-8 bytes.
    Fixed overhead conservatively covers the chat message wrapper and provider
    formatting without importing a vendor tokenizer.
    """
    if not isinstance(text, str) or not text:
        raise ValueError("text must be a nonempty string")
    overhead_tokens = _token_count("overhead_tokens", overhead_tokens)
    return len(text.encode("utf-8")) + overhead_tokens


def _parse_model_prices(raw: str) -> dict[str, ModelPrice]:
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise BudgetConfigurationError(
            "ATNP_API_MODEL_PRICES_JSON must be valid JSON"
        ) from exc
    if not isinstance(data, dict):
        raise BudgetConfigurationError(
            "ATNP_API_MODEL_PRICES_JSON must be a JSON object"
        )
    prices = {}
    for model, values in data.items():
        if not isinstance(model, str) or not model.strip() or not isinstance(values, dict):
            raise BudgetConfigurationError("Invalid model price entry")
        input_value = values.get(
            "input_cny_per_million_tokens", values.get("input")
        )
        output_value = values.get(
            "output_cny_per_million_tokens", values.get("output")
        )
        if input_value is None or output_value is None:
            raise BudgetConfigurationError(
                f"Model '{model}' requires input and output prices"
            )
        prices[model.strip()] = ModelPrice(input_value, output_value)
    return prices


def _load_timezone(name: str):
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise BudgetConfigurationError(
            f"Timezone data for '{name}' is unavailable; install the tzdata "
            "package on Windows or provide system IANA timezone data"
        ) from exc


class BudgetManager:
    """Atomic persistent manager for one shared daily API budget."""

    def __init__(
        self,
        config: BudgetConfig,
        *,
        timezone_info=None,
        clock=None,
    ):
        if config.daily_budget_micros < 1:
            raise BudgetConfigurationError(
                "daily_budget_micros must be a positive integer"
            )
        if config.sqlite_timeout_seconds <= 0:
            raise BudgetConfigurationError(
                "sqlite_timeout_seconds must be positive"
            )
        self.config = config
        self.timezone = timezone_info or _load_timezone(config.timezone_name)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.model_prices = dict(config.model_prices or {})
        if config.enabled:
            self._initialize_database()

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
        **kwargs,
    ):
        return cls(BudgetConfig.from_environment(environment), **kwargs)

    def _connect(self):
        connection = sqlite3.connect(
            str(self.config.database_path),
            timeout=self.config.sqlite_timeout_seconds,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        busy_timeout_ms = round(self.config.sqlite_timeout_seconds * 1000)
        connection.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def _initialize_database(self):
        path = self.config.database_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS budget_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS budget_days (
                    budget_day TEXT PRIMARY KEY,
                    limit_micros INTEGER NOT NULL CHECK (limit_micros > 0),
                    timezone_name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS budget_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    budget_day TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('reserved', 'settled', 'conservative', 'released')
                    ),
                    reserved_input_tokens INTEGER NOT NULL CHECK (reserved_input_tokens >= 0),
                    reserved_output_tokens INTEGER NOT NULL CHECK (reserved_output_tokens >= 0),
                    reserved_micros INTEGER NOT NULL CHECK (reserved_micros >= 0),
                    charged_micros INTEGER NOT NULL DEFAULT 0 CHECK (charged_micros >= 0),
                    actual_input_tokens INTEGER,
                    actual_output_tokens INTEGER,
                    input_price TEXT NOT NULL,
                    output_price TEXT NOT NULL,
                    outcome TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (budget_day) REFERENCES budget_days(budget_day)
                );
                CREATE INDEX IF NOT EXISTS budget_reservations_day_status
                    ON budget_reservations (budget_day, status);
                """
            )
            connection.execute(
                """INSERT OR IGNORE INTO budget_metadata (key, value)
                   VALUES ('schema_version', ?)""",
                (SCHEMA_VERSION,),
            )
            row = connection.execute(
                "SELECT value FROM budget_metadata WHERE key = 'schema_version'"
            ).fetchone()
            if row["value"] != SCHEMA_VERSION:
                raise BudgetConfigurationError(
                    "Unsupported API budget database schema version"
                )

    def _local_now(self, now=None):
        moment = self.clock() if now is None else now
        if not isinstance(moment, datetime) or moment.tzinfo is None:
            raise BudgetConfigurationError(
                "Budget clock must return a timezone-aware datetime"
            )
        return moment.astimezone(self.timezone)

    def _period(self, now=None):
        local_now = self._local_now(now)
        budget_day = local_now.date().isoformat()
        tomorrow = local_now.date() + timedelta(days=1)
        next_reset = datetime.combine(
            tomorrow, datetime_time.min, tzinfo=self.timezone
        )
        return local_now, budget_day, next_reset

    def _price_for(self, model: str) -> ModelPrice:
        model = str(model or "").strip()
        if not model:
            raise ValueError("model cannot be empty")
        price = self.model_prices.get(model) or self.config.default_price
        if price is None:
            raise MissingPriceError(
                f"No valid API token price is configured for model '{model}'"
            )
        return price

    def _ensure_day(self, connection, budget_day, created_at):
        row = connection.execute(
            "SELECT limit_micros, timezone_name FROM budget_days WHERE budget_day = ?",
            (budget_day,),
        ).fetchone()
        if row is None:
            connection.execute(
                """INSERT INTO budget_days
                   (budget_day, limit_micros, timezone_name, created_at)
                   VALUES (?, ?, ?, ?)""",
                (
                    budget_day,
                    self.config.daily_budget_micros,
                    self.config.timezone_name,
                    created_at,
                ),
            )
            return
        if (
            row["limit_micros"] != self.config.daily_budget_micros
            or row["timezone_name"] != self.config.timezone_name
        ):
            raise BudgetConfigurationError(
                "Budget limit or timezone differs from the existing daily ledger"
            )

    @staticmethod
    def _totals(connection, budget_day):
        row = connection.execute(
            """SELECT
                   COALESCE(SUM(charged_micros), 0) AS consumed,
                   COALESCE(SUM(CASE WHEN status = 'reserved'
                                     THEN reserved_micros ELSE 0 END), 0) AS reserved
               FROM budget_reservations
               WHERE budget_day = ?""",
            (budget_day,),
        ).fetchone()
        return int(row["consumed"]), int(row["reserved"])

    @staticmethod
    def _reservation_from_row(row):
        return Reservation(
            reservation_id=row["reservation_id"],
            budget_day=row["budget_day"],
            model=row["model"],
            status=row["status"],
            reserved_input_tokens=row["reserved_input_tokens"],
            reserved_output_tokens=row["reserved_output_tokens"],
            reserved_micros=row["reserved_micros"],
            charged_micros=row["charged_micros"],
            actual_input_tokens=row["actual_input_tokens"],
            actual_output_tokens=row["actual_output_tokens"],
            outcome=row["outcome"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def reserve_for_call(
        self,
        *,
        model: str,
        prompt: str,
        max_output_tokens: int,
        reservation_id: str | None = None,
        now=None,
    ) -> Reservation | None:
        input_tokens = conservative_input_token_estimate(prompt)
        return self.reserve_tokens(
            model=model,
            estimated_input_tokens=input_tokens,
            max_output_tokens=max_output_tokens,
            reservation_id=reservation_id,
            now=now,
        )

    def reserve_tokens(
        self,
        *,
        model: str,
        estimated_input_tokens: int,
        max_output_tokens: int,
        reservation_id: str | None = None,
        now=None,
    ) -> Reservation | None:
        """Atomically reserve the worst-case configured cost for one call."""
        if not self.config.enabled:
            return None
        estimated_input_tokens = _token_count(
            "estimated_input_tokens", estimated_input_tokens
        )
        max_output_tokens = _token_count(
            "max_output_tokens", max_output_tokens
        )
        if estimated_input_tokens + max_output_tokens < 1:
            raise ValueError("A reservation must include at least one token")
        model = str(model or "").strip()
        price = self._price_for(model)
        reserved_micros = calculate_cost_micros(
            estimated_input_tokens, max_output_tokens, price
        )
        reservation_id = reservation_id or uuid.uuid4().hex
        if not isinstance(reservation_id, str) or not reservation_id.strip():
            raise ValueError("reservation_id must be a nonempty string")
        reservation_id = reservation_id.strip()
        local_now, budget_day, next_reset = self._period(now)
        timestamp = local_now.astimezone(timezone.utc).isoformat()

        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                existing = connection.execute(
                    "SELECT * FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["model"] != model
                        or existing["reserved_input_tokens"] != estimated_input_tokens
                        or existing["reserved_output_tokens"] != max_output_tokens
                    ):
                        raise ReservationStateError(
                            "Reservation ID was reused with different call parameters"
                        )
                    connection.commit()
                    return self._reservation_from_row(existing)

                self._ensure_day(connection, budget_day, timestamp)
                consumed, pending = self._totals(connection, budget_day)
                remaining = max(
                    0,
                    self.config.daily_budget_micros - consumed - pending,
                )
                if reserved_micros > remaining:
                    raise BudgetExceededError(
                        requested_micros=reserved_micros,
                        remaining_micros=remaining,
                        budget_day=budget_day,
                        next_reset_at=next_reset,
                    )
                connection.execute(
                    """INSERT INTO budget_reservations (
                           reservation_id, budget_day, model, status,
                           reserved_input_tokens, reserved_output_tokens,
                           reserved_micros, charged_micros,
                           actual_input_tokens, actual_output_tokens,
                           input_price, output_price, outcome,
                           created_at, updated_at
                       ) VALUES (?, ?, ?, 'reserved', ?, ?, ?, 0,
                                 NULL, NULL, ?, ?, NULL, ?, ?)""",
                    (
                        reservation_id,
                        budget_day,
                        model,
                        estimated_input_tokens,
                        max_output_tokens,
                        reserved_micros,
                        str(price.input_cny_per_million_tokens),
                        str(price.output_cny_per_million_tokens),
                        timestamp,
                        timestamp,
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                connection.commit()
                return self._reservation_from_row(row)
            except BaseException:
                connection.rollback()
                raise

    def get_reservation(self, reservation_id: str) -> Reservation:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM budget_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
        if row is None:
            raise ReservationNotFoundError(reservation_id)
        return self._reservation_from_row(row)

    def settle(
        self,
        reservation_id: str | None,
        usage: Mapping[str, Any] | None,
        *,
        outcome: str = "success",
        now=None,
    ) -> Reservation | None:
        """Settle from usage, or charge the full reserve when usage is absent."""
        if not self.config.enabled or reservation_id is None:
            return None
        local_now = self._local_now(now)
        timestamp = local_now.astimezone(timezone.utc).isoformat()
        usage_tokens = self._usage_tokens(usage)

        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT * FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                if row is None:
                    raise ReservationNotFoundError(reservation_id)
                if row["status"] in {"settled", "conservative"}:
                    connection.commit()
                    return self._reservation_from_row(row)
                if row["status"] == "released":
                    raise ReservationStateError(
                        "A released reservation cannot be settled"
                    )

                actual_input = actual_output = None
                if usage_tokens is None:
                    status = "conservative"
                    charged_micros = row["reserved_micros"]
                else:
                    actual_input, actual_output = usage_tokens
                    status = "settled"
                    price = ModelPrice(
                        Decimal(row["input_price"]),
                        Decimal(row["output_price"]),
                    )
                    charged_micros = calculate_cost_micros(
                        actual_input, actual_output, price
                    )
                recorded_outcome = str(outcome or status)
                if charged_micros > row["reserved_micros"]:
                    recorded_outcome += "_actual_exceeded_reservation"
                connection.execute(
                    """UPDATE budget_reservations
                       SET status = ?, charged_micros = ?,
                           actual_input_tokens = ?, actual_output_tokens = ?,
                           outcome = ?, updated_at = ?
                       WHERE reservation_id = ? AND status = 'reserved'""",
                    (
                        status,
                        charged_micros,
                        actual_input,
                        actual_output,
                        recorded_outcome,
                        timestamp,
                        reservation_id,
                    ),
                )
                updated = connection.execute(
                    "SELECT * FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                connection.commit()
                return self._reservation_from_row(updated)
            except BaseException:
                connection.rollback()
                raise

    def settle_uncertain(
        self,
        reservation_id: str | None,
        *,
        outcome: str = "usage_unavailable",
        now=None,
    ) -> Reservation | None:
        """Conservatively charge a call that may have reached the provider."""
        return self.settle(
            reservation_id, None, outcome=outcome, now=now
        )

    def release(
        self,
        reservation_id: str | None,
        *,
        outcome: str = "not_sent",
        now=None,
    ) -> Reservation | None:
        """Release only when the caller knows the provider was not invoked."""
        if not self.config.enabled or reservation_id is None:
            return None
        local_now = self._local_now(now)
        timestamp = local_now.astimezone(timezone.utc).isoformat()
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT * FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                if row is None:
                    raise ReservationNotFoundError(reservation_id)
                if row["status"] == "released":
                    connection.commit()
                    return self._reservation_from_row(row)
                if row["status"] != "reserved":
                    raise ReservationStateError(
                        "A charged reservation cannot be released"
                    )
                connection.execute(
                    """UPDATE budget_reservations
                       SET status = 'released', charged_micros = 0,
                           outcome = ?, updated_at = ?
                       WHERE reservation_id = ? AND status = 'reserved'""",
                    (str(outcome or "not_sent"), timestamp, reservation_id),
                )
                updated = connection.execute(
                    "SELECT * FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                connection.commit()
                return self._reservation_from_row(updated)
            except BaseException:
                connection.rollback()
                raise

    @staticmethod
    def _usage_tokens(usage):
        if not isinstance(usage, Mapping):
            return None
        input_value = usage.get("prompt_tokens", usage.get("input_tokens"))
        output_value = usage.get(
            "completion_tokens", usage.get("output_tokens")
        )
        if (
            type(input_value) is not int
            or input_value < 0
            or type(output_value) is not int
            or output_value < 0
        ):
            return None
        return input_value, output_value

    def status(self, *, now=None) -> BudgetStatus:
        _, budget_day, next_reset = self._period(now)
        consumed = reserved = 0
        if self.config.enabled:
            with closing(self._connect()) as connection:
                consumed, reserved = self._totals(connection, budget_day)
        available = self.config.daily_budget_micros - consumed - reserved
        return BudgetStatus(
            enabled=self.config.enabled,
            budget_day=budget_day,
            daily_budget_micros=self.config.daily_budget_micros,
            consumed_micros=consumed,
            reserved_micros=reserved,
            remaining_micros=max(0, available),
            overspent_micros=max(0, -available),
            next_reset_at=next_reset,
        )
