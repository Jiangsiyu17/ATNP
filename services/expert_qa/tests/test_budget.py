"""Unit tests for persistent API budget accounting; no network is used."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import multiprocessing
from pathlib import Path
import tempfile
import threading
import unittest

from services.expert_qa.app.budget import (
    BudgetConfig,
    BudgetConfigurationError,
    BudgetExceededError,
    BudgetManager,
    MissingPriceError,
    ModelPrice,
    ReservationStateError,
    calculate_cost_micros,
    conservative_input_token_estimate,
)


SHANGHAI_FIXED = timezone(timedelta(hours=8), "Asia/Shanghai")
MODEL = "mock-model"


def make_config(
    database_path,
    *,
    budget_micros=50_000_000,
    price=None,
    enabled=True,
    model_prices=None,
):
    return BudgetConfig(
        enabled=enabled,
        daily_budget_micros=budget_micros,
        timezone_name="Asia/Shanghai",
        database_path=Path(database_path),
        default_price=price,
        model_prices=model_prices or {},
        sqlite_timeout_seconds=10,
    )


def process_reserve_worker(database_path, start_event, result_queue, index):
    """Spawn-safe worker used by the process concurrency test."""
    try:
        manager = BudgetManager(
            make_config(
                database_path,
                budget_micros=10,
                price=ModelPrice("1", "1"),
            ),
            timezone_info=SHANGHAI_FIXED,
        )
        start_event.wait(10)
        manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=1,
            max_output_tokens=1,
            reservation_id=f"process-{index}",
        )
        result_queue.put("reserved")
    except BudgetExceededError:
        result_queue.put("exhausted")
    except BaseException as exc:
        result_queue.put(f"error:{type(exc).__name__}:{exc}")


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.database_path = Path(self.temporary_directory.name) / "budget.sqlite3"

    def manager(self, *, budget_micros=50_000_000, price=None, **kwargs):
        price = price or ModelPrice("2", "6")
        return BudgetManager(
            make_config(
                self.database_path,
                budget_micros=budget_micros,
                price=price,
                **kwargs,
            ),
            timezone_info=SHANGHAI_FIXED,
        )

    def test_normal_cost_calculation_uses_decimal_and_micro_cny(self):
        price = ModelPrice(Decimal("2"), Decimal("6"))
        self.assertEqual(
            calculate_cost_micros(1_000_000, 500_000, price),
            5_000_000,
        )
        self.assertEqual(
            calculate_cost_micros(1, 0, ModelPrice("0.1", "0.1")),
            1,
        )
        self.assertGreaterEqual(
            conservative_input_token_estimate("中A"),
            len("中A".encode("utf-8")),
        )

    def test_budget_boundary_allows_exact_reservation_then_rejects_more(self):
        manager = self.manager(
            budget_micros=10, price=ModelPrice("1", "1")
        )
        reservation = manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=5,
            max_output_tokens=5,
        )
        self.assertEqual(reservation.reserved_micros, 10)
        status = manager.status()
        self.assertEqual(status.reserved_micros, 10)
        self.assertEqual(status.remaining_micros, 0)
        with self.assertRaises(BudgetExceededError) as raised:
            manager.reserve_tokens(
                model=MODEL,
                estimated_input_tokens=1,
                max_output_tokens=0,
            )
        self.assertEqual(raised.exception.remaining_micros, 0)

    def test_insufficient_budget_does_not_create_reservation(self):
        manager = self.manager(
            budget_micros=3, price=ModelPrice("2", "2")
        )
        with self.assertRaises(BudgetExceededError):
            manager.reserve_tokens(
                model=MODEL,
                estimated_input_tokens=1,
                max_output_tokens=1,
                reservation_id="too-expensive",
            )
        self.assertEqual(manager.status().reserved_micros, 0)

    def test_multithreaded_reservations_are_atomic(self):
        manager = self.manager(
            budget_micros=10, price=ModelPrice("1", "1")
        )
        barrier = threading.Barrier(12)
        results = []
        lock = threading.Lock()

        def reserve(index):
            barrier.wait()
            try:
                manager.reserve_tokens(
                    model=MODEL,
                    estimated_input_tokens=1,
                    max_output_tokens=1,
                    reservation_id=f"thread-{index}",
                )
                result = "reserved"
            except BudgetExceededError:
                result = "exhausted"
            except BaseException as exc:
                result = f"error:{type(exc).__name__}"
            with lock:
                results.append(result)

        threads = [threading.Thread(target=reserve, args=(i,)) for i in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)

        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(results.count("reserved"), 5)
        self.assertEqual(results.count("exhausted"), 7)
        self.assertFalse(any(result.startswith("error:") for result in results))
        self.assertEqual(manager.status().reserved_micros, 10)

    def test_multiprocess_reservations_are_atomic(self):
        manager = self.manager(
            budget_micros=10, price=ModelPrice("1", "1")
        )
        context = multiprocessing.get_context("spawn")
        start_event = context.Event()
        result_queue = context.Queue()
        processes = [
            context.Process(
                target=process_reserve_worker,
                args=(str(self.database_path), start_event, result_queue, i),
            )
            for i in range(8)
        ]
        for process in processes:
            process.start()
        start_event.set()
        results = [result_queue.get(timeout=20) for _ in processes]
        for process in processes:
            process.join(20)

        self.assertFalse(any(process.is_alive() for process in processes))
        self.assertEqual(results.count("reserved"), 5)
        self.assertEqual(results.count("exhausted"), 3)
        self.assertFalse(any(result.startswith("error:") for result in results))
        self.assertEqual(manager.status().reserved_micros, 10)

    def test_actual_usage_settlement_releases_unused_reserve(self):
        manager = self.manager(price=ModelPrice("2", "4"))
        reservation = manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=100,
            max_output_tokens=100,
        )
        self.assertEqual(reservation.reserved_micros, 600)

        settled = manager.settle(
            reservation.reservation_id,
            {"prompt_tokens": 50, "completion_tokens": 20},
        )
        self.assertEqual(settled.status, "settled")
        self.assertEqual(settled.charged_micros, 180)
        status = manager.status()
        self.assertEqual(status.consumed_micros, 180)
        self.assertEqual(status.reserved_micros, 0)

    def test_release_is_idempotent_and_restores_available_budget(self):
        manager = self.manager()
        reservation = manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=10,
            max_output_tokens=10,
        )
        released = manager.release(reservation.reservation_id)
        released_again = manager.release(reservation.reservation_id)
        self.assertEqual(released.status, "released")
        self.assertEqual(released_again, released)
        self.assertEqual(manager.status().reserved_micros, 0)
        with self.assertRaises(ReservationStateError):
            manager.settle(
                reservation.reservation_id,
                {"prompt_tokens": 1, "completion_tokens": 1},
            )

    def test_missing_usage_timeout_and_cancellation_charge_full_reserve(self):
        manager = self.manager(price=ModelPrice("1", "1"))
        outcomes = (
            "usage_missing",
            "usage_incomplete",
            "network_timeout",
            "cancelled_after_send",
        )
        reservations = [
            manager.reserve_tokens(
                model=MODEL,
                estimated_input_tokens=10,
                max_output_tokens=10,
            )
            for _ in outcomes
        ]
        for index, (reservation, outcome) in enumerate(zip(reservations, outcomes)):
            if index == 1:
                settled = manager.settle(
                    reservation.reservation_id,
                    {"prompt_tokens": 5},
                    outcome=outcome,
                )
            else:
                settled = manager.settle_uncertain(
                    reservation.reservation_id, outcome=outcome
                )
            self.assertEqual(settled.status, "conservative")
            self.assertEqual(settled.charged_micros, 20)
            self.assertEqual(settled.outcome, outcome)
        self.assertEqual(manager.status().consumed_micros, 80)

    def test_disabled_budget_is_a_noop_and_does_not_create_database(self):
        manager = BudgetManager(
            make_config(
                self.database_path,
                enabled=False,
                price=None,
            ),
            timezone_info=SHANGHAI_FIXED,
        )
        reservation = manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=1,
            max_output_tokens=1,
        )
        self.assertIsNone(reservation)
        self.assertFalse(self.database_path.exists())
        status = manager.status()
        self.assertFalse(status.enabled)
        self.assertEqual(status.consumed_micros, 0)
        self.assertEqual(status.reserved_micros, 0)

    def test_duplicate_settlement_is_idempotent(self):
        manager = self.manager(price=ModelPrice("1", "1"))
        reservation = manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=10,
            max_output_tokens=10,
        )
        first = manager.settle(
            reservation.reservation_id,
            {"prompt_tokens": 4, "completion_tokens": 3},
        )
        second = manager.settle(
            reservation.reservation_id,
            {"prompt_tokens": 999, "completion_tokens": 999},
        )
        self.assertEqual(first, second)
        self.assertEqual(manager.status().consumed_micros, 7)

    def test_actual_cost_above_reserve_is_recorded_and_reported(self):
        manager = self.manager(
            budget_micros=10, price=ModelPrice("1", "1")
        )
        reservation = manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=1,
            max_output_tokens=1,
        )
        settled = manager.settle(
            reservation.reservation_id,
            {"prompt_tokens": 10, "completion_tokens": 10},
        )
        self.assertEqual(settled.charged_micros, 20)
        status = manager.status()
        self.assertEqual(status.remaining_micros, 0)
        self.assertEqual(status.overspent_micros, 10)

    def test_restart_recovers_pending_reservations(self):
        first_manager = self.manager(price=ModelPrice("1", "1"))
        reservation = first_manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=12,
            max_output_tokens=8,
        )
        second_manager = self.manager(price=ModelPrice("1", "1"))
        recovered = second_manager.get_reservation(reservation.reservation_id)
        self.assertEqual(recovered.status, "reserved")
        self.assertEqual(second_manager.status().reserved_micros, 20)
        conservative = second_manager.settle_uncertain(
            reservation.reservation_id,
            outcome="recovered_after_restart",
        )
        self.assertEqual(conservative.status, "conservative")

    def test_beijing_midnight_starts_new_period_without_deleting_history(self):
        manager = self.manager(price=ModelPrice("1", "1"))
        before_midnight = datetime(2026, 12, 8, 15, 59, tzinfo=timezone.utc)
        after_midnight = datetime(2026, 12, 8, 16, 1, tzinfo=timezone.utc)
        reservation = manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=10,
            max_output_tokens=10,
            now=before_midnight,
        )
        old_status = manager.status(now=before_midnight)
        new_status = manager.status(now=after_midnight)
        self.assertEqual(old_status.budget_day, "2026-12-08")
        self.assertEqual(old_status.reserved_micros, 20)
        self.assertEqual(new_status.budget_day, "2026-12-09")
        self.assertEqual(new_status.reserved_micros, 0)
        self.assertEqual(new_status.consumed_micros, 0)
        self.assertEqual(new_status.next_reset_at.utcoffset(), timedelta(hours=8))

        manager.settle_uncertain(
            reservation.reservation_id,
            outcome="cross_day_completion",
            now=after_midnight,
        )
        self.assertEqual(manager.status(now=after_midnight).consumed_micros, 0)
        self.assertEqual(manager.status(now=before_midnight).consumed_micros, 20)
        self.assertEqual(
            manager.get_reservation(reservation.reservation_id).budget_day,
            "2026-12-08",
        )

    def test_missing_price_configuration_rejects_reservation(self):
        environment = {
            "ATNP_API_BUDGET_ENABLED": "true",
            "ATNP_API_DAILY_BUDGET_CNY": "50",
            "ATNP_API_BUDGET_TIMEZONE": "Asia/Shanghai",
            "ATNP_API_BUDGET_DB": str(self.database_path),
        }
        manager = BudgetManager.from_environment(
            environment, timezone_info=SHANGHAI_FIXED
        )
        with self.assertRaises(MissingPriceError):
            manager.reserve_tokens(
                model=MODEL,
                estimated_input_tokens=1,
                max_output_tokens=1,
            )

    def test_model_specific_price_configuration_is_supported(self):
        environment = {
            "ATNP_API_BUDGET_ENABLED": "true",
            "ATNP_API_DAILY_BUDGET_CNY": "50",
            "ATNP_API_BUDGET_DB": str(self.database_path),
            "ATNP_API_MODEL_PRICES_JSON": (
                '{"mock-model":{"input":"1.5","output":"3.25"}}'
            ),
        }
        manager = BudgetManager.from_environment(
            environment, timezone_info=SHANGHAI_FIXED
        )
        reservation = manager.reserve_tokens(
            model=MODEL,
            estimated_input_tokens=2,
            max_output_tokens=2,
        )
        self.assertEqual(reservation.reserved_micros, 10)

    def test_missing_timezone_data_is_an_explicit_configuration_error(self):
        config = make_config(
            self.database_path,
            price=ModelPrice("1", "1"),
        )
        config = BudgetConfig(
            enabled=config.enabled,
            daily_budget_micros=config.daily_budget_micros,
            timezone_name="Invalid/Timezone",
            database_path=config.database_path,
            default_price=config.default_price,
            model_prices=config.model_prices,
        )
        with self.assertRaises(BudgetConfigurationError):
            BudgetManager(config)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    unittest.main()
