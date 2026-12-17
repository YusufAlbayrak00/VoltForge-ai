"""VoltForge AI - Kapsamlı Birim ve Uçtan Uca Entegrasyon Testleri.

Test kapsamı:
    1. LoadOptimizer: Sayaç CSV kalibrasyonu, 3x8 / 2x12 / Gece Yasaklı vardiya senaryoları,
       enerji korunumu, active_shifts doğruluğu, çözümsüz (infeasible) dayanıklılığı ve kapasite denetimi.
    2. PricePredictor: Gerçek LightGBM (mock olmadan) 24 saatlik özyinelemeli tahmin ve
       hedef gün zehirleme (99999 TL) veri sızıntısı koruması.
    3. DatabaseManager (:memory:): Fabrika profili CRUD/upsert, COALESCE ile actual_ptf korunumu,
       optimizasyon raporu kayıt/sıralama ve close() bağlantı kapatma güvenliği.
    4. VoltForgePipeline (:memory:): setup_factory -> run_price_forecast -> run_daily_optimization
       uçtan uca entegrasyon testi.
    5. Arayüz Yardımcıları (app.py): Vardiya şablon üretici, grafik ve tablo oluşturucu testleri.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
from typing import Dict, List

import pandas as pd
import pytest

from ai_core.load_optimizer import LoadOptimizer
from ai_core.pipeline import VoltForgePipeline
from ai_core.price_predictor import PricePredictor
import app as dashboard_app
from database.db_manager import DatabaseManager

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
METER_CSV_PATH: Path = PROJECT_ROOT / "data" / "Steel_industry_data.csv"

# Gece ucuz (~1600 TL), sabah ve akşam pik (~3100-3400 TL) tipik 24 saatlik PTF vektörü
SAMPLE_PTF_24H: List[float] = [
    1850.0, 1720.0, 1620.0, 1580.0, 1640.0, 1790.0,
    2180.0, 2680.0, 3020.0, 2940.0, 2650.0, 2480.0,
    2390.0, 2340.0, 2310.0, 2420.0, 2640.0, 2950.0,
    3220.0, 3410.0, 3260.0, 2890.0, 2490.0, 2120.0,
]


def _make_synthetic_ptf_history(end_date_exclusive: str, days: int = 14) -> pd.DataFrame:
    """Gerçek LightGBM testleri için deterministik, saatlik çok günlük PTF geçmişi üretir."""
    end_dt = datetime.strptime(end_date_exclusive, "%Y-%m-%d")
    rows: List[Dict[str, object]] = []
    for day_offset in range(days, 0, -1):
        current_dt = end_dt - timedelta(days=day_offset)
        day_str = current_dt.strftime("%Y-%m-%d")
        weekend_discount = 0.90 if current_dt.weekday() >= 5 else 1.0
        for hour, base_ptf in enumerate(SAMPLE_PTF_24H):
            rows.append(
                {
                    "target_date": day_str,
                    "hour": hour,
                    "ptf_try_mwh": round(base_ptf * weekend_discount + (day_offset % 5) * 12.5, 2),
                }
            )
    return pd.DataFrame(rows)


# ============================================================================
# 1. LoadOptimizer Testleri
# ============================================================================


def test_load_optimizer_calibration_from_steel_csv() -> None:
    """Steel_industry_data.csv üzerinden otomatik güç kalibrasyonunu doğrular."""
    assert METER_CSV_PATH.is_file(), f"Sayaç CSV dosyası bulunamadı: {METER_CSV_PATH}"
    df = pd.read_csv(METER_CSV_PATH)

    optimizer = LoadOptimizer()
    calibrated = optimizer.calibrate_from_meter(df)

    assert calibrated["p_base_kw"] == pytest.approx(34.50, abs=0.15)
    assert calibrated["p_med_net_kw"] == pytest.approx(119.28, abs=0.25)
    assert calibrated["p_max_net_kw"] == pytest.approx(202.56, abs=0.25)


@pytest.mark.parametrize(
    "template_name",
    [
        dashboard_app.SHIFT_TEMPLATE_CLASSIC_3X8,
        dashboard_app.SHIFT_TEMPLATE_HEAVY_2X12,
        dashboard_app.SHIFT_TEMPLATE_NO_NIGHT,
    ],
)
def test_load_optimizer_shift_scenarios_and_energy_conservation(template_name: str) -> None:
    """Klasik 3x8, 2x12 ve Gece Yasaklı senaryolarda enerji korunumunu ve active_shifts'i doğrular."""
    shift_cfg = dashboard_app.build_shift_config(
        template_name=template_name,
        break_hours_per_shift=1,
        max_active_shifts=2,
        night_extra_cost=0.0,
    )
    optimizer = LoadOptimizer(shift_config=shift_cfg)
    report = optimizer.compare_with_baseline(SAMPLE_PTF_24H)

    assert report["optimized_cost_tl"] is not None
    assert report["baseline_cost_tl"] is not None
    assert report["energy_equal"] is True

    # Enerji korunumu: Geleneksel toplam kWh == Optimize toplam kWh
    comp = report["schedule_comparison"]
    assert sum(comp["baseline_load_kw"]) == pytest.approx(
        sum(comp["optimized_load_kw"]), abs=0.05
    )

    # active_shifts ve schedule_details dolu gelmeli
    assert isinstance(report["active_shifts"], list)
    assert len(report["active_shifts"]) >= 1
    assert len(report["schedule_details"]) == 24

    # Gece Yasaklı senaryoda 00:00-08:00 arasında üretim hattı açılmamalı (yalnızca baz yük)
    if template_name == dashboard_app.SHIFT_TEMPLATE_NO_NIGHT:
        for night_hour in range(0, 8):
            assert comp["optimized_load_kw"][night_hour] == pytest.approx(
                optimizer.p_base_kw, abs=0.01
            )
        assert all("YASAK" not in s for s in report["active_shifts"])


def test_load_optimizer_infeasible_returns_none_without_type_error() -> None:
    """Kapasite yetersizliğinde çözümsüz raporun TypeError fırlatmadan None döndürdüğünü doğrular."""
    # Tek aktif 8 saatlik vardiyada (1 saat mola -> net 7 saat) 14 saatlik üretim kotası çözümsüzdür
    shift_cfg = dashboard_app.build_shift_config(
        template_name=dashboard_app.SHIFT_TEMPLATE_CLASSIC_3X8,
        break_hours_per_shift=1,
        max_active_shifts=1,
    )
    optimizer = LoadOptimizer(shift_config=shift_cfg)
    optimizer.req_max_hours = 6
    optimizer.req_med_hours = 8

    report = optimizer.compare_with_baseline(SAMPLE_PTF_24H)

    assert report["optimized_cost_tl"] is None
    assert report["baseline_cost_tl"] is None
    assert report["daily_savings_tl"] is None
    assert report["active_shifts"] == []
    assert report["capacity_check"]["is_feasible"] is False
    assert isinstance(report["capacity_check"]["warning_message"], str)


def test_load_optimizer_validate_capacity() -> None:
    """validate_capacity metodunun yeterli ve yetersiz kapasite hesaplarını doğrular."""
    optimizer = LoadOptimizer()  # 3x8, max_active=2, mola=1 -> net kapasite = 14 saat
    optimizer.req_max_hours = 6
    optimizer.req_med_hours = 8
    ok_check = optimizer.validate_capacity()
    assert ok_check["is_feasible"] is True
    assert ok_check["total_capacity_hours"] == 14
    assert ok_check["required_quota_hours"] == 14
    assert ok_check["slack_hours"] == 0
    assert ok_check["warning_message"] is None

    optimizer.req_max_hours = 8
    optimizer.req_med_hours = 8  # Kota 16 > kapasite 14
    fail_check = optimizer.validate_capacity()
    assert fail_check["is_feasible"] is False
    assert fail_check["slack_hours"] == -2
    assert fail_check["warning_message"] is not None
    assert "yetersiz" in fail_check["warning_message"].lower()


# ============================================================================
# 2. PricePredictor Testleri (Gerçek LightGBM, Mock Yok)
# ============================================================================


def test_price_predictor_real_lightgbm_24h_forecast() -> None:
    """Hiçbir mock kullanmadan gerçek LightGBM ile 24 saatlik özyinelemeli PTF tahminini doğrular."""
    target_date = "2026-10-20"
    history_df = _make_synthetic_ptf_history(target_date, days=14)

    predictor = PricePredictor()
    predictor.train(history_df)
    assert predictor.is_trained is True

    forecast_df = predictor.predict(target_date, historical_df=history_df)
    assert len(forecast_df) == 24
    assert list(forecast_df["hour"]) == list(range(24))
    assert (forecast_df["predicted_ptf_try_mwh"] >= 0.0).all()
    assert forecast_df["predicted_ptf_try_mwh"].isna().sum() == 0


def test_price_predictor_blocks_target_date_poisoning_leakage() -> None:
    """Hedef güne eklenen 99999 TL zehirli verinin predict() aşamasında sızıntı yapmadığını doğrular."""
    target_date = "2026-10-20"
    clean_history = _make_synthetic_ptf_history(target_date, days=14)

    predictor = PricePredictor()
    predictor.train(clean_history)
    clean_preds = predictor.predict(target_date, historical_df=clean_history)[
        "predicted_ptf_try_mwh"
    ].tolist()

    # Geçmiş tablosuna hedef gün ve ertesi gün için 99999 TL zehirli satırlar enjekte et
    poison_rows = pd.DataFrame(
        {
            "target_date": [target_date] * 24 + ["2026-10-21"] * 24,
            "hour": list(range(24)) * 2,
            "ptf_try_mwh": [99999.0] * 48,
        }
    )
    poisoned_history = pd.concat([clean_history, poison_rows], ignore_index=True)

    poisoned_preds = predictor.predict(target_date, historical_df=poisoned_history)[
        "predicted_ptf_try_mwh"
    ].tolist()

    assert poisoned_preds == clean_preds
    assert max(poisoned_preds) < 5000.0


# ============================================================================
# 3. DatabaseManager (:memory:) Testleri
# ============================================================================


def test_database_manager_factory_profile_crud_and_upsert() -> None:
    """Fabrika profili ekleme, ON CONFLICT güncelleme (id korunumu) ve JSON okuma testi."""
    db = DatabaseManager(":memory:")
    try:
        assert db.get_factory_profile("Olmayan_Fabrika") is None

        first_id = db.save_factory_profile("OSB_Demir_Celik", p_base_kw=34.5, req_max_hours=6)
        second_id = db.save_factory_profile("OSB_Demir_Celik", p_base_kw=48.0, req_max_hours=5)

        assert first_id == second_id
        profile = db.get_factory_profile("OSB_Demir_Celik")
        assert profile is not None
        assert profile["p_base_kw"] == pytest.approx(48.0)
        assert profile["req_max_hours"] == 5
        assert isinstance(profile["shift_config"], dict)
        assert "shifts" in profile["shift_config"]
    finally:
        db.close()


def test_database_manager_price_forecasts_coalesce_preserves_actual_ptf() -> None:
    """save_price_forecasts yeniden çağrıldığında COALESCE ile actual_ptf'nin ezilmediğini doğrular."""
    db = DatabaseManager(":memory:")
    try:
        target_date = "2026-10-20"
        morning_preds = [1800.0 + h * 20 for h in range(24)]
        actual_epias = [1900.0 + h * 25 for h in range(24)]
        revised_preds = [1850.0 + h * 20 for h in range(24)]

        assert db.save_price_forecasts(target_date, morning_preds) == 24
        assert db.save_price_forecasts(target_date, morning_preds, actual_prices=actual_epias) == 24
        # actual_prices=None ile tahmin güncellendiğinde mevcut actual_ptf silinmemeli!
        assert db.save_price_forecasts(target_date, revised_preds, actual_prices=None) == 24

        rows = db.get_price_forecasts(target_date)
        assert len(rows) == 24
        assert [r["predicted_ptf"] for r in rows] == revised_preds
        assert [r["actual_ptf"] for r in rows] == actual_epias

        with pytest.raises(ValueError):
            db.save_price_forecasts(target_date, [2000.0] * 23)
    finally:
        db.close()


def test_database_manager_optimization_reports_ordering_and_close() -> None:
    """Optimizasyon raporu kaydı, geçmiş sıralaması ve close() sonrası bağlantı kapanmasını doğrular."""
    db = DatabaseManager(":memory:")
    optimizer = LoadOptimizer()
    report_1 = optimizer.compare_with_baseline(SAMPLE_PTF_24H)
    report_2 = {
        "status": "Infeasible",
        "active_shifts": [],
        "schedule_details": [],
        "capacity_check": {"is_feasible": False, "warning_message": "Kapasite yetersiz"},
        "baseline_cost_tl": None,
        "optimized_cost_tl": None,
        "daily_savings_tl": None,
        "savings_percentage": None,
        "annual_savings_tl": None,
        "total_daily_energy_kwh": None,
        "schedule_comparison": None,
    }

    id_1 = db.save_optimization_report("Daewoo_Steel_OSB", "2026-10-18", report_1)
    id_2 = db.save_optimization_report("Daewoo_Steel_OSB", "2026-10-19", report_2)
    assert id_2 > id_1

    history = db.get_optimization_history("Daewoo_Steel_OSB", limit=10)
    assert [rec["id"] for rec in history] == [id_2, id_1]
    assert history[0]["optimized_cost_tl"] is None
    assert history[1]["details"]["active_shifts"] == report_1["active_shifts"]

    db.close()
    with pytest.raises(sqlite3.ProgrammingError):
        db.get_factory_profile("Daewoo_Steel_OSB")
    assert not Path(":memory:").exists()


# ============================================================================
# 4. VoltForgePipeline Uçtan Uca Entegrasyon Testi (:memory:)
# ============================================================================


def test_voltforge_pipeline_end_to_end_in_memory() -> None:
    """VoltForgePipeline ile setup -> forecast -> optimization akışını uçtan uca doğrular."""
    target_date = "2026-10-22"
    history_df = _make_synthetic_ptf_history(target_date, days=14)

    pipeline = VoltForgePipeline(db_path=":memory:")
    try:
        profile = pipeline.setup_factory(
            factory_name="Daewoo_Steel_OSB",
            calibrate_from_csv=True,
            req_med_hours=8,
            req_max_hours=6,
        )
        assert profile["factory_name"] == "Daewoo_Steel_OSB"
        assert profile["p_base_kw"] == pytest.approx(34.50, abs=0.15)

        # Hedef gün zehirli veri içerse bile pipeline sızıntıyı filtrelemeli
        poisoned_df = pd.concat(
            [
                history_df,
                pd.DataFrame(
                    {
                        "target_date": [target_date] * 24,
                        "hour": list(range(24)),
                        "ptf_try_mwh": [99999.0] * 24,
                    }
                ),
            ],
            ignore_index=True,
        )
        forecasts = pipeline.run_price_forecast(target_date, historical_df=poisoned_df)
        assert len(forecasts) == 24
        assert max(forecasts) < 5000.0
        assert len(pipeline.db.get_price_forecasts(target_date)) == 24

        result = pipeline.run_daily_optimization("Daewoo_Steel_OSB", target_date)
        assert result["report_id"] == 1
        assert result["optimized_cost_tl"] is not None
        assert result["daily_savings_tl"] >= 0.0
        assert len(result["active_shifts"]) >= 1
        assert result["ptf_prices"] == forecasts

        saved_history = pipeline.db.get_optimization_history("Daewoo_Steel_OSB")
        assert len(saved_history) == 1
        assert saved_history[0]["details"]["active_shifts"] == result["active_shifts"]
    finally:
        pipeline.db.close()


# ============================================================================
# 5. Arayüz (app.py) Yardımcı Fonksiyon Testleri
# ============================================================================


def test_dashboard_helpers_chart_and_table() -> None:
    """app.py içindeki grafik ve 24 saatlik tablo üreticilerinin şemasını doğrular."""
    optimizer = LoadOptimizer()
    report = optimizer.compare_with_baseline(SAMPLE_PTF_24H)
    comp = report["schedule_comparison"]

    df = dashboard_app.build_schedule_dataframe(
        ptf_prices=SAMPLE_PTF_24H,
        baseline_loads=comp["baseline_load_kw"],
        optimized_loads=comp["optimized_load_kw"],
        schedule_details=report["schedule_details"],
    )
    assert len(df) == 24
    assert list(df.columns) == [
        "Saat",
        "PTF (TL/MWh)",
        "Geleneksel Yük (kW)",
        "Optimize Yük (kW)",
        "Çalışan Hat",
    ]

    fig = dashboard_app.build_comparison_chart(
        ptf_prices=SAMPLE_PTF_24H,
        baseline_loads=comp["baseline_load_kw"],
        optimized_loads=comp["optimized_load_kw"],
    )
    assert len(fig.data) == 3
