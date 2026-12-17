"""VoltForge AI Kalıcı Veri Katmanı (SQLite DatabaseManager).

Bu modül; `PricePredictor` ve `LoadOptimizer` çıktılarının kalıcı hale getirilmesi için
fabrika profilleri, fiyat tahminleri ve optimizasyon raporları tablolarını yönetir.
"""

import contextlib
import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

# Proje kökü / data / voltforge.db (çalışma dizininden bağımsız varsayılan yol)
DEFAULT_DB_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "voltforge.db"

MEMORY_DB: str = ":memory:"


class DatabaseManager:
    """SQLite tabanlı veritabanı yöneticisi.

    Her işlem kısa ömürlü bir bağlantı ile yapılır (`with sqlite3.connect(...)`);
    böylece bağlantı sızıntısı önlenir ve hata durumunda işlem otomatik geri alınır.

    Attributes:
        db_path: SQLite veritabanı dosyasının yolu (veya `":memory:"`).
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        """Yöneticiyi başlatır, klasörü oluşturur ve tabloları hazırlar.

        Args:
            db_path: SQLite dosya yolu. `None` ise proje kökündeki
                `data/voltforge.db` kullanılır (çalışma dizininden bağımsız).
                Özel bir yol veya `":memory:"` verilirse doğrudan o kullanılır.
                Üst klasör yoksa otomatik oluşturulur.
        """
        self.db_path: str = str(DEFAULT_DB_PATH) if db_path is None else str(db_path)
        # ":memory:" modunda her sqlite3.connect() ayrı, boş bir veritabanı açar;
        # tabloların kaybolmaması için bu modda tek bir bağlantı paylaşılır.
        self._shared_conn: Optional[sqlite3.Connection] = None
        if self.db_path == MEMORY_DB:
            self._shared_conn = sqlite3.connect(MEMORY_DB)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Transaction yönetimli güvenli bağlantı context manager'ı.

        - `":memory:"` modu: Paylaşılan bağlantı kullanılır; `with conn:` bloğu
          commit/rollback'i yönetir ancak bağlantı KAPATILMAZ (tablolar silinmesin).
        - Dosya modu: Her çağrıda yeni bağlantı açılır; `with conn:` commit/rollback'i
          yönetir ve `finally` içinde `conn.close()` ile dosya tanıtıcısı serbest bırakılır.

        Yields:
            Açık `sqlite3.Connection` nesnesi.
        """
        if self._shared_conn is not None:
            with self._shared_conn as conn:
                yield conn
            return

        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def close(self) -> None:
        """Paylaşılan bellek içi (`:memory:`) bağlantıyı manuel kapatır.

        Dosya modunda her işlem bağlantısını kendisi kapattığı için yapılacak bir
        şey yoktur. Birden fazla çağrılması güvenlidir. Kapatılan yöneticiye sonradan
        işlem yapılırsa `sqlite3.ProgrammingError` fırlatılır.
        """
        if self._shared_conn is not None:
            self._shared_conn.close()

    def _init_db(self) -> None:
        """Gerekli 3 ana tabloyu (yoksa) oluşturur."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS factory_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    factory_name TEXT UNIQUE NOT NULL,
                    p_base_kw REAL NOT NULL DEFAULT 34.50,
                    p_med_net_kw REAL NOT NULL DEFAULT 119.28,
                    p_max_net_kw REAL NOT NULL DEFAULT 202.56,
                    req_med_hours INTEGER NOT NULL DEFAULT 8,
                    req_max_hours INTEGER NOT NULL DEFAULT 6,
                    shift_config_json TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS price_forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    target_date TEXT NOT NULL,
                    hour INTEGER NOT NULL,
                    predicted_ptf REAL NOT NULL,
                    actual_ptf REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(target_date, hour)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS optimization_reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    factory_name TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    baseline_cost_tl REAL,
                    optimized_cost_tl REAL,
                    daily_savings_tl REAL,
                    savings_percentage REAL,
                    annual_savings_tl REAL,
                    total_daily_energy_kwh REAL,
                    schedule_comparison_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
        logger.info("Veritabanı şeması hazır: %s", self.db_path)

    def save_factory_profile(
        self,
        factory_name: str,
        p_base_kw: float = 34.50,
        p_med_net_kw: float = 119.28,
        p_max_net_kw: float = 202.56,
        req_med_hours: int = 8,
        req_max_hours: int = 6,
        shift_config: Optional[Dict] = None,
    ) -> int:
        """Fabrika profilini kaydeder; aynı isim varsa günceller (upsert).

        `ON CONFLICT DO UPDATE` kullanıldığı için mevcut kaydın `id` değeri korunur
        (`INSERT OR REPLACE` satırı silip yeniden eklediğinden id değişirdi).

        Args:
            factory_name: Benzersiz fabrika adı.
            p_base_kw: Sabit baz yük (kW).
            p_med_net_kw: Orta hat net gücü (kW).
            p_max_net_kw: Ağır hat net gücü (kW).
            req_med_hours: Günlük zorunlu orta hat çalışma saati.
            req_max_hours: Günlük zorunlu ağır hat çalışma saati.
            shift_config: Vardiya sözlüğü. Verilmezse `LoadOptimizer` içindeki
                varsayılan 3x8 şablonu kullanılır.

        Returns:
            Kaydedilen/güncellenen profilin `id` değeri.
        """
        if shift_config is None:
            # Tek doğruluk kaynağı: varsayılan şablon LoadOptimizer'dan alınır.
            # Ağır bağımlılıklar (scipy/pandas) için import gecikmeli yapılır.
            from ai_core.load_optimizer import LoadOptimizer

            shift_config = LoadOptimizer().shift_config

        shift_config_json = json.dumps(shift_config, ensure_ascii=False)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO factory_profiles (
                    factory_name, p_base_kw, p_med_net_kw, p_max_net_kw,
                    req_med_hours, req_max_hours, shift_config_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(factory_name) DO UPDATE SET
                    p_base_kw = excluded.p_base_kw,
                    p_med_net_kw = excluded.p_med_net_kw,
                    p_max_net_kw = excluded.p_max_net_kw,
                    req_med_hours = excluded.req_med_hours,
                    req_max_hours = excluded.req_max_hours,
                    shift_config_json = excluded.shift_config_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    factory_name,
                    p_base_kw,
                    p_med_net_kw,
                    p_max_net_kw,
                    req_med_hours,
                    req_max_hours,
                    shift_config_json,
                ),
            )
            # Güncelleme durumunda cursor.lastrowid güvenilir olmadığından id sorgulanır.
            row = conn.execute(
                "SELECT id FROM factory_profiles WHERE factory_name = ?",
                (factory_name,),
            ).fetchone()

        profile_id = int(row[0])
        logger.info("Fabrika profili kaydedildi: %s (id=%d)", factory_name, profile_id)
        return profile_id

    def get_factory_profile(self, factory_name: str) -> Optional[Dict[str, Any]]:
        """Fabrika profilini veritabanından okur.

        Args:
            factory_name: Aranacak fabrika adı.

        Returns:
            `shift_config_json` alanı `shift_config` sözlüğüne çevrilmiş profil
            sözlüğü; kayıt bulunamazsa `None`.
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM factory_profiles WHERE factory_name = ?",
                (factory_name,),
            ).fetchone()

        if row is None:
            return None

        profile: Dict[str, Any] = dict(row)
        profile["shift_config"] = json.loads(profile.pop("shift_config_json"))
        return profile

    def save_price_forecasts(
        self,
        target_date: str,
        predicted_prices: List[float],
        actual_prices: Optional[List[float]] = None,
    ) -> int:
        """24 saatlik PTF tahminlerini (ve varsa gerçekleşenleri) kaydeder.

        24 satır tek bir transaction içinde `executemany` ile yazılır. Aynı
        `(target_date, hour)` varsa `predicted_ptf` güncellenir; `actual_ptf` ise
        yalnızca yeni değer verilmişse güncellenir, `None` ise mevcut değer
        `COALESCE` ile korunur.

        Args:
            target_date: Hedef gün (örn. "2026-10-18").
            predicted_prices: Saat 0..23 için tam 24 elemanlı tahmin listesi (TL/MWh).
            actual_prices: Opsiyonel, saat 0..23 için tam 24 elemanlı gerçekleşen fiyatlar.

        Returns:
            Kaydedilen/güncellenen satır sayısı (24).

        Raises:
            ValueError: Listelerden biri 24 elemanlı değilse.
        """
        if len(predicted_prices) != 24:
            raise ValueError(
                f"predicted_prices tam 24 elemanlı olmalıdır (gelen: {len(predicted_prices)})."
            )
        if actual_prices is not None and len(actual_prices) != 24:
            raise ValueError(
                f"actual_prices tam 24 elemanlı olmalıdır (gelen: {len(actual_prices)})."
            )

        rows = [
            (
                target_date,
                hour,
                float(predicted_prices[hour]),
                None if actual_prices is None else float(actual_prices[hour]),
            )
            for hour in range(24)
        ]

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO price_forecasts (target_date, hour, predicted_ptf, actual_ptf)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(target_date, hour) DO UPDATE SET
                    predicted_ptf = excluded.predicted_ptf,
                    actual_ptf = COALESCE(excluded.actual_ptf, price_forecasts.actual_ptf)
                """,
                rows,
            )

        logger.info("PTF tahminleri kaydedildi: %s (%d satır)", target_date, len(rows))
        return len(rows)

    def get_price_forecasts(self, target_date: str) -> List[Dict[str, Any]]:
        """Verilen gün için kayıtlı PTF tahminlerini saat sırasıyla döndürür.

        Args:
            target_date: Hedef gün (örn. "2026-10-18").

        Returns:
            `hour`, `predicted_ptf`, `actual_ptf`, `created_at` anahtarlı sözlüklerden
            oluşan, `hour` artan sıralı liste; kayıt yoksa boş liste.
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT hour, predicted_ptf, actual_ptf, created_at
                FROM price_forecasts
                WHERE target_date = ?
                ORDER BY hour ASC
                """,
                (target_date,),
            ).fetchall()

        return [dict(row) for row in rows]

    @staticmethod
    def _json_default(obj: Any) -> Any:
        """`json.dumps` için numpy gibi standart dışı sayısal tipleri dönüştürür.

        Args:
            obj: JSON'a doğrudan çevrilemeyen nesne.

        Returns:
            Python'un yerleşik tipine çevrilmiş değer.

        Raises:
            TypeError: Nesne dönüştürülemiyorsa.
        """
        if hasattr(obj, "tolist"):  # numpy array / numpy skaler
            return obj.tolist()
        raise TypeError(f"JSON'a çevrilemeyen tip: {type(obj).__name__}")

    def save_optimization_report(
        self,
        factory_name: str,
        target_date: str,
        report: Dict[str, Any],
    ) -> int:
        """`LoadOptimizer.compare_with_baseline()` raporunu veritabanına kaydeder.

        Sayısal özet alanları kendi sütunlarına yazılır (çözümsüz durumda `None`
        olarak korunur → SQL `NULL`). `schedule_comparison`, `active_shifts`,
        `capacity_check` ve `status` ise tek bir JSON olarak `schedule_comparison_json`
        sütununa konur.

        Args:
            factory_name: Fabrika adı.
            target_date: Optimizasyonun yapıldığı hedef gün (örn. "2026-10-18").
            report: `compare_with_baseline()` çıktısı.

        Returns:
            Eklenen kaydın `id` değeri.
        """
        details_json = json.dumps(
            {
                "schedule_comparison": report.get("schedule_comparison"),
                "schedule_details": report.get("schedule_details"),
                "active_shifts": report.get("active_shifts"),
                "capacity_check": report.get("capacity_check"),
                "status": report.get("status"),
            },
            ensure_ascii=False,
            default=self._json_default,
        )

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO optimization_reports (
                    factory_name, target_date, baseline_cost_tl, optimized_cost_tl,
                    daily_savings_tl, savings_percentage, annual_savings_tl,
                    total_daily_energy_kwh, schedule_comparison_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    factory_name,
                    target_date,
                    report.get("baseline_cost_tl"),
                    report.get("optimized_cost_tl"),
                    report.get("daily_savings_tl"),
                    report.get("savings_percentage"),
                    report.get("annual_savings_tl"),
                    report.get("total_daily_energy_kwh"),
                    details_json,
                ),
            )
            report_id = int(cursor.lastrowid)

        logger.info(
            "Optimizasyon raporu kaydedildi: %s / %s (id=%d)", factory_name, target_date, report_id
        )
        return report_id

    def get_optimization_history(
        self, factory_name: str, limit: int = 30
    ) -> List[Dict[str, Any]]:
        """Fabrikanın geçmiş optimizasyon raporlarını en yeniden eskiye döndürür.

        Args:
            factory_name: Fabrika adı.
            limit: Döndürülecek en fazla rapor sayısı.

        Returns:
            `created_at DESC, id DESC` sıralı rapor sözlükleri. `schedule_comparison_json`
            sütunu `json.loads()` ile sözlüğe çevrilip `details` anahtarı altında verilir
            (sütun boşsa `None`).
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM optimization_reports
                WHERE factory_name = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (factory_name, limit),
            ).fetchall()

        history: List[Dict[str, Any]] = []
        for row in rows:
            record: Dict[str, Any] = dict(row)
            raw_json = record.pop("schedule_comparison_json")
            record["details"] = json.loads(raw_json) if raw_json else None
            history.append(record)
        return history
