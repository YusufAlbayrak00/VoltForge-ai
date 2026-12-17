"""VoltForge AI - Endüstriyel Tüketim Çizelgeleme & EPİAŞ Enerji Arbitraj Kokpiti.

Organize sanayi tesis yöneticileri ve enerji mühendisleri için;
saatlik EPİAŞ Piyasa Takas Fiyatı (PTF) tahminleri, 4857 sayılı İş Kanunu uyumlu
MILP vardiya optimizasyonu, akıllı sayaç kalibrasyonu ve finansal arbitraj tasarruf
analizlerini sunan Streamlit karar destek paneli.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ai_core.load_optimizer import LoadOptimizer
from ai_core.pipeline import VoltForgePipeline
from database.db_manager import DatabaseManager

DEFAULT_FACTORY_NAME: str = "Daewoo_Steel_OSB"

SHIFT_TEMPLATE_CLASSIC_3X8: str = "Klasik 3x8 (00-08, 08-16, 16-24)"
SHIFT_TEMPLATE_OSB_3X8: str = "OSB Servis Düzeni 3x8 (07-15, 15-23, 23-07)"
SHIFT_TEMPLATE_HEAVY_2X12: str = "Ağır Sanayi 2x12 (08-20, 20-08)"
SHIFT_TEMPLATE_NO_NIGHT: str = "Gece Vardiyası Yasak KOBİ (Sadece 08-24)"

SHIFT_TEMPLATES: List[str] = [
    SHIFT_TEMPLATE_CLASSIC_3X8,
    SHIFT_TEMPLATE_OSB_3X8,
    SHIFT_TEMPLATE_HEAVY_2X12,
    SHIFT_TEMPLATE_NO_NIGHT,
]


def build_shift_config(
    template_name: str,
    break_hours_per_shift: int = 1,
    max_active_shifts: int = 2,
    night_extra_cost: float = 0.0,
) -> Dict[str, Any]:
    """Seçilen hazır vardiya şablonuna göre `LoadOptimizer` uyumlu vardiya sözlüğü üretir.

    Args:
        template_name: Seçilen vardiya şablonunun adı.
        break_hours_per_shift: Vardiya başına zorunlu mola süresi (saat).
        max_active_shifts: Gün içinde açılabilecek azami vardiya sayısı.
        night_extra_cost: Gece vardiyası açıldığında eklenecek işçilik/operasyon primi (TL).

    Returns:
        `shifts`, `max_active_shifts` ve `break_hours_per_shift` anahtarlarını içeren sözlük.
    """
    extra = float(max(0.0, night_extra_cost))

    if template_name == SHIFT_TEMPLATE_OSB_3X8:
        shifts = [
            {
                "name": "Sabah Vardiyası (07:00-15:00)",
                "hours": [7, 8, 9, 10, 11, 12, 13, 14],
                "allowed": True,
                "extra_cost": 0.0,
            },
            {
                "name": "Akşam Vardiyası (15:00-23:00)",
                "hours": [15, 16, 17, 18, 19, 20, 21, 22],
                "allowed": True,
                "extra_cost": 0.0,
            },
            {
                "name": "Gece Vardiyası (23:00-07:00)",
                "hours": [23, 0, 1, 2, 3, 4, 5, 6],
                "allowed": True,
                "extra_cost": extra,
            },
        ]
    elif template_name == SHIFT_TEMPLATE_HEAVY_2X12:
        shifts = [
            {
                "name": "Gündüz 12s Vardiyası (08:00-20:00)",
                "hours": list(range(8, 20)),
                "allowed": True,
                "extra_cost": 0.0,
            },
            {
                "name": "Gece 12s Vardiyası (20:00-08:00)",
                "hours": [20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7],
                "allowed": True,
                "extra_cost": extra,
            },
        ]
    elif template_name == SHIFT_TEMPLATE_NO_NIGHT:
        shifts = [
            {
                "name": "Gece Vardiyası (00:00-08:00) [YASAK]",
                "hours": list(range(0, 8)),
                "allowed": False,
                "extra_cost": extra,
            },
            {
                "name": "Gündüz Vardiyası (08:00-16:00)",
                "hours": list(range(8, 16)),
                "allowed": True,
                "extra_cost": 0.0,
            },
            {
                "name": "Akşam Vardiyası (16:00-24:00)",
                "hours": list(range(16, 24)),
                "allowed": True,
                "extra_cost": 0.0,
            },
        ]
    else:
        shifts = [
            {
                "name": "Gece Vardiyası (00:00-08:00)",
                "hours": list(range(0, 8)),
                "allowed": True,
                "extra_cost": extra,
            },
            {
                "name": "Gündüz Vardiyası (08:00-16:00)",
                "hours": list(range(8, 16)),
                "allowed": True,
                "extra_cost": 0.0,
            },
            {
                "name": "Akşam Vardiyası (16:00-24:00)",
                "hours": list(range(16, 24)),
                "allowed": True,
                "extra_cost": 0.0,
            },
        ]

    effective_max_active = max(1, min(int(max_active_shifts), len(shifts)))
    return {
        "shifts": shifts,
        "max_active_shifts": effective_max_active,
        "break_hours_per_shift": int(max(0, break_hours_per_shift)),
    }


def _infer_schedule_details_from_loads(
    optimized_loads: List[float],
    p_base_kw: float,
    p_med_net_kw: float,
    p_max_net_kw: float,
) -> List[str]:
    """Eski veritabanı kayıtlarında `schedule_details` yoksa saatlik yükten türetir."""
    details: List[str] = []
    max_total = p_base_kw + p_max_net_kw
    med_total = p_base_kw + p_med_net_kw
    for load_kw in optimized_loads:
        if abs(load_kw - max_total) <= 1.0:
            details.append("Ağır Üretim Hattı (Maximum_Load)")
        elif abs(load_kw - med_total) <= 1.0:
            details.append("Orta Üretim Hattı (Medium_Load)")
        else:
            details.append("Baz Yük / Mola-Bekleme (Light_Load)")
    return details


def build_schedule_dataframe(
    ptf_prices: List[float],
    baseline_loads: List[float],
    optimized_loads: List[float],
    schedule_details: List[str],
) -> pd.DataFrame:
    """24 saatlik karşılaştırmalı vardiya çizelgesi tablosunu oluşturur."""
    hours = [f"{h:02d}:00" for h in range(24)]
    safe_details = (
        schedule_details
        if len(schedule_details) == 24
        else ["Belirtilmedi"] * 24
    )
    return pd.DataFrame(
        {
            "Saat": hours,
            "PTF (TL/MWh)": [round(float(p), 2) for p in ptf_prices],
            "Geleneksel Yük (kW)": [round(float(b), 2) for b in baseline_loads],
            "Optimize Yük (kW)": [round(float(o), 2) for o in optimized_loads],
            "Çalışan Hat": safe_details,
        }
    )


def build_comparison_chart(
    ptf_prices: List[float],
    baseline_loads: List[float],
    optimized_loads: List[float],
) -> go.Figure:
    """Sol eksende saatlik yük çubukları, sağ eksende PTF eğrisi olan koyu temalı grafik üretir."""
    hours = [f"{h:02d}:00" for h in range(24)]
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=hours,
            y=baseline_loads,
            name="Geleneksel Yük (kW)",
            marker_color="rgba(148, 163, 184, 0.55)",
            hovertemplate="Saat: %{x}<br>Geleneksel Yük: %{y:.2f} kW<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=hours,
            y=optimized_loads,
            name="Optimize Yük (kW)",
            marker_color="#10B981",
            hovertemplate="Saat: %{x}<br>Optimize Yük: %{y:.2f} kW<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=ptf_prices,
            name="EPİAŞ PTF (TL/MWh)",
            mode="lines+markers",
            line={"color": "#F59E0B", "width": 3},
            marker={"size": 7, "color": "#FBBF24"},
            hovertemplate="Saat: %{x}<br>PTF: %{y:,.2f} TL/MWh<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        template="plotly_dark",
        barmode="group",
        height=440,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        paper_bgcolor="rgba(19, 28, 49, 0.0)",
        plot_bgcolor="rgba(19, 28, 49, 0.45)",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Saat Dilimi (00:00 - 23:00)", showgrid=False)
    fig.update_yaxes(
        title_text="Elektriksel Güç Tüketimi (kW)",
        secondary_y=False,
        gridcolor="rgba(148, 163, 184, 0.15)",
    )
    fig.update_yaxes(
        title_text="EPİAŞ PTF Fiyatı (TL/MWh)",
        secondary_y=True,
        showgrid=False,
    )
    return fig


def _inject_custom_css() -> None:
    """Endüstriyel koyu tema için kart, rozet ve metrik stillerini uygular."""
    st.markdown(
        """
        <style>
        .vf-header {
            background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
            border: 1px solid rgba(245, 158, 11, 0.35);
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.1rem;
        }
        .vf-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
        }
        .vf-subtitle {
            font-size: 0.92rem;
            color: #94A3B8;
            margin-top: 0.25rem;
        }
        div[data-testid="stMetric"] {
            background-color: #131C31;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        .vf-badge {
            display: inline-block;
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.4);
            border-radius: 999px;
            padding: 0.28rem 0.78rem;
            font-size: 0.84rem;
            font-weight: 600;
            margin-right: 0.45rem;
            margin-bottom: 0.35rem;
        }
        .vf-badge-amber {
            display: inline-block;
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.4);
            border-radius: 999px;
            padding: 0.28rem 0.78rem;
            font-size: 0.84rem;
            font-weight: 600;
            margin-right: 0.45rem;
            margin-bottom: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _execute_optimization_run(
    factory_name: str,
    target_date_str: str,
    shift_config: Dict[str, Any],
    req_med_hours: int,
    req_max_hours: int,
    uploaded_csv_bytes: Optional[bytes],
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[str]]:
    """Seçilen parametrelerle kurulum, tahmin ve optimizasyonu çalıştırıp DB'ye kaydeder.

    Returns:
        `(result_dict, profile_dict, csv_notice)` üçlüsü.
    """
    tmp_csv_path: Optional[str] = None
    csv_notice: Optional[str] = None
    pipeline: Optional[VoltForgePipeline] = None

    try:
        if uploaded_csv_bytes is not None:
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".csv", delete=False
            ) as tmp_file:
                tmp_file.write(uploaded_csv_bytes)
                tmp_csv_path = tmp_file.name

            # Yüklenen CSV'nin zorunlu sütunlarını kontrol et
            check_df = pd.read_csv(tmp_csv_path)
            required_cols = {"Usage_kWh", "Load_Type"}
            missing_cols = required_cols - set(check_df.columns)
            if missing_cols:
                csv_notice = (
                    f"Yüklenen CSV dosyasında zorunlu sütunlar eksik ({sorted(missing_cols)}); "
                    "mevcut/varsayılan güç parametreleri korundu."
                )
                Path(tmp_csv_path).unlink(missing_ok=True)
                tmp_csv_path = None

        pipeline = VoltForgePipeline(meter_csv_path=tmp_csv_path)
        existing_profile = pipeline.db.get_factory_profile(factory_name)

        if tmp_csv_path is not None:
            profile = pipeline.setup_factory(
                factory_name=factory_name,
                shift_config=shift_config,
                calibrate_from_csv=True,
                req_med_hours=req_med_hours,
                req_max_hours=req_max_hours,
            )
            csv_notice = (
                f"Akıllı sayaç kalibrasyonu uygulandı: Baz {profile['p_base_kw']} kW | "
                f"Orta +{profile['p_med_net_kw']} kW | Ağır +{profile['p_max_net_kw']} kW"
            )
        elif existing_profile is not None:
            # Daha önce kalibre edilmiş güç parametrelerini koru, vardiya ve saatleri güncelle
            pipeline.db.save_factory_profile(
                factory_name=factory_name,
                p_base_kw=existing_profile["p_base_kw"],
                p_med_net_kw=existing_profile["p_med_net_kw"],
                p_max_net_kw=existing_profile["p_max_net_kw"],
                req_med_hours=req_med_hours,
                req_max_hours=req_max_hours,
                shift_config=shift_config,
            )
            profile = pipeline.db.get_factory_profile(factory_name) or existing_profile
        else:
            profile = pipeline.setup_factory(
                factory_name=factory_name,
                shift_config=shift_config,
                calibrate_from_csv=True,
                req_med_hours=req_med_hours,
                req_max_hours=req_max_hours,
            )

        # Güncel LightGBM tahmini üret ve MILP optimizasyonunu kaydet
        ptf_prices = pipeline.run_price_forecast(target_date_str)
        result = pipeline.run_daily_optimization(
            factory_name=factory_name,
            target_date=target_date_str,
            ptf_prices=ptf_prices,
        )
        result["source"] = "live_run"
        return result, profile, csv_notice
    finally:
        if pipeline is not None:
            pipeline.db.close()
        if tmp_csv_path is not None:
            Path(tmp_csv_path).unlink(missing_ok=True)


def _load_initial_or_preview(
    factory_name: str,
    target_date_str: str,
    shift_config: Dict[str, Any],
    req_med_hours: int,
    req_max_hours: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """İlk açılışta DB'deki son kaydı yükler; kayıt yoksa veritabanını kirletmeden ön izleme üretir."""
    pipeline = VoltForgePipeline()
    try:
        profile = pipeline.db.get_factory_profile(factory_name)
        history = pipeline.db.get_optimization_history(factory_name, limit=1)

        if history:
            latest = history[0]
            details = latest.get("details") or {}
            report_date = latest["target_date"]

            stored_forecasts = pipeline.db.get_price_forecasts(report_date)
            if len(stored_forecasts) == 24:
                ptf_prices = [float(r["predicted_ptf"]) for r in stored_forecasts]
            else:
                daily_rows = pipeline.epias_client.fetch_daily_ptf(report_date)
                ptf_prices = [float(r["ptf_try_mwh"]) for r in daily_rows]

            effective_profile = profile or {
                "factory_name": factory_name,
                "p_base_kw": 34.50,
                "p_med_net_kw": 119.28,
                "p_max_net_kw": 202.56,
                "req_med_hours": req_med_hours,
                "req_max_hours": req_max_hours,
                "shift_config": shift_config,
            }

            schedule_comp = details.get("schedule_comparison")
            schedule_details = details.get("schedule_details") or []
            if (
                not schedule_details
                and isinstance(schedule_comp, dict)
                and schedule_comp.get("optimized_load_kw")
            ):
                schedule_details = _infer_schedule_details_from_loads(
                    schedule_comp["optimized_load_kw"],
                    float(effective_profile["p_base_kw"]),
                    float(effective_profile["p_med_net_kw"]),
                    float(effective_profile["p_max_net_kw"]),
                )

            result = {
                "report_id": latest["id"],
                "factory_name": latest["factory_name"],
                "target_date": report_date,
                "status": details.get("status", "Optimal"),
                "active_shifts": details.get("active_shifts") or [],
                "schedule_details": schedule_details,
                "capacity_check": details.get("capacity_check") or {},
                "baseline_cost_tl": latest.get("baseline_cost_tl"),
                "optimized_cost_tl": latest.get("optimized_cost_tl"),
                "daily_savings_tl": latest.get("daily_savings_tl"),
                "savings_percentage": latest.get("savings_percentage"),
                "annual_savings_tl": latest.get("annual_savings_tl"),
                "total_daily_energy_kwh": latest.get("total_daily_energy_kwh"),
                "schedule_comparison": schedule_comp,
                "ptf_prices": ptf_prices,
                "source": "db_latest",
            }
            return result, effective_profile

        # DB'de bu fabrika için henüz rapor yoksa varsayılan ön izleme hesapla
        effective_profile = profile or {
            "factory_name": factory_name,
            "p_base_kw": 34.50,
            "p_med_net_kw": 119.28,
            "p_max_net_kw": 202.56,
            "req_med_hours": req_med_hours,
            "req_max_hours": req_max_hours,
            "shift_config": shift_config,
        }
        stored_forecasts = pipeline.db.get_price_forecasts(target_date_str)
        if len(stored_forecasts) == 24:
            ptf_prices = [float(r["predicted_ptf"]) for r in stored_forecasts]
        else:
            daily_rows = pipeline.epias_client.fetch_daily_ptf(target_date_str)
            ptf_prices = [float(r["ptf_try_mwh"]) for r in daily_rows]

        optimizer = LoadOptimizer(shift_config=effective_profile["shift_config"])
        optimizer.p_base_kw = float(effective_profile["p_base_kw"])
        optimizer.p_med_net_kw = float(effective_profile["p_med_net_kw"])
        optimizer.p_max_net_kw = float(effective_profile["p_max_net_kw"])
        optimizer.req_med_hours = int(effective_profile["req_med_hours"])
        optimizer.req_max_hours = int(effective_profile["req_max_hours"])

        preview_report = optimizer.compare_with_baseline(ptf_prices)
        result = {
            **preview_report,
            "report_id": None,
            "factory_name": factory_name,
            "target_date": target_date_str,
            "ptf_prices": ptf_prices,
            "source": "preview",
        }
        return result, effective_profile
    finally:
        pipeline.db.close()


def _fetch_history_dataframe(factory_name: str) -> pd.DataFrame:
    """SQLite veritabanından fabrikanın geçmiş optimizasyon raporlarını tablo olarak çeker."""
    db = DatabaseManager()
    try:
        records = db.get_optimization_history(factory_name=factory_name, limit=30)
    finally:
        db.close()

    if not records:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for rec in records:
        details = rec.get("details") or {}
        active_shifts = details.get("active_shifts") or []
        is_solved = rec.get("optimized_cost_tl") is not None
        rows.append(
            {
                "Rapor ID": rec["id"],
                "Hedef Tarih": rec["target_date"],
                "Durum": "Çözüldü (Optimal)" if is_solved else "Çözümsüz",
                "Geleneksel (TL)": rec.get("baseline_cost_tl"),
                "Optimize (TL)": rec.get("optimized_cost_tl"),
                "Günlük Tasarruf (TL)": rec.get("daily_savings_tl"),
                "Kazanç (%)": rec.get("savings_percentage"),
                "Yıllık Projeksiyon (TL)": rec.get("annual_savings_tl"),
                "Enerji (kWh)": rec.get("total_daily_energy_kwh"),
                "Aktif Vardiyalar": ", ".join(active_shifts) if active_shifts else "-",
                "Kayıt Zamanı": rec.get("created_at", ""),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Streamlit karar destek kokpitini oluşturur ve çalıştırır."""
    st.set_page_config(
        page_title="VoltForge AI | Endüstriyel Enerji Arbitraj Kokpiti",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    # --- Sol Panel: Parametrik Fabrika Ayarları ---
    with st.sidebar:
        st.markdown("## ⚙️ Fabrika & Vardiya Ayarları")
        st.caption("4857 Sayılı İş Kanunu & EPİAŞ GÖP Parametreleri")

        raw_factory_name = st.text_input(
            "Fabrika / Tesis Adı",
            value=DEFAULT_FACTORY_NAME,
            help="SQLite veritabanında profil ve geçmiş raporların ilişkilendirileceği benzersiz tesis adı.",
        )
        factory_name = raw_factory_name.strip() or DEFAULT_FACTORY_NAME

        target_date_val = st.date_input(
            "Hedef Optimizasyon Tarihi",
            value=date.today() + timedelta(days=1),
            help="24 saatlik LightGBM PTF tahmini ve vardiya planlaması yapılacak gün.",
        )
        target_date_str = target_date_val.isoformat()

        st.divider()
        template_name = st.selectbox(
            "Hazır Vardiya Şablonu",
            options=SHIFT_TEMPLATES,
            index=0,
        )

        max_shift_limit = 2 if template_name == SHIFT_TEMPLATE_HEAVY_2X12 else 3
        default_max_active = min(2, max_shift_limit)

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            break_hours = st.number_input(
                "Vardiya Molası (Saat)",
                min_value=0,
                max_value=4,
                value=1,
                step=1,
                help="4857 sayılı İş Kanunu m.68 uyarınca vardiya başına zorunlu ara dinlenmesi.",
            )
        with col_s2:
            max_active_shifts = st.number_input(
                "Maks. Aktif Vardiya",
                min_value=1,
                max_value=max_shift_limit,
                value=default_max_active,
                step=1,
                help="Gün içinde aynı anda açılabilecek azami vardiya sayısı.",
            )

        night_extra_cost = st.number_input(
            "Gece Vardiyası Ek İşçilik Primi (TL/gün)",
            min_value=0.0,
            max_value=50000.0,
            value=0.0,
            step=100.0,
            help="Gece vardiyası açıldığında amaç fonksiyonuna eklenecek sabit operasyon/servis/prim maliyeti.",
        )

        st.divider()
        st.markdown("#### 🏭 Günlük Zorunlu Üretim Kotası")
        col_q1, col_q2 = st.columns(2)
        with col_q1:
            req_max_hours = st.slider(
                "Ağır Hat (Saat)",
                min_value=0,
                max_value=24,
                value=6,
                help="Maximum_Load üretim hattının günlük zorunlu çalışma süresi.",
            )
        with col_q2:
            req_med_hours = st.slider(
                "Orta Hat (Saat)",
                min_value=0,
                max_value=24,
                value=8,
                help="Medium_Load üretim hattının günlük zorunlu çalışma süresi.",
            )

        st.divider()
        uploaded_csv = st.file_uploader(
            "📊 Akıllı Sayaç CSV Yükle (İsteğe Bağlı)",
            type=["csv"],
            help="`Usage_kWh` ve `Load_Type` sütunlarını içeren 15 dk'lık sayaç verisi ile otomatik güç kalibrasyonu yapar.",
        )

        run_clicked = st.button(
            "⚡ Optimizasyonu Çalıştır ve Kaydet",
            type="primary",
            width="stretch",
        )

    shift_config = build_shift_config(
        template_name=template_name,
        break_hours_per_shift=int(break_hours),
        max_active_shifts=int(max_active_shifts),
        night_extra_cost=float(night_extra_cost),
    )

    # --- Başlık Alanı ---
    st.markdown(
        """
        <div class="vf-header">
            <p class="vf-title">⚡ VoltForge AI — Endüstriyel Enerji Arbitraj &amp; Vardiya Kokpiti</p>
            <p class="vf-subtitle">
                LightGBM Özyinelemeli PTF Tahmini &bull; SciPy HiGHS MILP Yük Kaydırma &bull;
                4857 Sayılı İş Kanunu Vardiya Bütünlüğü
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Çalıştırma veya İlk Açılış Durumu ---
    csv_notice: Optional[str] = None
    if run_clicked:
        with st.spinner("LightGBM PTF tahmini ve MILP vardiya optimizasyonu çalıştırılıyor..."):
            uploaded_bytes = uploaded_csv.getvalue() if uploaded_csv is not None else None
            result, profile, csv_notice = _execute_optimization_run(
                factory_name=factory_name,
                target_date_str=target_date_str,
                shift_config=shift_config,
                req_med_hours=int(req_med_hours),
                req_max_hours=int(req_max_hours),
                uploaded_csv_bytes=uploaded_bytes,
            )
            st.session_state["vf_last_result"] = result
            st.session_state["vf_last_profile"] = profile
            st.session_state["vf_last_factory"] = factory_name
    elif (
        "vf_last_result" in st.session_state
        and st.session_state.get("vf_last_factory") == factory_name
    ):
        result = st.session_state["vf_last_result"]
        profile = st.session_state["vf_last_profile"]
    else:
        result, profile = _load_initial_or_preview(
            factory_name=factory_name,
            target_date_str=target_date_str,
            shift_config=shift_config,
            req_med_hours=int(req_med_hours),
            req_max_hours=int(req_max_hours),
        )

    if csv_notice:
        if "eksik" in csv_notice:
            st.warning(csv_notice)
        else:
            st.success(csv_notice)

    source = result.get("source")
    if source == "preview":
        st.info(
            "📌 **Ön İzleme Modu:** Bu fabrika için henüz kayıtlı rapor bulunamadı. "
            "LightGBM tahmini üretip sonucu SQLite veritabanına kaydetmek için sol paneldeki "
            "**Optimizasyonu Çalıştır ve Kaydet** butonuna tıklayın."
        )
    elif source == "db_latest":
        st.caption(
            f"🗄️ Veritabanındaki son kayıt gösteriliyor — **Fabrika:** `{result['factory_name']}` | "
            f"**Hedef Gün:** `{result['target_date']}` | **Rapor ID:** `#{result['report_id']}`"
        )
    elif source == "live_run":
        st.success(
            f"✅ Optimizasyon tamamlandı ve veritabanına kaydedildi "
            f"(**Fabrika:** `{result['factory_name']}` | **Hedef Gün:** `{result['target_date']}` | "
            f"**Rapor ID:** `#{result['report_id']}`)."
        )

    tab_dashboard, tab_history = st.tabs(
        ["📊 Günlük Optimizasyon & Çizelge", "🗄️ Geçmiş Optimizasyon Raporları (SQLite)"]
    )

    with tab_dashboard:
        # Çözümsüz (Infeasible) senaryo kontrolü
        if result.get("optimized_cost_tl") is None:
            capacity_check = result.get("capacity_check") or {}
            warning_msg = capacity_check.get("warning_message") or (
                f"Seçilen kısıtlar altında uygun bir vardiya çizelgesi bulunamadı "
                f"(Çözücü durumu: {result.get('status', 'Infeasible')})."
            )
            st.error(f"🚨 **Optimizasyon Çözümsüz:** {warning_msg}")
        else:
            baseline_cost = float(result["baseline_cost_tl"])
            optimized_cost = float(result["optimized_cost_tl"])
            daily_savings = float(result["daily_savings_tl"])
            savings_pct = float(result["savings_percentage"])
            annual_savings = float(result["annual_savings_tl"])
            total_energy = float(result["total_daily_energy_kwh"])

            # --- 4'lü KPI Kartları ---
            kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)
            with kpi_1:
                st.metric(
                    label="Geleneksel Fatura",
                    value=f"{baseline_cost:,.2f} TL",
                )
            with kpi_2:
                st.metric(
                    label="Optimize Fatura",
                    value=f"{optimized_cost:,.2f} TL",
                    delta=f"-{daily_savings:,.2f} TL",
                    delta_color="inverse",
                )
            with kpi_3:
                st.metric(
                    label="Günlük Net Tasarruf",
                    value=f"{daily_savings:,.2f} TL",
                    delta=f"% {savings_pct:.2f} kazanç",
                )
            with kpi_4:
                st.metric(
                    label="Yıllık Projeksiyon (260 İş Günü)",
                    value=f"{annual_savings:,.2f} TL",
                )

            # --- Enerji ve Aktif Vardiya Rozetleri ---
            active_shifts: List[str] = result.get("active_shifts") or []
            badges_html = (
                f'<span class="vf-badge-amber">⚡ Toplam Günlük Enerji: {total_energy:,.2f} kWh</span>'
                f'<span class="vf-badge-amber">🏭 Güç Profili: Baz {profile["p_base_kw"]:.2f} kW | '
                f'Orta +{profile["p_med_net_kw"]:.2f} kW | Ağır +{profile["p_max_net_kw"]:.2f} kW</span>'
            )
            for shift_label in active_shifts:
                badges_html += f'<span class="vf-badge">✔ Aktif Vardiya: {shift_label}</span>'
            st.markdown(badges_html, unsafe_allow_html=True)

            # --- Plotly İnteraktif Grafik & 24 Saatlik Çizelge Tablosu ---
            schedule_comp = result.get("schedule_comparison") or {}
            baseline_loads = schedule_comp.get("baseline_load_kw") or [0.0] * 24
            optimized_loads = schedule_comp.get("optimized_load_kw") or [0.0] * 24
            ptf_prices = result.get("ptf_prices") or [0.0] * 24
            schedule_details = result.get("schedule_details") or _infer_schedule_details_from_loads(
                optimized_loads,
                float(profile["p_base_kw"]),
                float(profile["p_med_net_kw"]),
                float(profile["p_max_net_kw"]),
            )

            st.subheader("📈 Saatlik Yük Kaydırma (kW) ve EPİAŞ PTF Fiyat Eğrisi (TL/MWh)")
            fig = build_comparison_chart(
                ptf_prices=ptf_prices,
                baseline_loads=baseline_loads,
                optimized_loads=optimized_loads,
            )
            st.plotly_chart(fig, width="stretch")

            st.subheader("🕒 24 Saatlik Vardiya ve Üretim Hattı Çizelgesi")
            schedule_df = build_schedule_dataframe(
                ptf_prices=ptf_prices,
                baseline_loads=baseline_loads,
                optimized_loads=optimized_loads,
                schedule_details=schedule_details,
            )
            st.dataframe(
                schedule_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "PTF (TL/MWh)": st.column_config.NumberColumn(format="%.2f TL"),
                    "Geleneksel Yük (kW)": st.column_config.NumberColumn(format="%.2f kW"),
                    "Optimize Yük (kW)": st.column_config.NumberColumn(format="%.2f kW"),
                },
            )

    with tab_history:
        st.subheader(f"🗄️ `{factory_name}` — Geçmiş Optimizasyon Raporları")
        history_df = _fetch_history_dataframe(factory_name=factory_name)
        if history_df.empty:
            st.info(
                f"`{factory_name}` için veritabanında henüz kayıtlı optimizasyon raporu bulunmuyor."
            )
        else:
            st.dataframe(history_df, width="stretch", hide_index=True)


def _has_streamlit_context() -> bool:
    """Aktif bir Streamlit çalışma zamanı bağlamı olup olmadığını kontrol eder."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


if _has_streamlit_context():
    main()
elif __name__ == "__main__":
    print("VoltForge AI arayüzünü başlatmak için şu komutu çalıştırın: streamlit run app.py")
