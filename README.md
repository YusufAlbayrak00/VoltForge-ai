<div align="center">

# VoltForge AI

**EPİAŞ Gün Öncesi Piyasası PTF tahminlerini 4857 Sayılı İş Kanunu uyumlu MILP vardiya optimizasyonuna dönüştüren endüstriyel enerji arbitraj platformu.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-02569B?style=flat-square)](https://lightgbm.readthedocs.io/)
[![SciPy HiGHS](https://img.shields.io/badge/SciPy-HiGHS_MILP-8CAAE6?style=flat-square&logo=scipy&logoColor=white)](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.66-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-7.1-3F4F75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com/python/)
[![SQLite](https://img.shields.io/badge/SQLite-ACID-003B57?style=flat-square&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![pytest](https://img.shields.io/badge/pytest-13%20passed-10B981?style=flat-square&logo=pytest&logoColor=white)](tests/test_voltforge.py)
[![Version](https://img.shields.io/badge/s%C3%BCr%C3%BCm-v1.0.0-F59E0B?style=flat-square)](main.py)

[**Mimari**](#mimari) • [**Sonuçlar**](#sonuclar) • [**Mühendislik Kararları**](#muhendislik-kararlari) • [**Kurulum**](#kurulum) • [**Kısıtlar**](#kisitlar)

</div>

---

## ⚡ 30 Saniyede VoltForge AI

Dinamik Piyasa Takas Fiyatı (PTF / Model B) tarifesine tabi KOBİ ve OSB fabrikaları, üretim hatlarını alışkanlıkla gündüz ve akşam pik saatlerinde çalıştırdıkları için gece vadisine kıyasla iki katını aşan birim elektrik bedeli öder. Ancak gerçek bir tesiste ertesi günün vardiya planı yapılırken PTF henüz kesinleşmemiş olabilir ve işçiler saatlik fiyatları basitçe `sort()` ile sıralayıp rastgele tekil saatlerde (`02:00`'de aç, `04:00`'te kapat) çalıştırılamaz.

**VoltForge AI**, **Önce Tahmin Et, Sonra Optimize Et (*Predict-then-Optimize*)** mimarisini uygular: önce gelecek 24 saatin PTF vektörünü LightGBM ile veri sızıntısız ve özyinelemeli (*autoregressive*) olarak tahmin eder; ardından 8/12 saatlik vardiya bütünlüğünü, zorunlu ara dinlenmesini (mola), vardiya ek işçilik primlerini ve günlük üretim kotasını SciPy HiGHS MILP çözücüsünde aynı anda optimize eder.

---

<a id="sonuclar"></a>

## 📊 Canlı Sistem Çıktısı

![Geleneksel Vardiya vs. MILP Optimize Vardiya ve PTF Eğrisi](docs/images/optimizasyon_karsilastirma.png)

Aşağıdaki metrikler `python main.py` komutunun `data/Steel_industry_data.csv` ile kalibre edilmiş `Daewoo_Steel_OSB` tesisi üzerindeki gerçek çıktısıdır (`2026-12-18`, Klasik 3x8 şablonu, 6 saat ağır + 8 saat orta üretim kotası):

| Geleneksel Fatura | MILP Optimize Fatura | Günlük Net Tasarruf | Yıllık Projeksiyon (260 İş Günü) |
| :---: | :---: | :---: | :---: |
| **7,786.70 TL** | **6,413.73 TL** | **1,372.97 TL (%17.63)** | **356,972.20 TL** |

- **Enerji ve Üretim Korunumu:** Geleneksel ve optimize çizelgelerin her ikisi de tam **2,997.60 kWh/gün** enerji tüketir; tasarruf üretim kısıntısından değil, yükün pik saatlerden vadilere kaydırılmasından elde edilir.
- **Seçilen Aktif Vardiyalar:** `Gece Vardiyası (00:00-08:00)` ve `Gündüz Vardiyası (08:00-16:00)` açılmış; PTF'nin `3,407.23 TL/MWh` zirvesine ulaştığı `Akşam Vardiyası (16:00-24:00)` kapatılmıştır. Zorunlu 1'er saatlik molalar açık vardiyaların en pahalı saatleri olan `07:00` ve `08:00` dilimlerine atanmıştır.

---

<a id="mimari"></a>

## 🏗️ Sistem Mimarisi

```mermaid
flowchart LR
    A["EpiasClient<br/>(EPİAŞ GÖP / Simülasyon)"] --> B["PricePredictor<br/>(LightGBM Tahmin)"]
    M["Steel_industry_data.csv<br/>(15 dk Akıllı Sayaç)"] --> C["LoadOptimizer<br/>(SciPy HiGHS MILP)"]
    B -->|"24s PTF (TL/MWh)"| C
    B -->|"UPSERT + COALESCE"| D[("DatabaseManager<br/>SQLite: voltforge.db")]
    C -->|"Optimal Çizelge & Rapor"| D
    D <--> P["VoltForgePipeline<br/>(Orkestrasyon)"]
    P --> U["Streamlit Dashboard (app.py)<br/>& CLI (main.py)"]
```

- **`integrations/epias_client.py` (`EpiasClient`):** EPİAŞ Şeffaflık Platformu GÖP verisini çeker; çevrimdışı ortamda deterministik tohumlu yedek PTF serisi üretir.
- **`ai_core/price_predictor.py` (`PricePredictor`):** Takvim, resmi tatil (`holidays.TR()`), `lag_24`, `lag_168` ve özyinelemeli `rolling_mean_24` öznitelikleriyle 24 saatlik LightGBM PTF tahmini üretir.
- **`ai_core/load_optimizer.py` (`LoadOptimizer`):** 15 dakikalık sayaç verisinden güç kalibrasyonu yapar ve 4857 Sayılı İş Kanunu kısıtları altında ikili (binary) MILP modelini çözer.
- **`database/db_manager.py` (`DatabaseManager`):** Fabrika profillerini, PTF tahminlerini ve geçmiş optimizasyon raporlarını SQLite üzerinde ACID uyumlu olarak saklar.
- **`ai_core/pipeline.py` (`VoltForgePipeline`):** Kurulum, kalibrasyon, fiyat tahmini ve günlük optimizasyon adımlarını tek bir uçtan uca akışta birleştirir.
- **`app.py` & `main.py`:** Fabrika müdürü için koyu temalı interaktif Streamlit karar destek kokpitini ve komut satırı arayüzünü sunar.

---

## 🏭 Esnek Vardiya Senaryoları

Farklı OSB tesislerinin servis saatleri ve çalışma rejimleri kod değiştirmeden JSON tabanlı vardiya şablonlarıyla modellenir. Aynı 24 saatlik PTF tahmini (`2026-12-18`), aynı üretim kotası (`2,997.60 kWh`) ve vardiya başına `1 saat` zorunlu mola altında 4 hazır şablonun gerçek karşılaştırması:

![Vardiya Senaryoları Tasarruf Karşılaştırması](docs/images/vardiya_senaryolari.png)

| Fabrika Vardiya Şablonu | Mola / Maks. Vardiya | Seçilen Aktif Vardiyalar | Optimize Fatura | Günlük Tasarruf | Yıllık Tasarruf (260 Gün) | Kazanç |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Ağır Sanayi 2x12** `(08-20, 20-08)` | 1s / 2 | Gündüz 12s + Gece 12s | 6,352.09 TL | **1,434.61 TL** | **372,998.60 TL** | **%18.42** |
| **Klasik 3x8** `(00-08, 08-16, 16-24)` | 1s / 2 | Gece (00-08) + Gündüz (08-16) | 6,413.73 TL | **1,372.97 TL** | **356,972.20 TL** | **%17.63** |
| **OSB Servis 3x8** `(07-15, 15-23, 23-07)` | 1s / 2 | Sabah (07-15) + Gece (23-07) | 6,476.95 TL | **1,309.75 TL** | **340,535.00 TL** | **%16.82** |
| **Gece Yasaklı KOBİ** `(Sadece 08-24)` | 1s / 2 | Gündüz (08-16) + Akşam (16-24) | 7,545.29 TL | **241.41 TL** | **62,766.60 TL** | **%3.10** |

> **Mühendislik Yorumu:** Gece vardiyası tamamen yasaklandığında dahi çözücü, zorunlu molayı `19:00` akşam pikine yerleştirip ağır hattı öğle fiyat çukuruna (`12:00–15:00`) çekerek sıfır ek yatırımla yıllık **62,766.60 TL** (%3.10) tasarruf üretir.

---

<a id="muhendislik-kararlari"></a>

## 🛠️ Öne Çıkan Mühendislik Kararları

| Zorluk | Uygulanan Çözüm | Neden Önemli? |
| :--- | :--- | :--- |
| **Veri Sızıntısı (Data Leakage)** | `shift(1)` penceresi, `date < target_date` katı filtrelemesi ve her saatin tahminini bir sonraki saatin `rolling_mean_24` hesabına besleyen özyinelemeli (*autoregressive*) döngü. | Hedef güne ait `99,999 TL` zehirli veri geçmişe eklense dahi tahmin etkilenmez (`pytest` ile doğrulanır). |
| **Vardiya Bütünlüğü (4857 İş Kanunu)** | İkili blok vardiya şalteri ($y_s$), vardiya içi zorunlu mola kısıtı ve hiçbir vardiyanın kapsamadığı saatlerin üst sınırının (`Bounds`) `0` ile kapatılması. | Makinelerin kapalı vardiyada kaçak çalışmasını veya iki üretim hattının aynı saatte çakışmasını matematiksel olarak imkânsız kılar. |
| **Enerji & Kapasite Koruması** | Eşitlik kotaları ($\sum x_{\text{max}} = H_{\text{max}}, \sum x_{\text{med}} = H_{\text{med}}$) ve çözüm öncesi `validate_capacity()` ile *slack* (boşluk saati) analizi. | Fatura düşüşünün eksik üretimden kaynaklanmadığını kanıtlar; kapasite yetersizse kullanıcıya kaç saat açık olduğunu Türkçe açıklar. |
| **Veri Kalıcılığı ve Güvenlik** | `@contextmanager` tabanlı hibrit SQLite bağlantısı (`:memory:` modunda paylaşımlı, dosya modunda `finally: conn.close()`) ve `ON CONFLICT ... COALESCE`. | Dosya tanıtıcısı (*file descriptor*) sızıntısını sıfırlar; akşam gerçek EPİAŞ PTF yazıldıktan sonra tahmin yenilense bile gerçek fiyat `NULL` ile ezilmez. |
| **Çevrimdışı Dayanıklılık** | `EpiasClient` içinde tarih tohumlu deterministik simülasyon yedeği ve `_fallback_warned` tek seferlik uyarı bayrağı. | Ağ erişimi olmayan test/sunum ortamlarında konsolu 14 satır hata loguyla kirletmeden tekrarlanabilir sonuç üretir. |

---

<a id="kurulum"></a>

## 🚀 Hızlı Kurulum ve Çalıştırma

> **macOS Notu:** LightGBM'in OpenMP çalışma zamanı için kurulumdan önce `brew install libomp` komutunu bir kez çalıştırın.

```bash
# 1. Sanal ortam oluşturun ve bağımlılıkları yükleyin
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Komut satırından uçtan uca tahmin + MILP optimizasyonunu çalıştırın
python main.py

# 3. Fabrika Müdürü Karar Destek Kokpitini (Streamlit) başlatın
streamlit run app.py

# 4. Birim ve entegrasyon testlerini çalıştırın (13 test)
python -m pytest -v
```

---

## 📂 Teknik Detaylar

<details>
<summary><b>Proje Klasör Yapısı</b></summary>

```text
voltforge-ai/
├── .streamlit/
│   └── config.toml                  # Koyu endüstriyel Streamlit tema ayarları
├── ai_core/
│   ├── __init__.py
│   ├── load_optimizer.py            # Sayaç kalibrasyonu ve SciPy HiGHS MILP çözücüsü
│   ├── pipeline.py                  # VoltForgePipeline uçtan uca orkestrasyon katmanı
│   └── price_predictor.py           # Özyinelemeli LightGBM PTF tahmin modeli
├── data/
│   └── Steel_industry_data.csv      # 35.040 satırlık 15 dk endüstriyel akıllı sayaç verisi
├── database/
│   ├── __init__.py
│   ├── db_manager.py                # SQLite kalıcı veri katmanı (factory, forecast, report)
│   ├── connection.py                # Miras bağlantı modülü (geriye dönük uyumluluk)
│   ├── repository.py                # Miras veri erişim katmanı
│   ├── schema.sql                   # Referans SQL şeması
│   └── seed.py                      # Başlangıç verisi yardımcıları
├── docs/
│   └── images/
│       ├── optimizasyon_karsilastirma.png
│       └── vardiya_senaryolari.png
├── integrations/
│   ├── __init__.py
│   └── epias_client.py              # EPİAŞ GÖP istemcisi ve deterministik simülasyon yedeği
├── services/
│   ├── __init__.py
│   └── energy_service.py            # Yardımcı servis katmanı
├── tests/
│   └── test_voltforge.py            # 13 adet pytest birim ve entegrasyon testi
├── app.py                           # Streamlit + Plotly karar destek kokpiti
├── main.py                          # CLI uçtan uca çalıştırma noktası
├── requirements.txt                 # Proje bağımlılıkları
└── README.md
```

</details>

<details>
<summary><b>Veri Seti ve Otomatik Kalibrasyon Detayları</b></summary>

`LoadOptimizer.calibrate_from_meter()`, `data/Steel_industry_data.csv` içindeki **35.040 adet** 15 dakikalık ölçüm kaydını doğrudan `Load_Type` bazında gruplar ve ortalama 15 dakikalık tüketimi (`Usage_kWh`) zaman adımı katsayısıyla ($\times 4$) saatlik güce ($\text{kW}$) çevirir. Bu yaklaşım vardiya geçiş saatlerindeki yeniden örnekleme (*resampling*) kayıplarını önler:

| Yük Rejimi (`Load_Type`) | Ölçüm Sayısı (15 dk) | Ortalama Tüketim (`kWh / 15 dk`) | Brüt Saatlik Güç (`kW`) | Kalibre Model Parametresi |
| :--- | :---: | :---: | :---: | :--- |
| `Light_Load` | 18,072 | 8.6262 | **34.50 kW** | `p_base_kw = 34.50 kW` (24s sabit baz yük) |
| `Medium_Load` | 9,696 | 38.4454 | **153.78 kW** | `p_med_net_kw = +119.28 kW` (`153.78 - 34.50`) |
| `Maximum_Load` | 7,272 | 59.2653 | **237.06 kW** | `p_max_net_kw = +202.56 kW` (`237.06 - 34.50`) |

- **`CO2(tCO2)` Sütunu Notu:** Veri setinde her 15 dakikalık dilim için karbon salımı (`Light_Load`: `0.0026 tCO2`, `Medium_Load`: `0.0167 tCO2`, `Maximum_Load`: `0.0269 tCO2`; yıllık toplam `403.81 tCO2`) yer almaktadır. Günlük toplam üretim enerjisi sabit tutulduğundan statik emisyon katsayısı altında toplam $\text{CO}_2$ değişmez; ancak bu sütun Faz-2'de saatlik şebeke marjinal karbon yoğunluğu ile birleştirilerek Sınırda Karbon Düzenleme Mekanizması (SKDM / CBAM) uyumlu çok amaçlı optimizasyon için hazır altyapı sunar.

</details>

<details>
<summary><b>Matematiksel MILP Model Özeti</b></summary>

Her saat $t \in \{0, \dots, 23\}$ için ağır hat $x_{\text{max}, t} \in \{0,1\}$, orta hat $x_{\text{med}, t} \in \{0,1\}$ ve her vardiya $s \in \{1, \dots, S\}$ için vardiya açma kararı $y_s \in \{0,1\}$ olmak üzere amaç fonksiyonu:

$$\min \sum_{t=0}^{23} \frac{\text{PTF}_t}{1000} \left( P_{\text{base}} + P_{\text{max}}^{\text{net}} x_{\text{max}, t} + P_{\text{med}}^{\text{net}} x_{\text{med}, t} \right) + \sum_{s=1}^{S} C_s^{\text{ek}} y_s$$

**Temel Kısıtlar:**

1. **Günlük Üretim Kotaları:**
   $$\sum_{t=0}^{23} x_{\text{max}, t} = H_{\text{max}}, \qquad \sum_{t=0}^{23} x_{\text{med}, t} = H_{\text{med}}$$
2. **Aktif Vardiya Sayısı Sınırı:**
   $$1 \le \sum_{s=1}^{S} y_s \le N_{\text{maks}}$$
3. **Vardiya-Saat Bağlantısı ve Hat Çakışma Engeli:**
   $$x_{\text{max}, t} + x_{\text{med}, t} - y_s \le 0 \qquad \forall s, \; \forall t \in T_s$$
4. **4857 Sayılı İş Kanunu Zorunlu Ara Dinlenmesi (Mola $B$):**
   $$\sum_{t \in T_s} \left( x_{\text{max}, t} + x_{\text{med}, t} \right) - (|T_s| - B) y_s \le 0 \qquad \forall s$$

</details>

---

<a id="kisitlar"></a>

## 🔬 Kısıtlar ve Gelecek Çalışmalar

VoltForge AI v1.0.0, kesikli imalat yapan OSB tesisleri ve TÜBİTAK 2209-A araştırma prototipi kapsamında aşağıdaki bilinçli model sınırlarına sahiptir:

- **Termal Atalet ve Dur-Kalk (Start-Up / Ramp) Maliyetleri:** Mevcut MILP modeli pres, talaşlı imalat, kırma-eleme ve paketleme gibi saatlik rejim geçişine uygun hatları hedefler. Ark ocakları veya ısıl işlem fırınları gibi yüksek termal ataletli makinelerdeki ön ısıtma kayıpları ve dur-kalk yıpranma maliyetleri için Faz-2'de ikili geçiş değişkenleri ($z_t \ge x_t - x_{t-1}$) eklenecektir.
- **PTF Tahmininde Dışsal (Exogenous) Değişkenler:** `PricePredictor` şu an geçmiş PTF serisi ve takvim/tatil öznitelikleriyle çalışmaktadır. Rüzgâr ve güneş (YEKDEM) üretim tahminleri, ulusal yük tahmin planı, doğalgaz referans fiyatı ve hava sıcaklığı verilerinin eklenmesiyle ani pik saatlerdeki tahmin duyarlılığı artırılacaktır.
- **Canlı EPİAŞ TGT Servisi ve PLC/SCADA Entegrasyonu:** Şeffaflık Platformu v2 `TGT` kimlik doğrulamalı canlı REST entegrasyonu ile saha enerji analizörlerinden `Modbus-TCP / OPC-UA` üzerinden otomatik veri okuma katmanı saha fazında devreye alınacaktır.
- **Çoklu Tesis ve Bulut Ölçeklenmesi:** Çok sayıda OSB tesisinin eşzamanlı periyodik tahmin ve optimizasyon iş yükleri için konteynerizasyon (`Docker`) ve asenkron görev kuyruğu (`Redis / Celery`) mimarisine geçiş planlanmaktadır.
