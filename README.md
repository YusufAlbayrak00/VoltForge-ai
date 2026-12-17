# VoltForge AI ⚡🏭 (v1.0.0)
**Endüstriyel Yük Çizelgeleme, Vardiya Bütünlüğü ve EPİAŞ Enerji Arbitraj Karar Destek Platformu**

> **VoltForge AI**, Organize Sanayi Bölgelerindeki (OSB) KOBİ ve orta-büyük ölçekli üretim tesislerinin enerji tüketimini **EPİAŞ Gün Öncesi Piyasası (GÖP)** saatlik **Piyasa Takas Fiyatı (PTF)** tahminlerine göre optimize eden; bunu yaparken **4857 Sayılı İş Kanunu** vardiya bütünlüğü ve zorunlu mola kısıtlarını matematiksel olarak garanti altına alan açık kaynaklı bir yapay zekâ ve yöneylem araştırması (ML + MILP) platformudur.

---

## 🎯 Proje Vizyonu ve Çözülen Problem

Sanayi tesislerinde elektrik enerjisi maliyetleri, toplam operasyonel giderlerin (OPEX) en kritik kalemlerinden biridir. Dinamik/spot PTF tarifesine (Model B) tabi OSB tesislerinde elektrik birim fiyatları gün içinde gece vadileri ile akşam pik saatleri arasında **2 katı aşan** dalgalanmalar gösterir.

Akademik literatürdeki pek çok teorik yük kaydırma (*load shifting*) modeli, makineleri günün rastgele saatlerinde (örneğin `02:00`'de aç, `03:00`'te kapat, `05:00`'te tekrar aç) çalıştıracak şekilde çizelgeler. Oysa gerçek bir fabrikada işçiler saatlik çağrılmaz; **vardiya bütünlüğü**, **servis saatleri**, **gece vardiyası işçilik primleri** ve **4857 Sayılı İş Kanunu Madde 68** kapsamındaki zorunlu ara dinlenmesi (mola) kuralları geçerlidir.

**VoltForge AI bu boşluğu üç katmanlı bir mühendislik yaklaşımıyla kapatır:**
1. **Özyinelemeli PTF Fiyat Tahmini (LightGBM):** Geçmiş piyasa fiyatlarından ve resmi tatil takviminden gelecek 24 saatin PTF vektörünü veri sızıntısı (*data leakage*) olmadan tahmin eder.
2. **Sayaçtan Otomatik Güç Kalibrasyonu:** Tesisin 15 dakikalık ham akıllı sayaç kayıtlarından (`Usage_kWh`, `Load_Type`) sürekli baz yükü ve üretim hatlarının net ek güçlerini otomatik ayrıştırır.
3. **İnsan ve Mevzuat Uyumlu MILP Optimizasyonu (SciPy HiGHS):** Toplam günlük üretim miktarından (kWh ve çalışma saati kotasından) **sıfır ödün vererek**, üretimi en ekonomik vardiyalara ve vardiya içi en düşük PTF saatlerine kaydırır.

---

## 🏗️ Sistem Mimarisi

```mermaid
flowchart LR
    A["EpiasClient<br/>(EPİAŞ GÖP / Simülasyon)"] --> B["PricePredictor<br/>(LightGBM Özyinelemeli Tahmin)"]
    M["Akıllı Sayaç CSV<br/>(15 dk Tüketim Verisi)"] --> C["LoadOptimizer<br/>(Kalibrasyon + SciPy HiGHS MILP)"]
    B -->|"24s PTF Tahmini (TL/MWh)"| C
    B -->|"UPSERT + COALESCE"| D[("DatabaseManager<br/>SQLite: voltforge.db")]
    C -->|"Optimal Çizelge & Tasarruf Raporu"| D
    D <--> E["VoltForgePipeline<br/>(Uçtan Uca Orkestrasyon)"]
    E --> F["app.py (Streamlit Kokpiti)<br/>& main.py (CLI)"]
```

### Klasör Yapısı

```text
voltforge-ai/
├── ai_core/
│   ├── __init__.py
│   ├── price_predictor.py   # LightGBM zaman serisi PTF tahmincisi (özyinelemeli rolling_mean_24)
│   ├── load_optimizer.py    # Sayaç kalibrasyonu ve SciPy HiGHS MILP vardiya optimizatörü
│   └── pipeline.py          # VoltForgePipeline uçtan uca orkestrasyon sınıfı
├── database/
│   ├── db_manager.py        # SQLite kalıcı veri katmanı (hibrit contextmanager bağlantı yönetimi)
│   ├── connection.py        # Miras bağlantı modülü (geriye dönük uyumluluk)
│   ├── repository.py        # Miras veri erişim katmanı
│   ├── schema.sql           # Referans SQL şeması
│   └── seed.py              # Başlangıç verisi yardımcıları
├── integrations/
│   ├── __init__.py
│   └── epias_client.py      # EPİAŞ Şeffaflık Platformu istemcisi ve deterministik yedek üretici
├── data/
│   └── Steel_industry_data.csv  # 15 dakikalık gerçek endüstriyel akıllı sayaç veri seti
├── tests/
│   └── test_voltforge.py    # Pytest birim ve uçtan uca entegrasyon test paketi
├── .streamlit/
│   └── config.toml          # Koyu endüstriyel kullanıcı arayüzü tema yapılandırması
├── app.py                   # Fabrika Müdürü Karar Destek Kokpiti (Streamlit + Plotly)
├── main.py                  # Komut satırı (CLI) uçtan uca çalıştırma noktası
└── requirements.txt         # Python bağımlılıkları
```

---

## 🧠 Metodoloji ve Kullanılan Teknolojiler

### 1. Akıllı Sayaçtan Yük Ayrıştırma (`LoadOptimizer.calibrate_from_meter`)
15 dakikalık sayaç verisindeki kWh ölçümleri zaman adımına göre saatlik güce ($\times 4 \rightarrow \text{kW}$) dönüştürülür ve yük tiplerine göre ayrıştırılır:
- **Sabit Baz Yük (`p_base_kw`):** Aydınlatma, güvenlik, basınçlı hava kaçakları ve bekleme tüketimi (`Light_Load` $\approx 34.50\text{ kW}$, 24 saat kesintisiz).
- **Orta Üretim Hattı Net Gücü (`p_med_net_kw`):** $\overline{P}_{\text{Medium}} - P_{\text{base}} \approx 119.28\text{ kW}$.
- **Ağır Üretim Hattı Net Gücü (`p_max_net_kw`):** $\overline{P}_{\text{Maximum}} - P_{\text{base}} \approx 202.56\text{ kW}$.

### 2. Özyinelemeli Zaman Serisi PTF Tahmini (`PricePredictor`)
- **Öznitelik Mühendisliği:** Saat (`hour`), haftanın günü (`day_of_week`), hafta sonu (`is_weekend`), `holidays.TR()` Türkiye resmi tatil takvimi (`is_holiday`), 24 saatlik gecikme (`lag_24`), 168 saatlik haftalık gecikme (`lag_168`) ve 24 saatlik hareketli ortalama (`rolling_mean_24`).
- **Veri Sızıntısı Koruması & Özyineleme:** Eğitim ve tahmin aşamasında hedef gün ve sonrasındaki kayıtlar kesin olarak filtrelenir (`date < target_date`). Tahmin gününün saatleri $t = 0 \dots 23$ boyunca sırayla tahmin edilir; her saatin tahmini bir sonraki saatin `rolling_mean_24` penceresine geri beslenir (*autoregressive forecasting*).

### 3. Karışık Tamsayılı Doğrusal Programlama (`LoadOptimizer.optimize_schedule`)
SciPy `milp` (HiGHS çözücüsü) üzerinde ikili karar değişkenleri $x_{\text{max}, t}, x_{\text{med}, t} \in \{0, 1\}$ ($t \in \{0..23\}$) ve aktif vardiya karar değişkenleri $y_s \in \{0, 1\}$ ($s \in \{1..S\}$) ile toplam günlük maliyet minimize edilir:

$$\min \sum_{t=0}^{23} \frac{\text{PTF}_t}{1000} \left( P_{\text{base}} + P_{\text{max}}^{\text{net}} x_{\text{max}, t} + P_{\text{med}}^{\text{net}} x_{\text{med}, t} \right) + \sum_{s=1}^{S} C_s^{\text{ek}} y_s$$

- **Üretim Kotası ve Enerji Korunumu:** $\sum_t x_{\text{max}, t} = H_{\text{max}}$ ve $\sum_t x_{\text{med}, t} = H_{\text{med}}$ kısıtları sayesinde geleneksel çizelge ile optimize çizelgenin toplam üretimi ve tükettiği toplam enerji (kWh) **birebir eşittir**.
- **Vardiya Bütünlüğü ve Hat Çakışma Engeli:** $x_{\text{max}, t} + x_{\text{med}, t} \le y_s$ kısıtı ile yalnızca açık vardiyalarda üretim yapılabilir ve aynı saatte iki hat çakışamaz.
- **Zorunlu Ara Dinlenmesi (Mola):** $\sum_{t \in T_s} (x_{\text{max}, t} + x_{\text{med}, t}) \le (|T_s| - B) y_s$ kısıtı ile her aktif vardiyada en az $B$ saat mola (yalnızca baz yük) bırakılır; çözücü molayı otomatik olarak vardiya içindeki **en pahalı PTF saatine** yerleştirir.

### 4. Kalıcı Veri Katmanı (`DatabaseManager`)
- SQLite üzerinde `factory_profiles` (esnek JSON vardiya şablonlu), `price_forecasts` (`ON CONFLICT ... COALESCE` ile gerçekleşen EPİAŞ fiyatlarını ezmeden tahmin güncelleyen) ve `optimization_reports` tablolarını yönetir.
- `@contextmanager` tabanlı hibrit bağlantı yapısı sayesinde birim testlerde `:memory:` bağlantısını korurken, üretim ortamında her işlem sonunda `conn.close()` ile dosya tanıtıcısı (*file descriptor*) sızıntısını sıfırlar.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Gereksinimler ve Sanal Ortam
Python 3.10+ önerilir. macOS kullanıcılarının LightGBM'in OpenMP çalışma zamanı için `libomp` paketini kurması gerekir:

```bash
# Yalnızca macOS için (Homebrew):
brew install libomp

# Sanal ortam oluşturma ve etkinleştirme:
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Bağımlılıkların kurulumu:
pip install -r requirements.txt
```

### 2. Komut Satırı (CLI) Uçtan Uca Çalıştırma
Varsayılan örnek fabrika (`Daewoo_Steel_OSB`) için sayaç kalibrasyonu, 24 saatlik LightGBM PTF tahmini ve MILP optimizasyonunu çalıştırıp özet tabloyu görmek için:

```bash
python main.py
# Özel parametrelerle çalıştırma:
python main.py --factory Daewoo_Steel_OSB --date 2026-10-18 --db :memory:
```

### 3. Fabrika Müdürü Karar Destek Kokpiti (Streamlit)
Hazır vardiya şablonları (`Klasik 3x8`, `OSB Servis Düzeni 3x8`, `Ağır Sanayi 2x12`, `Gece Yasaklı KOBİ`), gece vardiyası ek işçilik primi, akıllı sayaç CSV yükleme, çift eksenli Plotly grafik ve canlı SQLite geçmiş raporları için:

```bash
streamlit run app.py
```

### 4. Otomatik Birim ve Entegrasyon Testleri
```bash
python -m pytest -v
```

---

## 🔬 Kısıtlar ve Gelecek Çalışmalar (Akademik Şeffaflık)

VoltForge AI v1.0.0, TÜBİTAK 2209-A araştırma projesi ve endüstriyel prototip doğrulaması kapsamında aşağıdaki bilinçli model sınırlarına sahiptir; bu başlıklar Faz-2 geliştirme yol haritasını oluşturmaktadır:

1. **Termal Atalet ve Dur-Kalk (Start-Up / Ramp) Maliyetleri:** Mevcut MILP formülasyonu kesikli imalat, talaşlı üretim, pres, kırma-eleme ve paketleme hatları gibi saatlik rejim geçişine uygun süreçleri hedeflemektedir. Ark ocakları veya cam fırınları gibi yüksek termal atalete sahip sürekli proseslerdeki ön ısıtma enerjisi ve dur-kalk yıpranma maliyetleri, Faz-2'de ikili geçiş değişkenleri ($z_t \ge x_t - x_{t-1}$) ile modele eklenecektir.
2. **PTF Tahmininde Dışsal (Exogenous) Değişkenler:** `PricePredictor` şu aşamada geçmiş PTF serisi, gecikmeli öznitelikler ve resmi tatil takvimi üzerinden tahmin üretmektedir. Yenilenebilir enerji üretim tahminleri (rüzgâr/güneş YEKDEM payı), ulusal talep tahmini, doğal gaz referans fiyatları ve meteorolojik değişkenlerin modele dahil edilmesiyle ani pik saatlerdeki tahmin hatasının (MAPE) daha da düşürülmesi hedeflenmektedir.
3. **Canlı EPİAŞ TGT Kimlik Doğrulaması ve SCADA/PLC Entegrasyonu:** `EpiasClient` bağlantı koptuğunda veya çevrimdışı ortamda deterministik simülasyon verisine düşecek şekilde tasarlanmıştır. Faz-2 saha uygulamasında EPİAŞ Şeffaflık Platformu Web Servisleri v2 (`TGT` tabanlı kimlik doğrulama) ve fabrika içi enerji analizörleriyle `Modbus-TCP / OPC-UA` üzerinden doğrudan haberleşme katmanı devreye alınacaktır.
