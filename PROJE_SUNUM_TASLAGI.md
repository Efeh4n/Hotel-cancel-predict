# Otel Rezervasyon İptal Tahmini: Proje Sunumu Slayt Taslağı
**Konu:** Hotel Booking Demand Veri Seti ile Makine Öğrenmesi Uygulaması  
**Ders:** Veri Madenciliğine Giriş  

---

## 📊 SLAYT LİSTESİ VE SLAYT TASARIMLARI

### SLAYT 1: Giriş ve Kapak Slaytı
* **Başlık:** Otel Rezervasyon İptal Tahmini
* **Alt Başlık:** Veri Madenciliği Yöntemleri ve Makine Öğrenmesi Yaklaşımı
* **Görsel Teması:** Otel lobisi ve arka planda veri ağları / veri simgeleri.
* **İçerik:**
  * Hazırlayan: `[Öğrenci Adı Soyadı]`
  * Öğrenci No: `[Öğrenci Numarası]`
  * Danışman: `[Danışman Unvanı Adı Soyadı]`

---

### SLAYT 2: Problem Tanımı ve Araştırma Motivasyonu
* **Başlık:** İptaller Neden Büyük Bir Sorun?
* **İçerik / Anahtar Noktalar:**
  * **Gelir Kaybı:** İptal edilen ve zamanında satılamayan her oda doğrudan 0 gelir demektir.
  * **Kapasite Verimsizliği:** Yanlış kapasite planlaması ve operasyonel aksaklıklar.
  * **Hatalı Overbooking:** Bilinçsizce uygulanan kapasite fazlası kabul stratejilerinin yüksek müşteri memnuniyetsizliği doğurması.
* **Görsel:** `01_iptal_dagilimi.png` (Genel iptal oranının %27.3 olduğunu gösteren pasta grafik).

---

### SLAYT 3: Veri Seti Tanıtımı ve Sızıntı Güvenliği
* **Başlık:** Hotel Booking Demand Veri Seti
* **İçerik / Anahtar Noktalar:**
  * Kaynak: Nuno Antonio, Ana Almeida ve Luis Nunes (2019)
  * Benzersiz Gözlem Sayısı: **87.118 rezervasyon** (temizlik sonrası)
  * Değişken Sayısı: **30 bağımsız özellik**
  * ⚠️ **Veri Sızıntısı Engeli:** `reservation_status` ve `reservation_status_date` değişkenleri modelin ezber yapmasını (data leakage) engellemek için veri setinden tamamen çıkartılmıştır.

---

### SLAYT 4: Keşifsel Veri Analizi (EDA) - Otel Türü ve Fiyat Etkisi
* **Başlık:** Şehir ve Tatil Otellerinin Dinamikleri
* **İçerik / Anahtar Noktalar:**
  * **City Hotel (Şehir Oteli):** İptal oranı **%29.8** (İş seyahatlerinin esnekliği ve alternatiflerin bolluğu nedeniyle daha riskli).
  * **Resort Hotel (Tatil Oteli):** İptal oranı **%23.3** (Planlı aile tatilleri, iptale daha az yatkın).
  * **Fiyat Etkisi (ADR):** İptal edilen rezervasyonlarda ortalama oda ücreti belirgin şekilde daha yüksektir.
* **Görsel:** `02_otel_turu_iptal.png` ve `11_adr_iptal.png` grafikleri.

---

### SLAYT 5: Keşifsel Veri Analizi (EDA) - Lead Time ve Müşteri Bağlılığı
* **Başlık:** Süreç Uzadıkça Artan Risk
* **İçerik / Anahtar Noktalar:**
  * **Lead Time Faktörü:** İptal edilmeyen rezervasyonlarda ortalama otele giriş ön süresi **70 gün** iken, iptal edilenlerde bu süre **105 gündür**.
  * **Müşteri Bağlılığı:** Otopark talep eden ve özel istek bildiren müşterilerin rezervasyon sadakati çok yüksek olup, iptal oranları sıfıra yaklaşmaktadır.
* **Görsel:** `03_lead_time_iptal.png` ve `08_special_requests_iptal.png`.

---

### SLAYT 6: Veri Temizleme ve Pipeline Mimarisi
* **Başlık:** Ham Veriden Güçlü Modellere
* **İçerik / Anahtar Noktalar:**
  * **Eksik Değerler:** `children` -> 0, `country` -> mod (`PRT`), `agent`/`company` -> 0 ile dolduruldu.
  * **One-Hot Encoding:** Kategorik sütunlar binary forma dönüştürüldü.
  * **Standartlaştırma:** Sayısal özellikler StandardScaler ile normalize edildi.
  * **Pipeline:** Sızıntısız veri eğitimi için scikit-learn Boru Hattı (Pipeline) yapısı kullanıldı.

---

### SLAYT 7: Kurulan Modeller ve Algoritmik Yaklaşım
* **Başlık:** Hangi Algoritmaları Kullandık?
* **İçerik / Anahtar Noktalar:**
  * **Lojistik Regresyon:** Temel istatistiksel doğrusal model.
  * **Karar Ağaçları:** Hızlı, doğrusal olmayan ilişkileri eşik kurallarıyla yakalayan model.
  * **Rastgele Orman (Random Forest):** 200 karar ağacının oylamasına dayanan robust topluluk modeli.
  * **Gradient Boosting:** Hataları sıralı olarak düzeltip optimize eden güçlü sınıflandırıcı.

---

### SLAYT 8: Model Sonuçları ve Karşılaştırma
* **Başlık:** Performans Karşılaştırma Tablosu
* **İçerik:**
  * *Test Seti Performans Sonuçları:*
    | Model | Doğruluk (Acc) | Kesinlik (Prec) | Duyarlılık (Rec) | F1-Skoru | ROC-AUC |
    | :--- | :---: | :---: | :---: | :---: | :---: |
    | Logistic Reg. | %79.71 | %68.39 | %47.61 | 0.5614 | 0.8447 |
    | Decision Tree | %81.93 | %70.83 | %57.37 | 0.6340 | 0.8783 |
    | 🏆 **Random Forest** | **%84.94** | **%77.71** | **%62.80** | **0.6947** | **0.9082** |
    | Gradient Boost. | %83.31 | %74.85 | %58.47 | 0.6565 | 0.8965 |
* **Görsel:** `14_roc_curves.png` (ROC-AUC Eğrileri).

---

### SLAYT 9: Karar Mekanizması ve Önemli Faktörler
* **Başlık:** En Önemli Tahmin Unsurları (Feature Importance)
* **İçerik / Anahtar Noktalar:**
  * Modellerimizin kararlarını en çok etkileyen 3 temel değişken:
    1. **`lead_time` (%12.1):** Rezervasyon yapılan gün ile otele giriş arasındaki süre.
    2. **`adr` (%8.3):** Ortalama oda ücreti (pahalı odaların iptal riski yüksektir).
    3. **`total_of_special_requests` (%5.7):** İletilen özel istek sayısı (bağlılık göstergesi).
* **Görsel:** `15_feature_importance.png`.

---

### SLAYT 10: Sektörel Sonuçlar, Kazanımlar ve Gelecek Vizyon
* **Başlık:** Sektör Modeli Nasıl Uygulamalı?
* **İçerik / Anahtar Noktalar:**
  * **Dinamik Fiyatlandırma:** Yüksek iptal riski olan dönemler ve yüksek lead time'lar için kaparo zorunluluğu.
  * **Müşteri İlişkileri Yönetimi:** Özel istek ve otopark kanallarının teşvik edilmesi yoluyla sadakat oluşturma.
  * **Gelecek İyileştirmeler:** SMOTE ile sınıf dengeleme, hiperparametre optimizasyonu ve SHAP analizi ile model açıklanabilirliği sağlanması.
