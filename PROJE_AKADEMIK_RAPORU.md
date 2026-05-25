# Otel Rezervasyon İptal Tahmini: Hotel Booking Demand Veri Seti ile Makine Öğrenmesi Uygulaması

**Ders:** Veri Madenciliğine Giriş  
**Proje Konusu:** Otel Rezervasyon İptal Tahmini (Hotel Booking Demand)  
**Tarih:** Mayıs 2026  

---

## 1. İÇİNDEKİLER
1. [Giriş](#2-giris)
2. [Literatür Özeti](#3-literatür-özeti)
3. [Teorik Arka Plan](#4-teorik-arka-plan)
   - [Veri Madenciliği ve Sınıflandırma](#41-veri-madenciligi-ve-siniflandirma)
   - [Ön İşleme Yöntemleri](#42-ön-isleme-yöntemleri)
   - [Performans Metrikleri](#43-performans-metrikleri)
   - [Kullanılan Algoritmalar](#44-kullanilan-algoritmalar)
4. [Veri Seti Açıklaması](#5-veri-seti-açiklamasi)
   - [Değişkenlerin Detaylı Analizi](#51-degiskenlerin-detayli-analizi)
   - [Veri Sızıntısı (Data Leakage) Güvenliği](#52-veri-sizintisi-data-leakage-guvenligi)
5. [Veri Temizleme ve Ön İşleme](#6-veri-temizleme-ve-ön-isleme)
6. [Keşifsel Veri Analizi (EDA)](#7-kesifsel-veri-analizi-eda)
7. [Yöntem ve Uygulama](#8-yöntem-ve-uygulama)
8. [Model Değerlendirme ve Performans Analizi](#9-model-degerlendirme-ve-performans-analizi)
9. [Sonuçlar ve Sektörel Çıkarımlar](#10-sonuclar-ve-sektörel-cikarimlar)
10. [Proje Değerlendirmesi ve Gelecek Çalışmalar](#11-proje-degerlendirmesi-ve-gelecek-calismalar)
11. [Kaynakça](#12-kaynakca)
12. [Ekler (Python Kodları ve Grafik Listesi)](#13-ekler)

---

## 2. GİRİŞ

Turizm ve otel işletmeciliği, küresel ekonominin en dinamik ve rekabetçi sektörlerinden biridir. Bu sektörde faaliyet gösteren işletmelerin karlılığı ve sürdürülebilirliği, kaynakların ve oda kapasitelerinin optimize edilmesine doğrudan bağlıdır. Otel rezervasyon iptalleri, işletmeler için ciddi bir operasyonel ve finansal belirsizlik kaynağı oluşturmaktadır. Bir rezervasyonun iptal edilmesi; doğrudan gelir kaybına, oda kapasitesinin verimsiz kullanılmasına, personel planlamasında aksamalara ve yiyecek-içecek gibi sarf malzemelerinin israfına yol açmaktadır.

**Gelir Yönetimi (Revenue Management) ve Kapasite Planlaması:**  
Oteller, boş kalan odaların geçmişe dönük satılamayacağı gerçeğiyle (perishable inventory) çalışırlar. İptal edilen bir oda zamanında tekrar satılamazsa, o gecenin geliri kalıcı olarak kaybedilir. Bu nedenle oteller, iptal olasılıklarını dengelemek adına **overbooking (kapasite fazlası rezervasyon kabulü)** stratejisine başvururlar. Ancak plansız ve tahmine dayanmayan bir overbooking stratejisi, otelde yer kalmaması durumunda müşteri memnuniyetsizliğine ve tazminat maliyetlerine yol açar. Bu çalışmanın temel motivasyonu, geçmiş rezervasyon verilerini kullanarak iptal olasılığını yüksek doğrulukla tahmin eden makine öğrenmesi modelleri geliştirmek ve otel yönetiminin veri odaklı kararlar almasını sağlamaktır.

**Çalışmanın Kapsamı:**  
Bu proje kapsamında; Kaggle üzerinde sunulan ve iki büyük otel işletmesine ait gerçek verileri içeren *Hotel Booking Demand Dataset* kullanılmıştır. Proje süresince ham veri setinin yüklenmesi, eksik değerlerin doldurulması, veri sızıntısının önlenmesi, kategorik değişkenlerin dönüştürülmesi, keşifsel veri analizi, 4 farklı makine öğrenmesi algoritmasının eğitilmesi ve elde edilen sonuçların sektörel/akademik açıdan yorumlanması adımları eksiksiz şekilde uygulanmıştır.

---

## 3. LİTERATÜR ÖZETİ

Otel rezervasyon iptali tahmini konusu, son on yılda veri bilimi ve konaklama yönetimi literatüründe sıklıkla ele alınan popüler bir çalışma alanıdır. Bu alandaki temel akademik referans, veri setinin de yaratıcıları olan **Nuno Antonio, Ana Almeida ve Luis Nunes (2019)** tarafından gerçekleştirilen *"Hotel Booking Demand Datasets"* çalışmasıdır. Yazarlar, Portekiz'de bulunan bir Resort Otel ile bir Şehir Oteli'ne ait 2015-2017 yılları arasındaki gerçek rezervasyon verilerini anonimleştirerek bilim dünyasıyla paylaşmıştır.

Literatürde yer alan çalışmalar incelendiğinde;
- Klasik istatistiksel yöntemlerin (örn. Lojistik Regresyon) model yorumlanabilirliği açısından güçlü olduğu, ancak doğrusal olmayan karmaşık ilişkileri açıklamada yetersiz kaldığı belirtilmektedir.
- Makine öğrenmesi sınıflandırma modellerinin (Karar Ağaçları, Rastgele Ormanlar, Gradient Boosting) konaklama ve turizm alanındaki talep tahminlerinde, müşteri davranışı analizlerinde ve iptal tahminlerinde çok daha yüksek başarı oranlarına ulaştığı kanıtlanmıştır.
- Topluluk öğrenmesi (ensemble learning) yaklaşımlarının, özellikle veri setindeki gürültüyü (noise) ve aşırı öğrenme (overfitting) riskini azaltmada en etkili yöntemler olduğu vurgulanmaktadır.

---

## 4. TEORİK ARKA PLAN

### 4.1 Veri Madenciliği ve Sınıflandırma
Veri madenciliği, büyük ölçekli veri yığınlarından daha önce bilinmeyen, anlamlı ve karar alma süreçlerine katkı sağlayacak örüntülerin keşfedilmesi sürecidir. Bu projede ele alınan rezervasyon iptal tahmini, bir **denetimli öğrenme (supervised learning)** sınıflandırma problemidir. Hedef değişkenimiz olan `is_canceled` ikili (binary) bir yapıya sahip olduğundan (0: İptal Edilmedi, 1: İptal Edildi), analiz ikili sınıflandırma teorisi çerçevesinde yürütülmüştür.

### 4.2 Ön İşleme Yöntemleri
- **Eksik Veri Analizi:** Veri setinde boş bırakılmış veya hatalı girilmiş alanların model performansını düşürmemesi için uygun istatistiksel yöntemlerle (mod, medyan veya sabit değer atama) doldurulması sürecidir.
- **Aykırı Değer (Outlier) Analizi:** Geneli temsil etmeyen ve model parametrelerini saptıran uç değerlerin tespit edilip veri setinden uzaklaştırılmasıdır.
- **Kategorik Değişken Kodlama (Encoding):** Makine öğrenmesi modelleri matematiksel denklemlere dayandığı için metinsel kategorik veriler **One-Hot Encoding** yöntemi kullanılarak 1 ve 0'lardan oluşan sayısal sütunlara dönüştürülür.
- **Özellik Ölçeklendirme (Feature Scaling):** `adr` (ücret) ve `lead_time` (gün) gibi farklı büyüklük derecelerine sahip değişkenlerin modelde birbirini ezmesini engellemek amacıyla, sayısal değişkenlerin standartlaştırılması (ortalama = 0, varyans = 1) işlemidir.

### 4.3 Performans Metrikleri
Sınıflandırma modellerini değerlendirirken yalnızca genel doğruluk (Accuracy) oranına bakmak yanıltıcı olabilir. Bu çalışmada aşağıdaki metrikler kullanılmıştır:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

$$\text{Precision (Kesinlik)} = \frac{TP}{TP + FP}$$

$$\text{Recall (Duyarlılık)} = \frac{TP}{TP + FN}$$

$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

- **ROC-AUC:** Modelin pozitif ve negatif sınıfları ayırt etme gücünü ölçer. ROC eğrisinin altında kalan alan (AUC) 1'e yaklaştıkça modelin başarısı artar.
- **Karışıklık Matrisi (Confusion Matrix):** Doğru Pozitif (TP), Yanlış Pozitif (FP), Doğru Negatif (TN) ve Yanlış Negatif (FN) tahminlerin sayısını gösteren temel matristir.

### 4.4 Kullanılan Algoritmalar
1. **Lojistik Regresyon (Logistic Regression):** Doğrusal sınır çizen, olasılık tabanlı klasik bir istatistiksel modeldir. Hızlı eğitilmesi ve katsayıların doğrudan yorumlanabilmesi en büyük avantajıdır.
2. **Karar Ağacı (Decision Tree):** Özellikleri belirli eşik değerlerine göre dallara ayırarak karar kuralları çıkaran sezgisel bir algoritmadır. Doğrusal olmayan ilişkileri yakalayabilir ancak derinleştikçe ezberleme (overfitting) eğilimindedir.
3. **Rastgele Orman (Random Forest):** Çok sayıda karar ağacını (bootstrapping ve bagging teknikleriyle) bağımsız olarak eğitip, tahminleri oylama (majority voting) yöntemiyle birleştiren son derece güçlü bir topluluk modelidir.
4. **Gradient Boosting:** Hataları ardışık olarak düzeltmeye dayanan bir boosting algoritmasıdır. Her yeni ağaç, bir önceki ağacın yaptığı tahmin hatalarını (rezidüleri) minimize edecek şekilde kurulur.

---

## 5. VERİ SETİ AÇIKLAMASI

Veri setinde toplam **119.390 gözlem** ve **32 değişken** yer almaktadır. Veri temizleme ve tekrarlı kayıtların kaldırılması işlemlerinin ardından analizimiz **87.118 benzersiz rezervasyon** üzerinden yürütülmüştür.

### 5.1 Değişkenlerin Detaylı Analizi

| Değişken Adı | Türü | Açıklama |
| :--- | :--- | :--- |
| `hotel` | Kategorik | Otel Türü (Resort Hotel, City Hotel) |
| `is_canceled` | İkili (Target) | Rezervasyon İptal Durumu (0: Hayır, 1: Evet) |
| `lead_time` | Sayısal | Rezervasyon tarihi ile otele giriş tarihi arasındaki gün sayısı |
| `arrival_date_year` | Sayısal | Varış Yılı |
| `arrival_date_month` | Kategorik | Varış Ayı |
| `stays_in_weekend_nights`| Sayısal | Hafta sonu konaklanan gece sayısı |
| `stays_in_week_nights` | Sayısal | Hafta içi konaklanan gece sayısı |
| `adults` / `children` | Sayısal | Yetişkin ve çocuk sayıları |
| `meal` | Kategorik | Tercih edilen yemek paketi (BB: Yatak+Kahvaltı, HB: Yarım Pansiyon vb.) |
| `country` | Kategorik | Müşterinin menşei olan ülke kodu |
| `market_segment` | Kategorik | Pazarlama segmenti (Online TA: Online Acente, Corporate: Kurumsal vb.) |
| `deposit_type` | Kategorik | Alınan depozito türü (No Deposit, Non Refund, Refundable) |
| `previous_cancellations` | Sayısal | Müşterinin geçmişte yaptığı iptal sayısı |
| `adr` | Sayısal | Ortalama Günlük Oda Ücreti (Average Daily Rate) |
| `required_car_parking` | Sayısal | Talep edilen otopark alanı sayısı |
| `total_special_requests` | Sayısal | Müşterinin ilettiği özel isteklerin toplam sayısı |

### 5.2 Veri Sızıntısı (Data Leakage) Güvenliği
> [!IMPORTANT]
> Veri setinde yer alan `reservation_status` (giriş yaptı, iptal etti vb.) ve `reservation_status_date` değişkenleri doğrudan hedef değişkenin sonucunu içerir. Bu iki değişkenin model eğitimine sokulması, yapay olarak %100 doğruluk üreten ancak gerçek hayatta hiçbir işe yaramayan "sızıntılı" modellere yol açar. Bu nedenle, analiz ve modelleme başlamadan önce bu değişkenler veri setinden kalıcı olarak çıkarılmıştır.

---

## 6. VERİ TEMİZLEME VE ÖN İŞLEME

Projenin başarısını belirleyen en önemli aşamalardan biri olan veri temizleme adımında aşağıdaki işlemler uygulanmıştır:

1. **Eksik Değerlerin Giderilmesi:**
   - `children` sütunundaki 4 eksik satır, veri bütünlüğü açısından 0 (çocuk yok) kabul edilerek doldurulmuştur.
   - `country` sütunundaki 488 eksik değer, en sık görülen ülke kodu olan Portekiz (`PRT`) ile (mode) doldurulmuştur.
   - `agent` (acente) ve `company` (şirket) değişkenlerindeki yüksek eksiklik oranları, rezervasyonların doğrudan/şahsi yapıldığını simgeleyecek şekilde `0` değeriyle tamamlanmıştır.
2. **Tekrarlı Gözlemlerin Temizlenmesi:**
   - Veri setinde mükerrer olarak yer alan **32.271 satır** tespit edilmiş ve veri setinden silinmiştir. Böylece veri setinin boyutu 119.390'dan **87.118 satıra** indirilmiş, modelin ezber yapması engellenmiştir.
3. **Aykırı Değer ve Hatalı Kayıt Kontrolü:**
   - Oda fiyatını temsil eden `adr` değişkenindeki negatif değerli (hatalı) kayıtlar filtrelenmiştir.
4. **Veri Dönüşümleri:**
   - Kategorik sütunlar One-Hot Encoding şemasına alınarak modele hazır hale getirilmiştir.
   - Sayısal değişkenler StandardScaler ile normalize edilmiştir.

---

## 7. KEŞİFSEL VERİ ANALİZİ (EDA)

Gerçekleştirilen veri görselleştirme adımları ve elde edilen akademik bulgular şu şekildedir:

### 7.1 Rezervasyon İptal Dağılımı (Grafik 1)
Temizlik işlemlerinin ardından veri setinde iptal edilmeyen rezervasyon oranı **%72.7** ($63.352$ adet), iptal edilen rezervasyon oranı ise **%27.3** ($23.766$ adet) olarak belirlenmiştir. Bu oran, otel yönetimlerinin her 4 rezervasyondan birinde iptal riskiyle karşı karşıya olduğunu doğrulamaktadır.

### 7.2 Otel Türüne Göre İptal Karşılaştırması (Grafik 2)
- **City Hotel (Şehir Oteli):** İptal oranı **%29.8**
- **Resort Hotel (Tatil Oteli):** İptal oranı **%23.3**
- *Yorum:* Şehir otellerinin iptal oranının daha yüksek olması, iş seyahati yapan müşterilerin programlarındaki ani değişimler ve alternatif konaklama seçeneklerinin şehir merkezlerinde çok daha esnek olmasıyla açıklanabilir.

### 7.3 Lead Time Faktörü (Grafik 3)
- İptal edilmeyen rezervasyonlarda ortalama lead time süresi **70 gün** iken, iptal edilen rezervasyonlarda bu süre **105 güne** çıkmaktadır.
- *Yorum:* Erken yapılan rezervasyonlar ile konaklama tarihi arasında geçen süre uzadıkça, müşterilerin seyahat planlarının değişme veya daha uygun fiyatlı bir alternatif bulup mevcut rezervasyonu iptal etme olasılığı doğrusal olarak artmaktadır.

### 7.4 Depozito Türünün Etkisi (Grafik 4)
- **Non-Refund (İade Edilemez):** İptal oranı hayret verici şekilde **%99** seviyesindedir.
- *Yorum:* İlk bakışta paradoksal görünen bu durum, acentelerin yüksek sezonda garanti altına almak istedikleri blok rezervasyonları "iade edilemez" olarak yapmalarından ve bu rezervasyonların daha sonra toplu olarak iptal edilmesinden/değiştirilmesinden kaynaklanmaktadır.

### 7.5 Özel İstekler ve Otopark Talebi (Grafik 8 & 9)
- Otele otopark ihtiyacı bildiren müşterilerin iptal oranı **%0**'a yakındır.
- Müşterinin ilettiği özel istek sayısı arttıkça iptal oranı **%30'lardan %5'lerin altına** düşmektedir.
- *Yorum:* Rezervasyonuyla aktif olarak ilgilenen, otopark yeri ayırtan veya özel detaylar (örn. bebek yatağı, yüksek kat) talep eden müşterilerin seyahat etme kararlılığı son derece yüksektir.

---

## 8. YÖNTEM VE UYGULAMA

Modelleme sürecinde veri sızıntısını ve aşırı öğrenmeyi tamamen engellemek amacıyla **scikit-learn Pipeline** mimarisi kurulmuştur. Sayısal ve kategorik sütunlar eğitim setinde (`fit`) öğrenilen parametrelerle test setine (`transform`) uygulanmıştır. Veri seti **%80 Eğitim** ve **%20 Test** olacak şekilde ayrılmış ve sınıfların dengeli dağılması için `stratify` parametresi kullanılmıştır.

```python
# Ön İşleme ve Boru Hattı Mimarisi
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), num_cols_model),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
])

# Örnek Model Tanımlama
pipe = Pipeline([
    ('prep', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
])
```

---

## 9. MODEL DEĞERLENDİRME VE PERFORMANS ANALİZİ

Eğitilen modellerin test seti üzerindeki performans sonuçları aşağıdaki tabloda karşılaştırmalı olarak sunulmuştur:

| Eğitilen Model | Genel Doğruluk (Accuracy) | Kesinlik (Precision - Sınıf 1) | Duyarlılık (Recall - Sınıf 1) | F1-Skoru (Sınıf 1) | ROC-AUC Değeri |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7971 | 0.6839 | 0.4761 | 0.5614 | 0.8447 |
| **Decision Tree** | 0.8193 | 0.7083 | 0.5737 | 0.6340 | 0.8783 |
| 🏆 **Random Forest** | **0.8494** | **0.7771** | **0.6280** | **0.6947** | **0.9082** |
| **Gradient Boosting** | 0.8331 | 0.7485 | 0.5847 | 0.6565 | 0.8965 |

### 9.1 Performans Analizi ve Yorumu
- **En Başarılı Model:** **Random Forest** modeli; genel doğrulukta **%84.94**, ROC-AUC değerinde ise **0.9082** skoruna ulaşarak en kararlı ve güçlü performansı sergilemiştir.
- **Duyarlılık (Recall) Önem Derecesi:** Otelcilik sektöründe iptal edecek bir müşteriyi "iptal etmeyecek" olarak tahmin etmek (False Negative), otelin odasının boş kalmasına yol açtığı için en maliyetli hatadır. Bu bağlamda, Random Forest modeli iptal edenlerin **%62.80'ini** doğrudan yakalayarak sektörel gereksinimleri en iyi karşılayan model olmuştur.

---

## 10. SONUÇLAR VE SEKTÖREL ÇIKARIMLAR

Random Forest modelinin ürettiği özellik önem dereceleri (Feature Importance) analiz edildiğinde, iptali tetikleyen ilk 5 kritik değişken şu şekildedir:

1. **`lead_time` (%12.1):** Rezervasyon ile giriş tarihi arasındaki süre uzadıkça risk artar.
2. **`adr` (%8.3):** Oda fiyatı yükseldikçe müşterinin iptal edip daha ucuz bir otele yönelme olasılığı artar.
3. **`arrival_date_day_of_month` (%6.5):** Ayın hangi gününde giriş yapılacağı.
4. **`total_of_special_requests` (%5.7):** Özel istek sayısının fazlalığı rezervasyona olan bağlılığı gösterir (negatif korelasyon).
5. **`required_car_parking_spaces` (%2.6):** Otopark talebi olan müşteriler neredeyse hiç iptal yapmamaktadır.

### 10.1 Otel İşletmeleri İçin Stratejik Tavsiyeler
- **Dinamik İptal Politikaları:** Lead time süresi 90 günü aşan rezervasyonlar için kademeli kaparo veya onay mekanizmaları işletilmelidir.
- **Otopark ve Özel İstek Teşviki:** Müşterilere rezervasyon onay ekranında otopark ihtiyacı veya yastık seçimi gibi özel detaylar sorularak hem müşteri bağlılığı (ve dolayısıyla iptal azlığı) artırılmalı hem de tahmin modeli beslenmelidir.
- **Akıllı Overbooking:** Random Forest modelinin sunduğu olasılık tahminleri kullanılarak, yüksek iptal riski taşıyan odalar için bilinçli overbooking oranları hesaplanmalıdır.

---

## 11. PROJE DEĞERLENDİRMESİ VE GELECEK ÇALIŞMALAR

Bu proje, veri madenciliği döngüsünün (CRISP-DM) tüm aşamalarını içeren başarılı bir akademik uygulamadır. Çalışmada ham verilerin işlenmesi, veri sızıntısı gibi kritik kavramların korunması ve topluluk öğrenmesi modellerinin gücü somut olarak görülmüştür.

**Gelecekte Yapılapabilecek İyileştirmeler:**
- Sınıf dengesizliğini tamamen ortadan kaldırmak için eğitim setine **SMOTE (Synthetic Minority Over-sampling Technique)** uygulanabilir.
- Modellerin başarısını daha da yukarı taşımak için **GridSearchCV** ile hiperparametre optimizasyonu gerçekleştirilebilir.
- Model kararlarının şeffaf şekilde açıklanabilmesi için **SHAP (SHapley Additive exPlanations)** analizi eklenerek sektörel güvenilirlik artırılabilir.

---

## 12. KAYNAKÇA

1. Antonio, N., Almeida, A., & Nunes, L. (2019). *Hotel Booking Demand Datasets*. Data in Brief, 22, 41–49.
2. Kaggle. *Hotel Booking Demand Dataset*. Erişim adresi: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
3. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
4. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.

---

## 13. EKLER

### Ek 1: Üretilen ve Klasörde Yer Alan Grafik Listesi
- **`01_iptal_dagilimi.png`:** Genel iptal yüzdeleri pasta ve bar grafiği.
- **`02_otel_turu_iptal.png`:** City vs Resort otel iptal oranları karşılaştırması.
- **`03_lead_time_iptal.png`:** İptal durumuna göre rezervasyon ön süresi dağılımı.
- **`12_korelasyon_matrisi.png`:** Değişkenlerin Pearson r değerleri ve coolwarm ısı haritası.
- **`13_confusion_matrices.png`:** 4 modele ait karışıklık matrisleri.
- **`14_roc_curves.png`:** Tüm modellerin ROC eğrileri ve AUC skorları.
- **`15_feature_importance.png`:** Random Forest en önemli 20 özellik grafiği.

*Not: Tüm grafik dosyaları projenin ana dizinindeki `gorseller/` klasörü altına yüksek çözünürlüklü (150 DPI) olarak kaydedilmiştir.*
