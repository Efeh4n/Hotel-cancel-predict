# =============================================================================
# OTEL REZERVASYON İPTAL TAHMİNİ
# Hotel Booking Demand Dataset ile Makine Öğrenmesi Uygulaması
# Tek ve Konsolide Edilmiş Ana Analiz Scripti (Temizleme + EDA + Modelleme)
# =============================================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, roc_curve,
                             ConfusionMatrixDisplay)

# Uyarıları kapat
warnings.filterwarnings('ignore')

# Görseller klasörünü oluştur
os.makedirs("gorseller", exist_ok=True)

# Matplotlib ve Seaborn görsel ayarları
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_theme(style="whitegrid")

# Kurumsal Renk Paleti
YESIL = '#2E7D32'
KIRMIZI = '#C62828'
MAVI = '#1565C0'
TURUNCU = '#E65100'

# =============================================================================
# 1. VERİ YÜKLEME VE TEMİZLEME
# =============================================================================
print("=" * 60)
print("1. VERİ OKUMA VE TEMİZLEME SÜRECİ")
print("=" * 60)

# Veriyi oku
df = pd.read_csv("hotel_bookings.csv")
print(f"Ham veri boyutu: {df.shape[0]} satır, {df.shape[1]} sütun")

# Eksik Değerleri Doldur
df['children'] = df['children'].fillna(0)
df['agent'] = df['agent'].fillna(0)
df['company'] = df['company'].fillna(0)
df['country'] = df['country'].fillna(df['country'].mode()[0])

# Veri Sızıntısı (Data Leakage) Yaratan Sütunları Çıkar
leak_cols = ['reservation_status', 'reservation_status_date']
df.drop(columns=leak_cols, inplace=True, errors='ignore')
print(f"Sızıntı sütunları çıkarıldı: {leak_cols}")

# Tekrarlı Kayıtları Sil (Aşırı öğrenmeyi önler)
dupes = df.duplicated().sum()
df.drop_duplicates(inplace=True)
print(f"Tekrarlı satırlar temizlendi. Silinen satır sayısı: {dupes}")

# Ortalama günlük ücreti (ADR) hatalı girilmiş (negatif) kayıtları filtrele
df = df[df['adr'] >= 0]
total_records = len(df)
print(f"Temizlenmiş benzersiz veri boyutu: {total_records} satır, {df.shape[1]} sütun")

# Genel İptal İstatistikleri
n_canceled = df['is_canceled'].sum()
n_not = total_records - n_canceled
pct_canceled = n_canceled / total_records * 100
pct_not = n_not / total_records * 100
print(f"Genel Durum - İptal Yok: {n_not} (%{pct_not:.1f}) | İptal Var: {n_canceled} (%{pct_canceled:.1f})")

# =============================================================================
# 2. KEŞİFSEL VERİ ANALİZİ (EDA) - PRESTİJ GÖRSELLERİ
# =============================================================================
print("\n" + "=" * 60)
print("2. SUNUM KALİTESİNDE EDA GÖRSELLERİNİN ÜRETİMİ")
print("=" * 60)

# --- 2.1 Rezervasyon İptal Dağılımı (Grafik 1) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
labels = ['İptal Edilmedi (0)', 'İptal Edildi (1)']
vals = [n_not, n_canceled]
colors = [YESIL, KIRMIZI]

bars = ax1.bar(labels, vals, color=colors, edgecolor='white', linewidth=1.2, width=0.5)
ax1.set_title('Rezervasyon İptal Dağılımı', fontsize=13, fontweight='bold', pad=12)
ax1.set_ylabel('Rezervasyon Sayısı', fontsize=11)
ax1.set_ylim(0, max(vals) * 1.18)
for bar, v, p in zip(bars, vals, [pct_not, pct_canceled]):
    ax1.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.02,
             f'{v:,}\n(%{p:.1f})', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

wedges, texts, autotexts = ax2.pie(
    vals, labels=labels, autopct='%1.1f%%', colors=colors,
    startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2),
    textprops={'fontsize': 10})
for at in autotexts:
    at.set_fontweight('bold')
    at.set_fontsize(11)
ax2.set_title('Genel İptal Oranları (%)', fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig("gorseller/01_iptal_dagilimi.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 1 kaydedildi: 01_iptal_dagilimi.png")

# --- 2.2 Otel Türüne Göre İptal Oranı (Grafik 2) ---
fig, ax = plt.subplots(figsize=(9, 5))
hotel_data = {}
for hotel in df['hotel'].unique():
    sub = df[df['hotel'] == hotel]
    hotel_data[hotel] = {
        'İptal Edilmedi': (1 - sub['is_canceled'].mean()) * 100,
        'İptal Edildi': sub['is_canceled'].mean() * 100
    }
hotel_pct = pd.DataFrame(hotel_data).T
hotel_pct[['İptal Edilmedi', 'İptal Edildi']].plot(
    kind='bar', ax=ax, color=[YESIL, KIRMIZI], edgecolor='white', linewidth=0.8, width=0.5)
ax.set_title('Otel Türüne Göre İptal Oranı (%)', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Otel Türü', fontsize=11)
ax.set_ylabel('Oran (%)', fontsize=11)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=11)
ax.set_ylim(0, 110)
ax.legend(fontsize=10)
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', fontsize=10, fontweight='bold', padding=3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/02_otel_turu_iptal.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 2 kaydedildi: 02_otel_turu_iptal.png")

# --- 2.3 Lead Time Dağılımı - 365 Günde Kırpılmış (Grafik 3) ---
fig, ax = plt.subplots(figsize=(11, 5))
clip_val = 365
for val, label, color in zip([0, 1], ['İptal Edilmedi', 'İptal Edildi'], [YESIL, KIRMIZI]):
    data = df[df['is_canceled'] == val]['lead_time'].clip(upper=clip_val)
    ax.hist(data, bins=60, alpha=0.65, label=label, color=color, edgecolor='white')
ax.set_title('Lead Time Dağılımı – İptal Durumuna Göre', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Lead Time (Gün) [365+ gün kırpıldı]', fontsize=11)
ax.set_ylabel('Frekans', fontsize=11)
ax.set_xlim(0, clip_val)
lt_no = df[df['is_canceled'] == 0]['lead_time'].mean()
lt_yes = df[df['is_canceled'] == 1]['lead_time'].mean()
ax.axvline(lt_no, color=YESIL, linestyle='--', linewidth=1.8, label=f'Ort. (İptal Yok): {lt_no:.0f} gün')
ax.axvline(lt_yes, color=KIRMIZI, linestyle='--', linewidth=1.8, label=f'Ort. (İptal Var): {lt_yes:.0f} gün')
ax.legend(fontsize=9, loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/03_lead_time_iptal.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 3 kaydedildi: 03_lead_time_iptal.png")

# --- 2.4 Depozito Türüne Göre İptal Oranı (Grafik 4) ---
fig, ax = plt.subplots(figsize=(9, 5))
dep = df.groupby('deposit_type')['is_canceled'].mean().sort_values(ascending=False) * 100
bars = ax.bar(dep.index, dep.values, color=[KIRMIZI if v > 50 else MAVI for v in dep.values],
              edgecolor='white', linewidth=0.8, width=0.5)
ax.set_title('Deposit Türüne Göre İptal Oranı (%)', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Deposit Türü', fontsize=11)
ax.set_ylabel('İptal Oranı (%)', fontsize=11)
ax.set_ylim(0, 115)
ax.bar_label(bars, fmt='%.1f%%', fontsize=11, fontweight='bold', padding=4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/04_deposit_type_iptal.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 4 kaydedildi: 04_deposit_type_iptal.png")

# --- 2.5 Market Segmentine Göre İptal (Grafik 5) ---
fig, ax = plt.subplots(figsize=(11, 5))
mkt = df.groupby('market_segment')['is_canceled'].mean().sort_values(ascending=False) * 100
bars = ax.bar(mkt.index, mkt.values, color=[KIRMIZI if v > 40 else MAVI for v in mkt.values],
              edgecolor='white', linewidth=0.8, width=0.6)
ax.set_title('Pazar Segmentine Göre İptal Oranı (%)', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Pazar Segmenti', fontsize=11)
ax.set_ylabel('İptal Oranı (%)', fontsize=11)
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right', fontsize=10)
ax.set_ylim(0, 115)
ax.bar_label(bars, fmt='%.1f%%', fontsize=9, fontweight='bold', padding=4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/05_market_segment_iptal.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 5 kaydedildi: 05_market_segment_iptal.png")

# --- 2.6 Müşteri Türüne Göre İptal (Grafik 6) ---
fig, ax = plt.subplots(figsize=(9, 5))
cust = df.groupby('customer_type')['is_canceled'].mean().sort_values(ascending=False) * 100
bars = ax.bar(cust.index, cust.values, color=[KIRMIZI if v > 40 else MAVI for v in cust.values],
              edgecolor='white', linewidth=0.8, width=0.5)
ax.set_title('Müşteri Türüne Göre İptal Oranı (%)', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Müşteri Türü', fontsize=11)
ax.set_ylabel('İptal Oranı (%)', fontsize=11)
ax.set_ylim(0, 115)
ax.bar_label(bars, fmt='%.1f%%', fontsize=11, fontweight='bold', padding=4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/06_customer_type_iptal.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 6 kaydedildi: 06_customer_type_iptal.png")

# --- 2.7 Geçmiş İptal Sayısına Göre (Grafik 7) ---
fig, ax = plt.subplots(figsize=(9, 5))
prev = df[df['previous_cancellations'] <= 10].groupby('previous_cancellations')['is_canceled'].mean() * 100
bars = ax.bar(prev.index, prev.values, color=[KIRMIZI if v > 50 else MAVI for v in prev.values],
              edgecolor='white', linewidth=0.8)
ax.set_title('Geçmiş İptal Sayısına Göre Mevcut İptal Oranı (%)', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Önceki İptal Sayısı', fontsize=11)
ax.set_ylabel('İptal Oranı (%)', fontsize=11)
ax.set_ylim(0, 115)
ax.bar_label(bars, fmt='%.0f%%', fontsize=10, fontweight='bold', padding=3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/07_previous_cancellations.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 7 kaydedildi: 07_previous_cancellations.png")

# --- 2.8 Özel İstek Sayısına Göre (Grafik 8) ---
fig, ax = plt.subplots(figsize=(9, 5))
sr = df.groupby('total_of_special_requests')['is_canceled'].mean() * 100
bars = ax.bar(sr.index, sr.values, color=[KIRMIZI if v > 30 else MAVI for v in sr.values],
              edgecolor='white', linewidth=0.8)
ax.set_title('Özel İstek Sayısına Göre İptal Oranı (%)', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Özel İstek Sayısı', fontsize=11)
ax.set_ylabel('İptal Oranı (%)', fontsize=11)
ax.set_ylim(0, 60)
ax.bar_label(bars, fmt='%.1f%%', fontsize=10, fontweight='bold', padding=3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/08_special_requests_iptal.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 8 kaydedildi: 08_special_requests_iptal.png")

# --- 2.9 Otopark Talebine Göre (Grafik 9) ---
fig, ax = plt.subplots(figsize=(8, 5))
park = df[df['required_car_parking_spaces'] <= 3].groupby('required_car_parking_spaces')['is_canceled'].mean() * 100
bars = ax.bar(park.index.astype(str), park.values, color=[KIRMIZI if v > 30 else MAVI for v in park.values],
              edgecolor='white', linewidth=0.8, width=0.5)
ax.set_title('Otopark Talebine Göre İptal Oranı (%)', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('Talep Edilen Otopark Sayısı', fontsize=11)
ax.set_ylabel('İptal Oranı (%)', fontsize=11)
ax.set_ylim(0, 60)
ax.bar_label(bars, fmt='%.1f%%', fontsize=11, fontweight='bold', padding=3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/09_otopark_iptal.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 9 kaydedildi: 09_otopark_iptal.png")

# --- 2.10 Aylara Göre İptal Oranları ve Rezervasyon Yoğunluğu (Grafik 10) ---
month_order = ['January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December']
month_tr = ['Oca', 'Şub', 'Mar', 'Nis', 'May', 'Haz', 'Tem', 'Ağu', 'Eyl', 'Eki', 'Kas', 'Ara']
df['arrival_date_month'] = pd.Categorical(df['arrival_date_month'], categories=month_order, ordered=True)

fig, ax1 = plt.subplots(figsize=(13, 5))
monthly_rate = df.groupby('arrival_date_month')['is_canceled'].mean() * 100
monthly_count = df.groupby('arrival_date_month').size()

ax1.bar(range(12), monthly_count.values, color=MAVI, alpha=0.4, label='Toplam Rezervasyon', width=0.6)
ax1.set_ylabel('Rezervasyon Sayısı', fontsize=11, color=MAVI)
ax1.set_xlabel('Ay', fontsize=11)
ax1.set_xticks(range(12))
ax1.set_xticklabels(month_tr, fontsize=10)

ax2 = ax1.twinx()
ax2.plot(range(12), monthly_rate.values, color=KIRMIZI, marker='o', linewidth=2.5,
         markersize=7, label='İptal Oranı (%)', zorder=5)
ax2.set_ylabel('İptal Oranı (%)', fontsize=11, color=KIRMIZI)
ax2.set_ylim(0, 60)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc='upper left')
ax1.set_title('Aylara Göre Rezervasyon Sayısı ve İptal Oranı', fontsize=13, fontweight='bold', pad=12)
ax1.spines['top'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/10_aylik_dagilim.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 10 kaydedildi: 10_aylik_dagilim.png")

# --- 2.11 ADR Dağılımı - Ortalama Günlük Ücret (Grafik 11) ---
fig, ax = plt.subplots(figsize=(10, 5))
data0 = df[df['is_canceled'] == 0]['adr']
data1 = df[df['is_canceled'] == 1]['adr']
data0 = data0[data0 < data0.quantile(0.99)]
data1 = data1[data1 < data1.quantile(0.99)]

ax.hist(data0, bins=60, alpha=0.65, color=YESIL, label=f'İptal Edilmedi (ort. {data0.mean():.1f} €)', edgecolor='white')
ax.hist(data1, bins=60, alpha=0.65, color=KIRMIZI, label=f'İptal Edildi (ort. {data1.mean():.1f} €)', edgecolor='white')
ax.axvline(data0.mean(), color=YESIL, linestyle='--', linewidth=2)
ax.axvline(data1.mean(), color=KIRMIZI, linestyle='--', linewidth=2)
ax.set_title('ADR (Ortalama Günlük Ücret) – İptal Durumuna Göre', fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel('ADR (€)', fontsize=11)
ax.set_ylabel('Frekans', fontsize=11)
ax.legend(fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig("gorseller/11_adr_iptal.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 11 kaydedildi: 11_adr_iptal.png")

# --- 2.12 Korelasyon Matrisi (Grafik 12) ---
num_cols_corr = ['lead_time', 'stays_in_weekend_nights', 'stays_in_week_nights',
                 'adults', 'children', 'babies', 'previous_cancellations',
                 'previous_bookings_not_canceled', 'booking_changes',
                 'days_in_waiting_list', 'adr', 'required_car_parking_spaces',
                 'total_of_special_requests', 'is_canceled']
corr = df[num_cols_corr].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(13, 10))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
            cmap='coolwarm', center=0, vmin=-0.6, vmax=0.6,
            linewidths=0.5, ax=ax, annot_kws={'size': 8},
            cbar_kws={'label': 'Pearson r'})
ax.set_title('Sayısal Değişkenler Korelasyon Matrisi (Pearson r)', fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig("gorseller/12_korelasyon_matrisi.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 12 kaydedildi: 12_korelasyon_matrisi.png")

# =============================================================================
# 3. VERİ ÖN İŞLEME VE MODEL EĞİTİMİ
# =============================================================================
print("\n" + "=" * 60)
print("3. VERİ ÖN İŞLEME VE MODEL EĞİTİM SÜRECİ")
print("=" * 60)

TARGET = 'is_canceled'
feature_cols = [c for c in df.columns if c != TARGET]
X = df[feature_cols].copy()
y = df[TARGET].copy()

# Değişken Tiplerini Belirle
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
num_cols_model = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"Kategorik değişken sayısı: {len(cat_cols)}")
print(f"Sayısal değişken sayısı: {len(num_cols_model)}")

# Tren - Test Ayrımı (%20 Test, Denge Korumalı)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Eğitim Seti Boyutu: {X_train.shape[0]} satır")
print(f"Test Seti Boyutu: {X_test.shape[0]} satır")

# Pipeline Preprocessor Tanımla (Bilgi Sızıntısını Keser)
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), num_cols_model),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
])

# Modelleri Tanımla
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\nModel eğitiliyor: {name}...")
    pipe = Pipeline([('prep', preprocessor), ('clf', model)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    report = classification_report(y_test, y_pred, output_dict=True)

    results[name] = {
        'pipeline': pipe,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'accuracy': acc,
        'roc_auc': roc,
        'report': report
    }

    print(f"-> Başarı Oranı (Accuracy): {acc:.4f}")
    if roc:
        print(f"-> ROC-AUC Değeri: {roc:.4f}")

# =============================================================================
# 4. MODEL SONUÇLARININ KARŞILAŞTIRILMASI VE EVAL GÖRSELLERİ
# =============================================================================
print("\n" + "=" * 60)
print("4. MODEL DEĞERLENDİRME VE GÖRSELLEŞTİRME")
print("=" * 60)

summary_rows = []
for name, r in results.items():
    rep = r['report']
    row = {
        'Model': name,
        'Accuracy': round(r['accuracy'], 4),
        'Precision (1)': round(rep['1']['precision'], 4),
        'Recall (1)': round(rep['1']['recall'], 4),
        'F1-Score (1)': round(rep['1']['f1-score'], 4),
        'ROC-AUC': round(r['roc_auc'], 4) if r['roc_auc'] else '-'
    }
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df.set_index('Model', inplace=True)
print("\nModel Karşılaştırma Sonuçları:")
print(summary_df.to_string())

# CSV Dosyasına Kaydet
summary_df.to_csv("model_sonuclari.csv")
print("\n✓ Model karşılaştırma tablosu 'model_sonuclari.csv' olarak kaydedildi.")

# --- 4.1 Confusion Matrix (Grafik 13) ---
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes = axes.flatten()
for idx, (name, r) in enumerate(results.items()):
    cm = confusion_matrix(y_test, r['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=['İptal Yok', 'İptal Var'])
    disp.plot(ax=axes[idx], colorbar=False, cmap='Blues')
    axes[idx].set_title(name, fontsize=11, fontweight='bold')
plt.suptitle('Confusion Matrix - Tüm Modeller', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig("gorseller/13_confusion_matrices.png", bbox_inches='tight')
plt.close()
print("✓ Grafik 13 kaydedildi: 13_confusion_matrices.png")

# --- 4.2 ROC Curves (Grafik 14) ---
fig, ax = plt.subplots(figsize=(9, 6))
colors_roc = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63']
for (name, r), color in zip(results.items(), colors_roc):
    if r['y_prob'] is not None:
        fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
        ax.plot(fpr, tpr, label=f"{name} (AUC={r['roc_auc']:.3f})", color=color, linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Rastlantısal')
ax.set_title('ROC Eğrileri - Tüm Modeller', fontsize=13, fontweight='bold')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig("gorseller/14_roc_curves.png")
plt.close()
print("✓ Grafik 14 kaydedildi: 14_roc_curves.png")

# --- 4.3 Feature Importance (Grafik 15) ---
rf_pipe = results['Random Forest']['pipeline']
rf_model = rf_pipe.named_steps['clf']
prep = rf_pipe.named_steps['prep']

num_feature_names = num_cols_model
cat_feature_names = list(prep.named_transformers_['cat'].get_feature_names_out(cat_cols))
all_feature_names = num_feature_names + cat_feature_names

importances = rf_model.feature_importances_
feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(11, 6))
feat_imp.head(20).plot(kind='bar', ax=ax, color='#673AB7', edgecolor='white')
ax.set_title('Random Forest - En Önemli 20 Özellik', fontsize=13, fontweight='bold')
ax.set_ylabel('Önem Skoru')
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha='right')
plt.tight_layout()
plt.savefig("gorseller/15_feature_importance.png")
plt.close()
print("✓ Grafik 15 kaydedildi: 15_feature_importance.png")

print("\n" + "=" * 60)
print("BAŞARIYLA TAMAMLANDI! TERTEMİZ PROJE KLASÖRÜ HAZIR.")
print("=" * 60)
