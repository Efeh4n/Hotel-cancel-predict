#!/bin/bash
# Otel Rezervasyon İptal Tahmini Projesi Çalıştırıcı
# Bu script proje için oluşturulan sanal ortamı (.venv) kullanarak analiz.py'yi çalıştırır.

echo "============================================================"
echo "🚀 Otel Rezervasyon İptal Tahmini Analiz Scripti Başlatılıyor..."
echo "============================================================"

# Sanal ortam python'ını kullanarak analiz.py'yi çalıştır
./.venv/bin/python3 analiz.py

echo "============================================================"
echo "✅ Analiz tamamlandı. Sonuçlar ve grafikler başarıyla üretildi."
echo "============================================================"
