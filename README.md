# E-Ticaret Sipariş İade Riski Tahmini (Puan Kartı)

Bir siparişin 30 gün içinde iptal/iade edilme riskini tahmin eder; her siparişe
0–1000 güven puanı ve A–E risk notu verir. Veri Madenciliği dersi projesidir.

## Sonuçlar (gelecek dönem testi)

| Ölçüt | Değer |
|---|---|
| Test ROC-AUC | 0,726 |
| İade oranı: A notu / E notu | %4,5 / %39,4 |
| E notunun yakaladığı iadeler | Siparişlerin %10,9'u ile %28,8 |

## Çalıştırma

Python 3.10+ gerekir. Windows'ta:

- `baslat.bat`: web arayüzünü açar.
- `defteri_ac.bat`: analiz defterini açar.

Diğer sistemlerde:

```bash
pip install -r requirements.txt
streamlit run uygulama.py
jupyter notebook iade_analizi.ipynb
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `eticaret.py` | Temizleme, iade eşleştirme, özellikler, `PuanKarti`, `not_ver` |
| `iade_analizi.ipynb` | 11 adımlık analiz |
| `iade_analizi.html` | Defterin tarayıcıda okunabilen çıktısı |
| `uygulama.py` | Streamlit arayüzü |
| `veri/` | Sıkıştırılmış veri seti |

## Yöntem

Sipariş düzeyinde etiketleme, sızıntı denetimi, zamana göre bölme, WoE ve
lojistik regresyon ile puan kartı, model karşılaştırması, K-Means ve Apriori.

## Sınırlılıklar

İptal ile fiziksel iade ayrılamaz; eşleştirme LIFO varsayımına dayanır; müşteri
numarası olmayan satışlar dışarıdadır; veri 2009–2011 dönemine aittir.

## Veri kaynağı

Chen, D. (2012). *Online Retail II* [veri seti]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D (CC BY 4.0). Excel sayfaları birleştirilip
CSV olarak sıkıştırılmıştır.
