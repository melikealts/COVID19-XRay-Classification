# COVID-19 Göğüs X-Ray Görüntülerinin Derin Öğrenme ile Sınıflandırılması

Bu proje, göğüs radyografisi (X-ray) görüntülerini COVID-19, Normal, Lung Opacity ve Viral Pneumonia olmak üzere 4 sınıfa ayıran bir derin öğrenme modelidir. Model, SqueezeNet mimarisi üzerinde transfer learning ile eğitilmiştir.

## Sonuçlar

| Metrik | Değer |
|---|---|
| Test Accuracy | %92.98 |
| Validation Accuracy | %88.89 |
| Ortalama F1-Score | 0.9252 |
| COVID-19 AUC | 0.9973 |

## Veri Seti
- **Kaynak:** [COVID-19 Radiography Database (Kaggle)](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
- **Toplam görüntü:** 21.165
- **Sınıflar:** COVID (3.616), Normal (10.192), Lung Opacity (6.012), Viral Pneumonia (1.345)

## Klasör Yapısı
- `src/` — MATLAB kod dosyaları
- `models/` — Eğitilmiş model (.mat)
- `results/` — Confusion matrix, ROC, Grad-CAM, eğitim grafikleri
- `report/` — Akademik makale formatında proje raporu

## Kullanılan Yöntem
SqueezeNet (ImageNet ön-eğitimli) + Transfer Learning, ADAM optimizasyonu, 15 epoch, MATLAB R2023b

## Geliştirici
Fırat Üniversitesi, Adli Bilişim Mühendisliği — Veri Madenciliği Dersi Projesi
