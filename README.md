# Yapay Sinir Ağları — MLP ile Banka Pazarlama Sınıflandırması

Yüksek lisans "Yapay Sinir Ağları" dersi ara sınav projesi. UCI Bank Marketing
(`bank-additional.csv`) veri setinde, PyTorch MLP ile ikili sınıflandırma; fold-local
ön işleme, nested cross-validation, manuel + otomatik hiperparametre araması ve bağımsız
test değerlendirmesi. Birincil metrik: Average Precision (AP).

## Veri seti

- Kaynak: UCI Machine Learning Repository — Bank Marketing, yalnızca `bank-additional.csv`
  (4.119 gözlem, 20 girdi + ikili hedef).
- İndirme: https://archive.ics.uci.edu/dataset/222/bank+marketing · DOI: 10.24432/C5K306
- Atıf: Moro, S., Rita, P. ve Cortez, P. (2014). *Bank Marketing.* UCI Machine Learning
  Repository. https://doi.org/10.24432/C5K306
- Ham veri repoya yüklenmez. Çalıştırmadan önce `bank-additional.csv` dosyasını
  `data/` klasörüne koyun (noktalı virgülle ayrılmış orijinal hâliyle).
- `duration` değişkeni, görüşme öncesi bilinmediği için tüm modellerden çıkarılır.

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name ysa-bank --display-name "Python (ysa-bank)"
```

Not: Geliştirme ve eğitim Apple Silicon (M4 Max) üzerinde PyTorch **MPS** arka ucuyla
yapılmıştır. CUDA/CPU ortamlarında kod değişmeden çalışır (`get_device()` otomatik seçer).

## Çalıştırma sırası

Notebook'lar sırayla, baştan sona (Run All) çalıştırılmalıdır:

1. `01_eda.ipynb` — Keşifsel veri analizi; stratified %80/%20 ayrım ve testin kilitlenmesi.
   `results/dataset_split.csv`'yi üretir (sonraki notebook'lar bunu kullanır).
2. `02_nested_cv.ipynb` — Fold-local ön işleme, MLP, 3×3 nested CV, 6 manuel + 6 otomatik
   aday, referans modeller. Arama ve dış-kat sonuç CSV'lerini üretir.
3. `03_final_test.ipynb` — Tam development üzerinde nihai seçim, 3 seed ile eğitim,
   kilitli test tahminleri, test metrikleri, bootstrap %95 GA ve grafikler.

## Seed politikası

Temel seed = öğrenci numarasının son 5 hanesi + 2026 = **31028**. Alt seed'ler bundan
deterministik türetilir ve `configs/seeds.json`'da saklanır:

| Amaç | Seed |
|---|---|
| Python / NumPy / PyTorch | 31028 / 31029 / 31030 |
| Train-test split | 31031 |
| Outer CV / Inner CV | 31032 / 31033 |
| Random search | 31034 |
| Nihai ağırlık-başlangıç (3 seed) | 31028, 31128, 31228 (primary: 31028) |

## Sistem ve kütüphane sürümleri

- İşletim sistemi / donanım: macOS, Apple M4 Max (MPS)
- Python 3.13.3
- torch 2.15.0 · scikit-learn 1.9.1 · pandas 3.1.1 · numpy 2.5.5
- Tam liste: `requirements.txt`

MPS bazı işlemlerde tam determinizmi garanti etmez (`use_deterministic_algorithms(
warn_only=True)`); seed'ler sabit olsa da minimal sayısal farklar olabilir.

## Klasör yapısı

```
configs/     seed, özellik listeleri, 6 manuel + 6 otomatik aday, eğitim ayarları
data/        ham veri (repoya dahil değil)
results/     split, arama sonuçları, dış-kat sonuçları, kilitli tahminler, nihai metrikler
figures/     raporda kullanılan üretilmiş grafikler
01_eda.ipynb · 02_nested_cv.ipynb · 03_final_test.ipynb
requirements.txt · README.md
```

## Notlandırma felsefesine not

`duration` çıkarıldığı için gerçekçi performans ~0,80 ROC-AUC bandındadır. Aşırı yüksek
bir skor başarı değil, veri sızıntısı işaretidir. Bu proje yüksek test skorunu değil,
sızıntısız ve tekrarlanabilir bir deney tasarımını hedefler.