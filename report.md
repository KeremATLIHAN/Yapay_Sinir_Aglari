# MLP ile Banka Pazarlama Sınıflandırması: EDA, Ön İşleme, Hiperparametre Optimizasyonu ve Nested Cross-Validation

- **Ders:** Yapay Sinir Ağları — Yüksek Lisans Ara Sınav Projesi
- **Öğrenci No:** 264329002 · **Temel seed:** 31028
- **Ortam:** Python 3.13, PyTorch 2.15 (Apple M4 Max / MPS), scikit-learn 1.9

---

## 1. Özet ve Araştırma Sorusu

Bu çalışma, UCI Bank Marketing veri setinde (`bank-additional.csv`, 4.119 gözlem) bir
müşterinin vadeli mevduat aboneliği yapıp yapmayacağını, yalnızca görüşme öncesi bilinen
bilgilerle tahmin etmeyi amaçlar. Görüşme süresi (`duration`) sonucu neredeyse kendisi
kodladığı (veri sızıntısı) için tüm modellerden çıkarılmıştır.

Araştırma sorusu, yüksek bir test skoru üretmekten çok, **Çok Katmanlı Algılayıcı (MLP)**
modellerinin ön işleme, mimari, optimizer ve eğitim hiperparametrelerine duyarlılığını
sızıntısız ve tekrarlanabilir bir deney tasarımıyla incelemektir. Yöntem olarak fold-local
ön işleme, 3×3 nested cross-validation, 6 manuel + 6 otomatik hiperparametre konfigürasyonu
ve kilitli bağımsız test kullanılmıştır. Birincil metrik, dengesiz sınıf yapısına uygun
olan **Average Precision (AP)**'dir.

Temel bulgular: Nihai MLP modeli bağımsız testte **AP = 0,424** ve **ROC-AUC = 0,792**
elde etmiştir; bu, `duration` olmadan beklenen gerçekçi bandın (~0,80 AUC) içindedir. Model
üç farklı başlangıç seed'ine karşı kararlıdır (AP 0,4185 ± 0,0057). MLP, Logistic Regression
referansını anlamlı biçimde geçmemiştir; bu veride özellik–hedef ilişkilerinin büyük ölçüde
doğrusal olduğunu gösteren dürüst bir sonuçtur.

## 2. Giriş

Pazarlama çağrıları maliyetlidir; bu nedenle abone olma olasılığı yüksek müşterileri önceden
ayırt etmek pratik bir değer taşır. Problem, müşteri profili ve kampanya geçmişinden
y ∈ {no, yes} tahmini yapan bir ikili sınıflandırmadır.

**MLP**, girdi özelliklerini doğrusal olmayan dönüşümlerle birleştiren, gizli katmanlarda
ReLU gibi aktivasyonlar kullanan ileri beslemeli bir sinir ağıdır. Esnekliği, uygun
düzenleme (weight decay, dropout, erken durdurma) olmadan aşırı öğrenme riski getirir;
bu yüzden hiperparametre seçimi kritik bir öğrenme kararıdır.

**Sınıf dengesizliği** bu problemde belirleyicidir: pozitif sınıf (abone olanlar) yaklaşık
%11'dir. Bu nedenle accuracy yanıltıcıdır (herkese "no" diyen bir model bile ~%89 alır) ve
değerlendirme azınlık sınıfına duyarlı metriklere (AP, PR-eğrisi, Sensitivity, Balanced
Accuracy) dayandırılmıştır.

Çalışmanın amacı, hem hipotez temelli manuel aramayı hem de tekrarlanabilir rastgele aramayı
aynı nested CV düzeninde adil biçimde karşılaştırmak ve seçilen modelin genelleme başarısını
bağımsız test üzerinde yansız olarak ölçmektir.

## 3. Veri Seti ve Keşifsel Veri Analizi (EDA)

Veri seti 4.119 gözlem, 20 girdi özelliği ve ikili hedef içerir. `duration` çıkarıldıktan
sonra 9 sayısal ve 10 kategorik olmak üzere 19 girdi kalır. EDA yalnızca development (%80)
verisi üzerinde yapılmış; test (%20) hiçbir aşamada incelenmemiştir.

**Veri bölünmesi ve sınıf dağılımı.** Stratified %80/%20 ayrımla development 3.295, test
824 gözlem içerir; pozitif oran her iki alt kümede korunmuştur (dev %10,96; test %10,92;
genel %10,95). Development'ta dağılım 2.934 "no" (%89) / 361 "yes" (%11), yani ~8,1:1
dengesizliktir (Şekil 2). Gerçek eksik değer yoktur; ancak altı kategorik değişkende
"unknown" kodu bulunur (en çok `default` %19,15, `education` %4,01). `pdays=999` özel kodu
(temas yok) gözlemlerin %96'sındadır ve aykırı değer olarak silinmemiştir.

**Kopya kayıtlar.** `duration` çıkarılınca 20 özellik-kopyası çifti (40 satır) ortaya çıkar;
bunların 7'si development ile test arasına yayılır (küçük bir olası iyimserlik kaynağı).
Müşteri kimliği bulunmadığından bu satırlar silinmemiş, sınırlama olarak kaydedilmiştir.

**Sayısal özellikler.** `campaign` ve `previous` güçlü sağa çarpıktır (çarpıklık 3,6 ve
4,1) ve `campaign` belirgin aykırı değerler taşır (Şekil 3). Makro-ekonomik değişkenler
(`emp.var.rate`, `euribor3m`, `nr.employed`, `cons.price.idx`) çok-tepeli/basamaklıdır ve
birbirleriyle yüksek korelasyonludur (|r| 0,90–0,97), yani büyük ölçüde aynı ekonomik
konjonktürü kodlar (Şekil 4). Ölçekler çok farklı olduğundan (örn. `nr.employed` ~5.166 ↔
`previous` ~0,2) MLP için ölçekleme zorunludur.

**Hedef ilişkisi (yalnızca hipotez).** Betimsel karşılaştırmada en güçlü ayrımlar makro
değişkenlerdedir: abone olanlarda `euribor3m` (2,15 ↔ 3,78) ve `nr.employed` (5.093 ↔
5.175) belirgin düşüktür — durgunluk benzeri dönemlerde abonelik artar. Kategorik tarafta
`poutcome=success` çarpıcıdır (%65,8 abonelik), `contact=cellular` telefona göre ~3 kat
yüksektir. Bu ilişkiler yalnızca hipotez üretmek için kullanılmış; özellik seçimi global
olarak yapılmamıştır.

![Şekil 2 — Development sınıf dağılımı](figures/fig_class_distribution.png)

![Şekil 3 — Sayısal özelliklerin dağılımları](figures/fig_numeric_hist.png)

![Şekil 3 (devamı) — Sayısal özellik boxplot'ları](figures/fig_numeric_box.png)

![Şekil 4 — Sayısal özellik korelasyon matrisi (Pearson)](figures/fig_correlation_matrix.png)

## 4. Yöntem

### 4.1 MLP mimarisi ve eğitim

Modeller PyTorch ile kuruldu. Çıkış katmanı tek logit üretir; kayıp `BCEWithLogitsLoss`,
olasılık için sigmoid kullanılır. Gizli katmanlarda temel aktivasyon ReLU'dur (otomatik
aramada tanh da denendi). Nihai model M5'in mimarisi 62 → 64 → 32 → 1 olup 6.145
öğrenilebilir parametre içerir (Şekil 5).

![Şekil 5 — MLP mimarisi ve parametre sayısı](figures/fig_mlp_architecture.png)

Eğitim kontrol mekanizmaları yönergeye göre sabitlendi: maksimum 150 epoch; optimizer
olarak SGD+Momentum (0,9), Adam ve AdamW karşılaştırıldı; erken durdurma patience=15 ve
en iyi ağırlıkların geri yüklenmesiyle; LR scheduler `ReduceLROnPlateau` (factor=0,5,
patience=5, min_lr=1e-5). İzlenen metrik iç early-stop alt kümesinin BCE kaybıdır;
hiperparametre seçimi ise iç CV `average_precision` (AP) ile yapılır.

### 4.2 Fold-local ön işleme (sızıntı önleme)

Tüm ön işleme parametreleri yalnızca ilgili eğitim ("fit", %85) alt kümesinden öğrenilir;
diğer alt kümelere yalnızca transform uygulanır. Boru hattı: sayısal için median imputation
(+ opsiyonel eğitim-katı yüzdelik clipping) + ölçekleyici (StandardScaler / MinMaxScaler /
RobustScaler); kategorik için `OneHotEncoder(handle_unknown="ignore")`. "unknown" kodları
ayrı kategori olarak tutuldu. scikit-learn `ColumnTransformer`/`Pipeline` ile açık
fit/transform kontrolü sağlandı.

### 4.3 Seed ve nested CV protokolü

Temel seed = öğrenci numarasının son 5 hanesi + 2026 = 31028; alt seed'ler deterministik
türetildi. Dış değerlendirme (StratifiedKFold, 3 kat) model seçiminden tamamen ayrı tutuldu;
her dış-eğitim içinde iç CV (StratifiedKFold, 3 kat) ile 6 manuel + 6 otomatik aday aynı
katlarda değerlendirildi. İç-eğitim ayrıca fit (%85) ve early-stop monitor (%15) olarak
bölündü. Bağımsız test tüm geliştirme kararlarından sonra yalnızca bir kez kullanıldı
(Şekil 1).

![Şekil 1 — Veri bölünmesi ve nested CV akışı](figures/fig_nested_cv_flow.png)

## 5. Deneyler

Manuel ve otomatik aramalar nested CV başlamadan önce sabitlenip kaydedildi
(`configs/manual_candidates.json`, `configs/random_candidates.json`); böylece sonuçlara
göre sonradan ayarlama (p-hacking) önlendi. Aşağıdaki iç CV AP değerleri tam development
üzerindeki 3-fold iç CV'den alınmıştır.

### 5.1 Manuel arama (hipotez temelli, tek-faktör kontrollü)

| Kod | Optimizer | Gizli katman | Scaler | Scheduler | Karşılaştırma | İç CV AP (mean ± SD) |
|---|---|---|---|---|---|---|
| M1 | AdamW | (32) | Standard | Açık | Temel konfigürasyon | 0,438 ± 0,040 |
| M2 | Adam | (32) | Standard | Açık | Optimizer etkisi | 0,438 ± 0,039 |
| M3 | SGD+Mom | (32) | Standard | Açık | Optimizer etkisi | 0,435 ± 0,042 |
| M4 | AdamW | (32) | MinMax | Açık | Ölçekleme etkisi | 0,437 ± 0,036 |
| M5 | AdamW | (64,32) | Standard | Açık | Mimari etkisi | **0,446 ± 0,045** |
| M6 | AdamW | (32) | Standard | Kapalı | Scheduler etkisi | 0,438 ± 0,040 |

Ortak varsayılanlar: batch=64, dropout=0, weight decay=1e-4, LR=0,001, aktivasyon=ReLU.
En iyi manuel aday M5'tir; (64,32) mimarisi küçük ama tutarlı bir kazanç sağlar. SGD (M3),
aynı LR'de Adam/AdamW'den hafifçe geride kalmıştır — beklendiği gibi daha yavaş yakınsama.

### 5.2 Otomatik arama (Random Search, optimizer başına 2 aday)

| Kod | Optimizer | Gizli | Scaler | LR | Dropout | Akt. | İç CV AP (mean ± SD) |
|---|---|---|---|---|---|---|---|
| R1 | SGD+Mom | (32) | MinMax | 0,0225 | 0,2 | tanh | 0,436 ± 0,027 |
| R2 | SGD+Mom | (32) | Robust | 0,0373 | 0,0 | relu | 0,365 ± 0,025 |
| R3 | Adam | (16) | Robust | 0,00017 | 0,0 | relu | 0,425 ± 0,050 |
| R4 | Adam | (64) | MinMax | 0,00021 | 0,2 | tanh | 0,431 ± 0,041 |
| R5 | AdamW | (64,32) | MinMax | 0,0036 | 0,2 | relu | 0,426 ± 0,049 |
| R6 | AdamW | (16) | MinMax | 0,00013 | 0,0 | relu | 0,432 ± 0,037 |

LR log-ölçekte örneklendi (Adam/AdamW: 1e-4–1e-2; SGD: 1e-3–1e-1). En düşük skor, yüksek
LR'li SGD adayı R2'dedir; bu, SGD'nin öğrenme oranına duyarlılığını gösterir. Tüm nested
CV (108 iç eğitim + refit'ler) yaklaşık 1,8 dakikada tamamlandı (Apple M4 Max / MPS).

## 6. Nested CV Bulguları

Her dış katta iç CV ile seçilen aday dış-eğitimde yeniden eğitilip dış-değerlendirmede bir
kez ölçüldü. Seçilen adaylar: manuel M5, M5, M3; otomatik R4, R6, R3 — farklı katlarda
farklı aday seçilmesi, nested CV'nin tek bir modeli değil arama *prosedürünü*
değerlendirdiğini gösterir.

**Dış-kat Mean ± SD (n=3):**

| Yöntem | AP | ROC-AUC | F1 | Sensitivity | Specificity | Balanced Acc |
|---|---|---|---|---|---|---|
| Manuel arama | 0,416 ± 0,032 | 0,760 ± 0,007 | 0,303 ± 0,062 | 0,202 ± 0,054 | 0,985 ± 0,006 | 0,594 ± 0,026 |
| Otomatik arama | 0,417 ± 0,039 | 0,763 ± 0,018 | 0,305 ± 0,025 | 0,202 ± 0,017 | 0,984 ± 0,003 | 0,593 ± 0,009 |
| Logistic Regression | 0,424 ± 0,031 | 0,762 ± 0,007 | 0,328 ± 0,044 | 0,221 ± 0,041 | 0,983 ± 0,003 | 0,604 ± 0,019 |
| Dummy (çoğunluk) | 0,110 ± 0,000 | 0,500 ± 0,000 | 0,000 | 0,000 | 1,000 | 0,500 |

Yorum: Üç "gerçek" yöntem de AP'de ~0,42 ile birbirine çok yakındır ve Dummy'nin (0,110)
yaklaşık dört katıdır — modeller gerçekten öğreniyor, sızıntı yok. ROC-AUC ~0,76, `duration`
olmadan beklenen gerçekçi banttadır. MLP, Logistic Regression'ı anlamlı biçimde geçmez
(fark SD içinde); manuel ve otomatik arama pratikte eşittir. Accuracy burada ayırt edici
değildir: MLP'nin dış-kat accuracy'si (~0,90) Dummy'ye (~0,89) çok yakınken AP'si dört kat
daha iyidir — bu, dengesiz veride accuracy'nin neden birincil metrik seçilmediğini gösterir.

Manuel ve otomatik arama adaylarının development iç CV AP değerleri Şekil 9'da
karşılaştırılmıştır: iki grup büyük ölçüde örtüşür; en iyi aday M5 hafifçe öne çıkar ve
yüksek öğrenme oranlı SGD adayı R2 belirgin biçimde geride kalır.

![Şekil 9 — Manuel (M) ve otomatik (R) arama adaylarının karşılaştırması](figures/fig_search_comparison.png)

## 7. Bağımsız Test

Nihai konfigürasyon (M5), tam development üzerinde önceden ilan edilen 3 başlangıç seed'iyle
(31028, 31128, 31228; primary 31028) eğitildi. Test olasılıkları etiketlere bakılmadan
üretilip `results/test_predictions_locked.csv`'ye yazıldı; metrikler yalnızca bu kilitten
sonra hesaplandı. En yüksek test skorlu seed ana sonuç olarak seçilmedi.

**Test metrikleri (eşik 0,50):**

| Metrik | MLP (primary) | Logistic Regression |
|---|---|---|
| AP | **0,424** | 0,416 |
| ROC-AUC | **0,792** | 0,787 |
| Accuracy | 0,901 | 0,902 |
| Precision | 0,643 | 0,622 |
| Sensitivity (Recall) | 0,200 | 0,256 |
| Specificity | 0,986 | 0,981 |
| F1 | 0,305 | 0,362 |
| Balanced Accuracy | 0,593 | 0,618 |

MLP sıralama metriklerinde (AP, ROC-AUC) hafif önde; LogReg ise 0,50 eşiğinde pozitifleri
daha iyi yakalar (daha yüksek Sensitivity/F1). İki model pratikte denktir.

**Seed kararlılığı (3 seed, Mean ± SD):** AP 0,4185 ± 0,0057; ROC-AUC 0,7979 ± 0,0054;
F1 0,3189 ± 0,0262; Balanced Accuracy 0,5995 ± 0,0115. Çok küçük SD değerleri, modelin
ağırlık başlangıcındaki rastgeleliğe karşı sağlam olduğunu gösterir.

**Bootstrap %95 güven aralığı (2000 tekrar):**

| Metrik | Nokta | %95 GA |
|---|---|---|
| AP | 0,424 | [0,327, 0,539] |
| ROC-AUC | 0,792 | [0,736, 0,844] |
| F1 | 0,305 | [0,203, 0,414] |

AP ve F1 aralıkları, test'te yalnızca ~90 pozitif bulunduğu için geniştir. ROC-AUC aralığı
ise tamamen 0,5'in üstündedir; modelin sıralama yeteneğinin şanstan iyi olduğu istatistiksel
olarak güvenilirdir.

![Şekil 6 — Nihai model eğitim/monitor kaybı ve öğrenme oranı](figures/fig_training_curves.png)

![Şekil 7 — Bağımsız test confusion matrix (MLP ve LogReg, eşik 0,50)](figures/fig_confusion_test.png)

![Şekil 8 — Bağımsız test ROC ve Precision–Recall eğrileri](figures/fig_roc_pr_test.png)

**Hata analizi.** Test'te 90 pozitif / 734 negatif vardır. 0,50 eşiğinde MLP için TP=18,
FP=10, FN=72, TN=724; yani pozitiflerin yalnızca 18'i yakalanır, 72'si kaçırılır (Şekil 7).
Hatalar ezici biçimde yanlış negatif ağırlıklıdır (72 ↔ 10) — dengesiz veride varsayılan
eşiğin doğrudan sonucu. Eğitim eğrileri (Şekil 6), train kaybı düşerken monitor kaybının
4. epoch'ta dibi görüp hafifçe yükseldiğini; erken durdurmanın aşırı öğrenmeyi tam bu noktada
durdurduğunu ve scheduler'ın LR'yi kademeli düşürdüğünü gösterir.

## 8. Tartışma

**Hiperparametre etkisi.** En belirgin kazanç mimariden geldi: (64,32) gizli katman (M5),
tek katmanlı (32)'ye göre iç CV AP'sini bir miktar artırdı. Adam/AdamW, aynı LR'de SGD'den
daha hızlı yakınsadı; SGD daha geniş bir LR aralığı gerektirdi ve yüksek LR'li adayı (R2)
en düşük skoru verdi. Ölçekleyici ve clipping seçimlerinin etkisi küçüktü — bu veride
özellikler zaten ılımlıdır ve StandardScaler yeterlidir.

**Genelleme ve tutarlılık.** Dış CV (AUC ~0,76), development iç CV (AP ~0,45) ve bağımsız
test (AUC ~0,79) sonuçları birbiriyle uyumludur. Bu tutarlılık ve yüksek seed kararlılığı,
seçimin teste sızmadığını ve sonucun rastlantısal olmadığını gösterir.

**Aşırı öğrenme.** Eğitim/monitor kayıp makası (Şekil 6), erken durdurma olmadan modelin
ezberlemeye gideceğini açıkça gösterir; erken durdurma + best-weights restore bu riski
etkili biçimde yönetmiştir.

**Sınırlamalar.** (i) Küçük test kümesi (~90 pozitif) → AP/F1 güven aralıkları geniş.
(ii) Dış CV n=3 olduğundan Mean ± SD bir güven aralığı değil, yayılım göstergesidir.
(iii) `duration` çıkınca oluşan 20 kopya çiftinin 7'si dev/test'e yayılır; müşteri kimliği
olmadığından silinmedi. (iv) Makro-ekonomik değişkenler yüksek çoklu-doğrusallık taşır.
(v) Karar eşiği 0,50'de sabit tutuldu; bu düşük recall'a yol açtı — eşik ayarı (yalnızca iç
CV ile) bir genişletme olabilir. (vi) MPS tam determinizmi garanti etmez. (vii) MLP,
Logistic Regression'ı geçemedi; bu veride ilişkiler büyük ölçüde doğrusaldır ve küçük bir
MLP'nin ekstra kapasitesi kazanç sağlamamıştır — dürüst ve beklenen bir sonuç.

## 9. Sonuç ve Kaynakça

### Sonuç

Çalışma, sızıntısız ve tekrarlanabilir bir deney tasarımıyla MLP'nin banka pazarlama
sınıflandırmasındaki davranışını incelemiştir. Nihai model testte AP 0,424 ve ROC-AUC
0,792 ile `duration` olmadan beklenen gerçekçi performansı sergilemiş; üç seed'e karşı
kararlı kalmıştır. MLP, güçlü bir doğrusal referans olan Logistic Regression ile denk
çıkmıştır. Projenin değeri yüksek bir test skorunda değil, hipotez temelli manuel aramanın,
adil otomatik aramanın ve bağımsız testin bilimsel olarak savunulabilir biçimde
yürütülmesindedir. Düşük skorun kendisi bir bulgudur: aşırı yüksek bir sonuç, bu problemde
veri sızıntısına işaret ederdi.

### Kaynakça

1. Moro, S., Rita, P. ve Cortez, P. (2014). *Bank Marketing.* UCI Machine Learning
   Repository. https://doi.org/10.24432/C5K306
2. scikit-learn. *Common pitfalls and recommended practices: Data leakage and pipeline.*
   https://scikit-learn.org/stable/common_pitfalls.html
3. PyTorch. *ReduceLROnPlateau documentation.*
   https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html
4. scikit-learn. *Cross-validation, model selection and classification metrics.*
   https://scikit-learn.org/stable/