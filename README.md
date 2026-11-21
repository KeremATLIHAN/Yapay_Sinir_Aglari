# Yapay Sinir Ağları — Ara Sınav Projesi

UCI Bank Marketing (`bank-additional.csv`) veri seti üzerinde PyTorch MLP ile ikili
sınıflandırma. Odak: **nested cross-validation** ve **veri sızıntısının önlenmesi**.

## Yapı

```
configs/      seed, eğitim, manuel aday ve arama uzayı ayarları (JSON)
data/         ham veri (repoya dahil değil) -> data/bank-additional.csv
src/utils.py  seed sabitleme, cihaz seçimi, veri ve config yükleme
results/      deney çıktıları
figures/      grafikler
01_eda.ipynb, 02_nested_cv.ipynb, 03_final_test.ipynb
```

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name ysa-proje
```

`bank-additional.csv` dosyasını `data/` klasörüne koyun
(UCI: https://archive.ics.uci.edu/dataset/222/bank+marketing).

## Notlar

- `duration` kolonu hedef sızıntısı yarattığı için `load_raw` içinde düşürülür.
- Tüm ölçekleme / kırpma işlemleri yalnızca ilgili eğitim katında fit edilir.
- Cihaz: Apple Silicon üzerinde PyTorch MPS.
- Seed'ler `configs/seeds.json` içinde öğrenci numarasından türetilmiştir.
