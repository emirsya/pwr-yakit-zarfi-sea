# PWR Nükleer Yakıt Zarfının Tasarımı ve Termo-Mekanik Sonlu Elemanlar Analizi (SEA)

Gazi Üniversitesi Teknoloji Fakültesi Enerji Sistemleri Mühendisliği Bölümü Bitirme Projesi kapsamında geliştirilen, doğrulanmış 2B eksenel simetrik termal (Q4), bağlaşık termo-mekanik (Q8) ve harmonik kabuk burkulma özdeğer (Sanders–Timoshenko kübik Hermite) Sonlu Elemanlar Analizi (SEA) doğrulama deposu.

## Kurulum

```bash
pip install -r requirements.txt
```

## Tekrarlanabilir Çalıştırma Sırası

1. Kapalı form analitik doğrulama ve termofiziksel hesaplamalar (`build/computed_data.json`):
   ```bash
   python scripts/verify_and_compute.py
   ```
2. Üç modüllü doğrulanmış SEA çözücüleri (Termal Q4 + Termo-Mekanik Q8 + Harmonik Burkulma Özdeğer → `build/fem_results.json`):
   ```bash
   python scripts/run_fem_analysis.py
   ```
3. Yayın kalitesinde (`350 DPI`) şekillerin üretilmesi (`assets/`):
   ```bash
   python scripts/generate_figures.py
   python scripts/generate_thesis_figures.py
   ```

## Yazarlar ve Danışman

- **Emir Cemal KESEK** (`23180404004`)
- **Eyüphan KILIÇASLAN** (`23180405010`)
- **Danışman:** Doç. Dr. Güven TUNÇ (Gazi Üniversitesi, Teknoloji Fakültesi)
