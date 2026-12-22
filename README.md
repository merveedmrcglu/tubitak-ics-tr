# Endüstriyel kontrol sistemlerinde anomali tespiti ve Türkçe alarm açıklamaları

Bu çalışma, sensör dizilerinden ve haberleşme kayıtlarından saldırı belirtisi arar. Bir alarm için model puanını, öne çıkan ölçümleri ve ilk kontrol önerisini Türkçe gösterir. SHAP, karar puanına katkıyı açıklar. Nedensellik veya doğrulanmış saldırı tekniği göstermez.

## Önce sayıları doğrulayın

Python 3.12 ortamında depo kökünden çalıştırın.

    python -m pip install -r stats/requirements.txt
    python stats/reproduce.py

Özet tablolar, eşleştirilmiş testler, bootstrap aralıkları ve sanal jüri uyumu için [ölçüm notları](stats/README.md) dosyasına bakın. On tohum aynı test dönemi üzerindeki model değişkenliğini ölçer. Yeni bir tesis veya dönem için güvence vermez. HAI puanlama yöntemi önceki test sonuçları incelendikten sonra geliştirilmiştir.

## Deneyleri yeniden kurmak

Deney modülleri veri ve ağırlık içermez. Aşağıdaki yollar depo köküne göredir. Uyumlu yerel ortamda numpy, pandas, scipy, scikit-learn, torch, xgboost ve requests gerekir. Eğitim modüllerinin tümü temiz bilgisayarda tekrar sınanmadı. Tam veri ve aynı sürümler olmadan birebir sayı eşitliği beklenmemelidir.

- Morris New Gas Pipeline dosyasını kendi erişiminizle work/morris/IanArffDataset.arff altına yerleştirin. Veriler önce zamana göre sıralanır. İlk %70 eğitim, sonraki %15 doğrulama, son %15 testtir. Pencereler o anki kaydı ve geçmişini kapsar.
- outputs/TUBITAK_2209A_Tam_Proje içinde morris_team_10seed.py ile ağ, süreç ve erken füzyon modellerini çalıştırın. morris_temporal_shap_evidence.py, 2026 tohumu için alarm kanıtını ve ayrı araştırmacı anahtarını üretir. Sabit ayarlar morris_model_extensions_results.json dosyasındadır.
- outputs/experiments içinde process.py ardından aligned_late.py ile süreç LSTM ve ağ XGBoost skorlarını lojistik regresyonla birleştirin. late.py farklı eşik kullanan duyarlılık deneyidir. Her temiz tekrar için yeni çalışma dizini kullanın.
- HAI 21.03 için work/hai-dataset/hai-21.03 altına train1–3 ve test1–5 .csv.gz dosyalarını koyun. eTaPR_pkg paketini Python ortamınıza ayrıca kurun. outputs/experiments/tpr_run.py ile 60 örneklik pencere ve normal doğrulamanın 99,9. yüzdeliği kullanılır.
- Türkçe açıklamanın ek deneyi için outputs/experiments içinde ana_kanit.py, aux_model.py ve aux_eval.py sırasıyla çalışır. Sabit alarm adedi ve zaman denetimleri veri değişirse işlemi durdurur. Yardımcı sınıflandırıcı sekiz sınıflı ExtraTrees modelidir. Seçilen 30 kayıt, 15 gerçek ve 15 yanlış alarm içeren dengeli bir inceleme örneğidir.
- ek_h2.py yerel Windows ortamı, NVIDIA Vulkan, Edge, vk13170/llama-server.exe, komşu TUBITAK_2209A_Tam_Proje/local_llm_runtime/models/Qwen3-8B-Q4_K_M.gguf, faiss-cpu, sentence-transformers ve önbellekte sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 bekler. Qwen3 aday tekniği ve kontrol adımını seçer. Sayısal alanlar sabit şablondan gelir. ek_kor.py koşul bilgisini çıkarıp değerlendirme formları üretir. Sanal jüri sonuçları insan uzman onayı taşımaz.
- ATT&CK adları ve kimlikleri için [MITRE ATT&CK for ICS](https://attack.mitre.org/matrices/ics/) kullanıldı. Senaryo eşlemeleri araştırma amaçlı adaylardır. Tekniklerin kaynak bağlantıları attck_ics_docs.json içindedir.

Ham veriler, izin yazışmaları, özel anahtarlar, değerlendirme metinleri ve üçüncü taraf model ağırlıkları bu depoya dahil edilmemiştir. Veri ve model sağlayıcılarının koşulları geçerlidir. Depo seçili araştırma kodunu ve anonim sonuçları kapsar.
