# Endüstriyel kontrol sistemi alarm deneyleri

Bu paket raporların sayısal sonuçlarını yeniden hesaplar. Ham veri, kişisel bilgi, model ağırlığı ve eğitim ortamı içermez. Projenin tüm kaynak kodunu veya veri setlerini kapsamaz.

## Çalıştırma

Python 3.12 ile boş bir sanal ortamda aşağıdaki iki komutu çalıştırın.

    python -m pip install -r requirements.txt
    python reproduce.py

Program results.json dosyasına her ölçüt için sırasıyla ortalama, örnek standart sapması, %95 bootstrap alt ve üst sınırlarını yazar. H1 ve H2 p değerlerini kayıtlarla karşılaştırır.

- morris.csv içinde her satır bir tohumdur. early, process_xgb ve network doğrulama makro F1 eşiği kullanır. late_val_f1 ikinci doğrulama yarısında aynı seçim kuralını kullanır. late, normal doğrulama puanlarının %99,9 yüzdeliğiyle yapılan ayrı duyarlılık deneyidir.
- hai.csv beş dosyanın eşit ağırlıklı TaPR F1 ve eTaPR F1 ortalamalarını içerir. TaPR alfa 0,5, teta 0,5, delta 0. eTaPR teta P 0,5, teta R 0,1, delta 0. Gecikmeler yakalanan olaylarla sınırlıdır.
- h2.csv içinde 30 karşılıklı alarmın her satırındaki puanlar üç sanal jüri ve üç ölçütün toplamıdır. Farklar dokuz üzerinden ortalamaya dönüştürülür. Sıfır farklar çıkarılır, bağlı sıralar ortalanır ve tam iki yönlü işaret dağılımı kullanılır.
- agreement.csv sanal jüri puanlarını içerir. quality yapılandırılmış 30 rapor, rag ayrı 60 serbest metindir. Alfa sıralı ölçekte hesaplanır.

Sanal değerlendirme uzman doğrulaması yerine geçmez.

Ek yapılandırılmış deney için python structured.py komutunu çalıştırın. structured.csv içinde yeniden numaralandırılan her alarm çifti için iki koşul ve üç sanal değerlendirme vardır. rag sütununda 1 kaynaklı, 0 kaynaksız anlamına gelir. Ana puan açıklık, teknik doğruluk ve ilk kontrol yararının ortalamasıdır. İddia sayımında üstveriyi değerlendirme biçimi jüri oturumlarına göre değişmiştir. Bu deneydeki metinler ana rapor yönteminden ve serbest metin deneyinden ayrıdır.
